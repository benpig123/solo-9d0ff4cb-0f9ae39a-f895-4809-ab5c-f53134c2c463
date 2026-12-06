"""Before/after accounting benchmark for the single-step drill.

Compares the refactored incremental engine (``app.engine``) against the
original full-scan engine preserved at ``--old-engine`` (default: extracted
from git HEAD ``app/engine.py``) on the same scenarios:

A. Quota reads while the step accumulates a backlog of foreign and ended
   batches.  The old ``capacity_view`` iterates every batch of the step; the
   new one reads a maintained counter in O(1).

B. End-to-end ``assist`` calls while the target process accumulates its own
   in-flight batches.  The old assist recomputes the process outstanding by
   recounting every one of its open batches; the new one never does.

Run:
    PYTHONPATH=. python scripts/bench_quota.py
    PYTHONPATH=. python scripts/bench_quota.py --old-engine /tmp/old_engine_drill.py
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.engine import StepStore as NewStore  # noqa: E402

SAMPLES = [f"s{i:03d}" for i in range(64)]


def load_old_engine(path: Path):
    spec = importlib.util.spec_from_file_location("old_engine_drill", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load old engine from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolve_old_engine(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        if p.exists():
            return p
    import os

    env_path = os.environ.get("OLD_ENGINE_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    # Fall back to the baseline committed in git HEAD.
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        proc = subprocess.run(
            ["git", "show", "HEAD:app/engine.py"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        tmp.write(proc.stdout)
        return Path(tmp.name)


def build_backlog_scenario(store_cls, backlog_k: int, end_fraction: float = 0.5):
    """Step with target ``idle`` plus K foreign batches, part of them ended."""
    store = store_cls()
    step = "bench"
    store.create_step(step, SAMPLES)
    store.register_capacity(step, "idle", 10**9)
    store.claim_batch(step, 1, "slow", list(SAMPLES))
    # 200 in-flight batches owned by the queried process.
    for i in range(200):
        window = [SAMPLES[(i + j) % len(SAMPLES)] for j in range(4)]
        store.claim_batch(step, 10_000 + i, "idle", window)
    # K foreign batches with 8-sample cyclic windows.
    for i in range(backlog_k):
        window = [SAMPLES[(i + j) % len(SAMPLES)] for j in range(8)]
        store.claim_batch(step, 20_000 + i, f"other-{i % 16}", window)
    # End roughly half of the foreign batches (credited or returned).
    ended = int(backlog_k * end_fraction)
    for i in range(ended):
        try:
            store.report(step, 20_000 + i, f"other-{i % 16}", [1.0])
        except Exception:
            pass
    return store, step


def build_own_batch_scenario(store_cls, own_t: int):
    """No reports: all batches stay open and uncredited."""
    store = store_cls()
    step = "bench-own"
    store.create_step(step, SAMPLES)
    store.register_capacity(step, "idle", 10**12)
    store.claim_batch(step, 1, "slow", list(SAMPLES))
    for i in range(own_t):
        window = [SAMPLES[(i + j) % len(SAMPLES)] for j in range(4)]
        store.claim_batch(step, 10_000 + i, "idle", window)
    return store, step


def time_reads(step, calls: int, warmup: int = 50) -> float:
    for _ in range(warmup):
        step.capacity_view("idle")
    start = time.perf_counter()
    for _ in range(calls):
        step.capacity_view("idle")
    return (time.perf_counter() - start) / calls * 1e9  # ns/op


def time_assists(store, step: str, calls: int, start_id: int = 900_000) -> float:
    for r in range(20):
        try:
            store.assist(step, "idle", 1, count=1, new_batch_id=start_id + r)
        except Exception:
            pass
    start = time.perf_counter()
    for r in range(calls):
        store.assist(step, "idle", 1, count=1, new_batch_id=start_id + 100 + r)
    return (time.perf_counter() - start) / calls * 1e6  # us/op


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-engine", default=None)
    parser.add_argument("--reads", type=int, default=1000)
    parser.add_argument("--assists", type=int, default=200)
    args = parser.parse_args()

    old_module = load_old_engine(resolve_old_engine(args.old_engine))
    OldStore = old_module.StepStore

    print("# 额度核算开销对比（同一批场景，旧=git HEAD 全量重算，新=增量计数）\n")
    print("环境: Python %s" % sys.version.split()[0])
    print()

    # ---- A. quota reads vs total backlog (foreign + ended) -----------------
    sizes = [0, 100, 1_000, 5_000, 20_000]
    print("## A. 额度查询 `capacity_view('idle')` 单次耗时（ns/次，越低越好）")
    print()
    print("| 其他/已结束批数 K | 旧实现 ns/op | 新实现 ns/op | 加速比 | 旧/新结果一致 |")
    print("| ---: | ---: | ---: | ---: | :---: |")
    for k in sizes:
        old_store, old_step = build_backlog_scenario(OldStore, k)
        new_store, new_step = build_backlog_scenario(NewStore, k)
        old_view = old_store._step(old_step).capacity_view("idle")
        new_view = new_store._step(new_step).capacity_view("idle")
        consistent = (
            old_view["outstanding_uncredited"]
            == new_view["outstanding_uncredited"]
            and old_view["remaining_capacity"] == new_view["remaining_capacity"]
        )
        old_ns = time_reads(old_store._step(old_step), args.reads)
        new_ns = time_reads(new_store._step(new_step), args.reads)
        speedup = old_ns / new_ns if new_ns > 0 else float("inf")
        print(
            f"| {k:>6,} | {old_ns:>12,.0f} | {new_ns:>10,.0f} | "
            f"{speedup:>8,.1f}x | {'✅' if consistent else '❌'} |"
        )
    print()

    # ---- B. assist end-to-end vs target's own in-flight batches ------------
    own_sizes = [0, 100, 1_000, 5_000]
    print("## B. `assist` 补算领批端到端单次耗时（µs/次；目标进程自身在途批 T）")
    print()
    print("| 本进程在途批 T | 旧实现 µs/op | 新实现 µs/op | 加速比 |")
    print("| ---: | ---: | ---: | ---: |")
    for t in own_sizes:
        old_store, old_step = build_own_batch_scenario(OldStore, t)
        new_store, new_step = build_own_batch_scenario(NewStore, t)
        old_us = time_assists(old_store, old_step, args.assists)
        new_us = time_assists(new_store, new_step, args.assists)
        speedup = old_us / new_us if new_us > 0 else float("inf")
        print(f"| {t:>6,} | {old_us:>12,.1f} | {new_us:>10,.1f} | {speedup:>8,.1f}x |")
    print()
    print("说明：A 中 K 个批包含约一半已 report 结束（credited/returned）的批；")
    print("旧实现每次查询都遍历步内全部批次，新实现只读 `process_outstanding` 计数器。")
    print("B 中旧 assist 每次都按本进程全部在途批逐批重数未入账样本，")
    print("新 assist 的余量判断为 O(1)，仅扫描源批自身样本以选取领取片段。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
