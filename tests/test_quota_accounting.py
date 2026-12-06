"""Tests for incremental quota accounting and concurrent assist races.

Covers the performance/correctness refactor:

* a sample appearing in several in-flight batches occupies one share per batch;
* crediting a batch immediately moves every related process's remaining quota,
  even when their own batches have not reported;
* returning a whole batch releases the quota it still occupies;
* two assists racing for the same remaining quota produce exactly one batch and
  failed claims never deduct quota;
* the incremental counters always equal the original full-scan definition
  (randomized operation sequence).

Run:  PYTHONPATH=. python -m pytest -q
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.engine import DrillError
from app.main import app, store


@pytest.fixture(autouse=True)
def fresh_store():
    store.__init__()
    yield


@pytest.fixture
def client():
    return TestClient(app)


def capacity_of(client: TestClient, step: str, process: str) -> dict:
    resp = client.get(f"/steps/{step}/capacity/{process}")
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_same_sample_in_several_inflight_batches_counts_each_share(client):
    """One uncredited sample in k open batches of one process -> k shares."""
    step = "multiplicity"
    samples = ["s1", "s2", "s3", "s4"]
    assert client.post("/steps", json={"step_id": step, "sample_ids": samples}).status_code == 201
    assert client.post(
        f"/steps/{step}/capacity",
        json={"process_id": "idle", "max_samples": 10},
    ).status_code == 200
    # Two explicit claims of the same process overlap on s1 and s2.
    assert client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "idle", "sample_ids": ["s1", "s2"]},
    ).status_code == 201
    assert client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 2, "process_id": "idle", "sample_ids": ["s1"]},
    ).status_code == 201

    quota = capacity_of(client, step, "idle")
    assert quota == {
        "process_id": "idle",
        "max_samples": 10,
        # batch1 contributes s1,s2 (2); batch2 contributes s1 again (1).
        "outstanding_uncredited": 3,
        "remaining_capacity": 7,
    }
    # The full step view exposes the same number through capacities[].
    view = client.get(f"/steps/{step}").json()
    assert view["capacities"] == [quota]


def test_credit_updates_related_process_quota_before_their_batch_reports(client):
    """Credit fan-out decrements overlapping open batches of other processes."""
    step = "cross-process-credit"
    samples = ["s1", "s2", "s3", "s4", "s5", "s6"]
    client.post("/steps", json={"step_id": step, "sample_ids": samples})
    # Slow owns the original six-sample batch.
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "slow", "sample_ids": samples},
    )
    # Process a assists and takes [s1,s2,s3]; it will be the crediting batch.
    client.post(f"/steps/{step}/capacity", json={"process_id": "a", "max_samples": 3})
    assist_a = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "a", "source_batch_id": 1, "count": 3},
    )
    assert assist_a.status_code == 201, assist_a.text
    assert assist_a.json()["batch_id"] == 2
    # Process b has an overlapping in-flight batch [s3,s4,s5] and has NOT
    # reported it when a's batch lands.
    client.post(f"/steps/{step}/capacity", json={"process_id": "b", "max_samples": 6})
    claim_b = client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 3, "process_id": "b", "sample_ids": ["s3", "s4", "s5"]},
    )
    assert claim_b.status_code == 201, claim_b.text
    assert capacity_of(client, step, "b")["outstanding_uncredited"] == 3

    # a reports first and credits s1,s2,s3.
    report = client.post(
        f"/steps/{step}/batches/2/report",
        json={"process_id": "a", "average_gradient": [10.0]},
    )
    assert report.status_code == 200, report.text
    assert report.json()["credited_sample_ids"] == ["s1", "s2", "s3"]

    # b's quota moves immediately: batch 3 still carries uncredited s4,s5.
    quota_b = capacity_of(client, step, "b")
    assert quota_b["outstanding_uncredited"] == 2
    assert quota_b["remaining_capacity"] == 4
    # a's own batch is fully credited -> no outstanding shares.
    quota_a = capacity_of(client, step, "a")
    assert quota_a["outstanding_uncredited"] == 0
    assert quota_a["remaining_capacity"] == 3

    # With the updated allowance b can immediately take the remaining tail
    # from the slow source batch (canonical missing order s4,s5,s6).
    assist_b = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "b", "source_batch_id": 1, "count": 3, "new_batch_id": 4},
    )
    assert assist_b.status_code == 201, assist_b.text
    assert assist_b.json()["sample_ids"] == ["s4", "s5", "s6"]
    quota_b = capacity_of(client, step, "b")
    # batch3 contributes 2 (s4,s5) + new batch4 contributes 3 (s4,s5,s6).
    assert quota_b["outstanding_uncredited"] == 5
    assert quota_b["remaining_capacity"] == 1


def test_return_releases_only_quota_still_occupied_by_batch(client):
    """A returned batch releases its still-uncredited shares; overlap shares
    were already released at the earlier credit."""
    step = "return-release"
    samples = ["s1", "s2", "s3", "s4", "s5", "s6"]
    client.post("/steps", json={"step_id": step, "sample_ids": samples})
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "slow", "sample_ids": samples},
    )
    client.post(f"/steps/{step}/capacity", json={"process_id": "a", "max_samples": 3})
    client.post(
        f"/steps/{step}/assist",
        json={"process_id": "a", "source_batch_id": 1, "count": 3},
    )  # batch 2 = [s1,s2,s3]
    client.post(f"/steps/{step}/capacity", json={"process_id": "b", "max_samples": 6})
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 3, "process_id": "b", "sample_ids": ["s3", "s4", "s5"]},
    )

    # a lands first -> s1,s2,s3 credited; b's batch 3 keeps s4,s5 occupied.
    assert client.post(
        f"/steps/{step}/batches/2/report",
        json={"process_id": "a", "average_gradient": [1.0]},
    ).status_code == 200
    assert capacity_of(client, step, "b")["outstanding_uncredited"] == 2

    # b reports batch 3 -> touches credited s3 -> whole batch returned.
    returned = client.post(
        f"/steps/{step}/batches/3/report",
        json={"process_id": "b", "average_gradient": [9.0]},
    )
    assert returned.status_code == 200, returned.text
    body = returned.json()
    assert body["batch"]["status"] == "returned"
    assert body["batch"]["missing_sample_ids"] == ["s4", "s5"]

    # The two still-occupied shares are released; the s3 share was already
    # gone via the credit fan-out.
    quota_b = capacity_of(client, step, "b")
    assert quota_b["outstanding_uncredited"] == 0
    assert quota_b["remaining_capacity"] == 6

    # The released samples can be claimed again and count fresh shares.
    reclaim = client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 4, "process_id": "b", "sample_ids": ["s4", "s5"]},
    )
    assert reclaim.status_code == 201, reclaim.text
    quota_b = capacity_of(client, step, "b")
    assert quota_b["outstanding_uncredited"] == 2
    assert quota_b["remaining_capacity"] == 4


def test_unknown_capacity_process_quota_query_is_409(client):
    step = "no-capacity"
    client.post("/steps", json={"step_id": step, "sample_ids": ["s1"]})
    resp = client.get(f"/steps/{step}/capacity/ghost")
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "capacity_required"
    missing_step = client.get("/steps/missing/capacity/ghost")
    assert missing_step.status_code == 404
    assert missing_step.json()["detail"]["code"] == "step_not_found"


def test_concurrent_assists_same_remaining_quota_single_winner():
    """Direct engine race: 16 assists grab the same 5-share allowance.

    The store lock makes check-then-create atomic; exactly one batch is
    issued and every loser leaves counters untouched.
    """
    store.__init__()
    step = "race-fixed-count"
    samples = [f"s{i}" for i in range(10)]
    store.create_step(step, samples)
    store.register_capacity(step, "w", 5)
    store.claim_batch(step, 1, "slow", samples)

    barrier = threading.Barrier(16)
    outcomes: list[tuple[str, object]] = []
    outcomes_lock = threading.Lock()

    def race(index: int) -> None:
        barrier.wait()
        try:
            batch = store.assist(
                step, "w", 1, count=5, new_batch_id=1000 + index
            )
            with outcomes_lock:
                outcomes.append(("ok", batch["batch_id"]))
        except DrillError as exc:
            with outcomes_lock:
                outcomes.append(("err", exc.code))

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(race, range(16)))

    winners = [value for kind, value in outcomes if kind == "ok"]
    errors = [value for kind, value in outcomes if kind == "err"]
    assert len(winners) == 1, outcomes
    assert set(errors) <= {"capacity_exhausted", "capacity_exceeded"}
    assert len(errors) == 15

    view = store.get_step(step)
    w_batches = [b for b in view["batches"] if b["process_id"] == "w"]
    assert len(w_batches) == 1
    assert w_batches[0]["sample_ids"] == samples[:5]
    quota = store.get_capacity(step, "w")
    assert quota["outstanding_uncredited"] == 5
    assert quota["remaining_capacity"] == 0
    assert store._step(step).recompute_outstanding("w") == 5


def test_concurrent_assists_omitted_count_race():
    """count omitted -> auto take min(remaining, available); cap 3 => one
    winning batch of exactly 3 samples."""
    store.__init__()
    step = "race-auto-count"
    samples = [f"s{i}" for i in range(20)]
    store.create_step(step, samples)
    store.register_capacity(step, "w", 3)
    store.claim_batch(step, 1, "slow", samples)

    barrier = threading.Barrier(12)
    results: list[DrillError | dict] = []
    lock = threading.Lock()

    def race(_: int) -> None:
        barrier.wait()
        try:
            result = store.assist(step, "w", 1, None, None)
        except DrillError as exc:
            result = exc
        with lock:
            results.append(result)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(race, range(12)))

    wins = [r for r in results if not isinstance(r, DrillError)]
    failures = [r for r in results if isinstance(r, DrillError)]
    assert len(wins) == 1
    assert wins[0]["sample_ids"] == samples[:3]
    assert all(exc.status == 409 for exc in failures)
    step_obj = store._step(step)
    assert step_obj.process_outstanding["w"] == 3
    assert step_obj.recompute_outstanding("w") == 3


def test_incremental_counters_match_full_scan_under_random_sequence():
    """Property check: after every mixed operation the incremental counters and
    the open-batch index equal the original recomputation semantics."""
    rng = random.Random(20261206)
    store.__init__()
    step = "random-invariant"
    samples = [f"s{i}" for i in range(12)]
    store.create_step(step, samples)
    processes = ["p0", "p1", "p2", "p3"]
    for pid in processes:
        store.register_capacity(step, pid, rng.randint(1, 8))

    next_batch = 1
    for op_index in range(400):
        step_obj = store._step(step)
        action = rng.choice(["claim", "assist", "report", "report", "return-ish"])
        try:
            if action == "claim":
                pid = rng.choice(processes)
                k = rng.randint(1, 5)
                chosen = rng.sample(samples, k)
                store.claim_batch(step, next_batch, pid, chosen)
                next_batch += 1
            elif action == "assist":
                pid = rng.choice(processes)
                sources = [b for b in step_obj.batches.values()]
                if not sources:
                    continue
                source = rng.choice(sources)
                count = rng.choice([None, 1, 2, 3, 5])
                store.assist(step, pid, source.batch_id, count, next_batch)
                next_batch += 1
            else:
                if not step_obj.batches:
                    continue
                batch = rng.choice(list(step_obj.batches.values()))
                pid = batch.process_id
                dim = rng.choice([1, 2])
                gradient = [float(rng.randint(0, 9)) for _ in range(dim)]
                try:
                    store.report(step, batch.batch_id, pid, gradient)
                except DrillError:
                    # Wrong process / repeat report / dim mismatch are all
                    # valid rejection paths; state must stay consistent.
                    pass
        except DrillError:
            # Rejected claim/assist must not have mutated accounting.
            pass

        # --- invariant checks -------------------------------------------------
        for pid in processes:
            incremental = step_obj.process_outstanding.get(pid, 0)
            full_scan = step_obj.recompute_outstanding(pid)
            assert incremental == full_scan, (
                op_index, pid, incremental, full_scan
            )
            assert step_obj.capacity_view(pid)["remaining_capacity"] == max(
                0, step_obj.capacities[pid] - full_scan
            )

        for sample in samples:
            index_members = step_obj.sample_open_batches.get(sample)
            if sample in step_obj.credited:
                assert index_members is None, (sample, "credited key must be dropped")
                continue
            expected = {
                b.batch_id
                for b in step_obj.batches.values()
                if b.status == "open" and sample in b.sample_ids
            }
            # Empty index sets are deleted eagerly, so None and set() agree.
            assert (index_members or set()) == expected, (
                sample,
                index_members,
                expected,
            )

        # Every counter is non-negative and never exceeds the total occurrences
        # across open batches.
        for pid, value in step_obj.process_outstanding.items():
            assert value >= 0
            assert value <= sum(
                len(b.sample_ids)
                for b in step_obj.batches.values()
                if b.process_id == pid and b.status == "open"
            )


def test_quota_read_is_constant_time_under_large_backlog():
    """Loose scaling guard: thousands of foreign/ended batches must not make
    the O(1) quota read slow."""
    store.__init__()
    step = "scaling"
    samples = [f"s{i}" for i in range(64)]
    store.create_step(step, samples)
    store.register_capacity(step, "idle", 10**9)
    store.claim_batch(step, 1, "slow", samples)
    # Target process's own in-flight batches (overlapping cyclic windows).
    for i in range(200):
        window = [samples[(i + j) % len(samples)] for j in range(4)]
        store.claim_batch(step, 10_000 + i, "idle", window)
    # Foreign backlog: 4000 other open batches plus the 4000 batches below,
    # which get reported and end as credited/returned.
    bid = 20_000
    for i in range(4_000):
        window = [samples[(i + j) % len(samples)] for j in range(8)]
        store.claim_batch(step, bid, f"other-{i % 16}", window)
        bid += 1
    # End the foreign batches: the first credits s0..s7 (dim 1); windows that
    # overlap credited samples are returned, disjoint windows credit in turn.
    for i in range(4_000):
        batch_id = 20_000 + i
        try:
            store.report(step, batch_id, f"other-{i % 16}", [1.0])
        except DrillError:
            pass
    import time

    step_obj = store._step(step)
    start = time.perf_counter()
    for _ in range(2000):
        view = step_obj.capacity_view("idle")
    elapsed = time.perf_counter() - start
    assert view["outstanding_uncredited"] == step_obj.recompute_outstanding("idle")
    # Very loose bound for shared/loaded CI: 2000 reads under 2 seconds.
    assert elapsed < 2.0, elapsed
