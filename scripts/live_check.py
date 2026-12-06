"""Live end-to-end check against a running uvicorn/FastAPI server.

Verifies over real HTTP (the same path Docker Compose serves):
  * /docs is served and the OpenAPI lists the quota endpoint;
  * cross-process immediate quota update after a credit;
  * whole-batch return releases the batch's remaining quota;
  * concurrent assists racing one allowance issue exactly one batch and
    failed claims do not deduct quota.

Usage:
    python scripts/live_check.py [BASE_URL]
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS = 0
FAIL = 0
PRINT_LOCK = threading.Lock()


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    with PRINT_LOCK:
        if condition:
            PASS += 1
            print(f"  PASS  {name}")
        else:
            FAIL += 1
            print(f"  FAIL  {name}  {detail}")


def main() -> int:
    with httpx.Client(base_url=BASE, timeout=10.0) as http:
        # -- /docs and OpenAPI ------------------------------------------------
        docs = http.get("/docs")
        check("GET /docs -> 200", docs.status_code == 200, docs.text[:200])
        check(
            "/docs HTML 含服务标题",
            "单步补算演练" in docs.text,
            docs.text[:200],
        )
        openapi = http.get("/openapi.json")
        check("GET /openapi.json -> 200", openapi.status_code == 200, openapi.text[:200])
        paths = openapi.json()["paths"]
        check(
            "OpenAPI 暴露 GET 额度查询",
            "/steps/{step_id}/capacity/{process_id}" in paths,
            str(sorted(paths)),
        )
        health = http.get("/health")
        check("GET /health ok", health.status_code == 200 and health.json()["status"] == "ok")

        step = "live-cross-process"
        samples = ["s1", "s2", "s3", "s4", "s5", "s6"]
        r = http.post("/steps", json={"step_id": step, "sample_ids": samples})
        check("POST /steps 201", r.status_code == 201, r.text)

        r = http.post(
            f"/steps/{step}/batches/claim",
            json={"batch_id": 1, "process_id": "slow", "sample_ids": samples},
        )
        check("slow claim batch 1", r.status_code == 201, r.text)

        r = http.post(
            f"/steps/{step}/capacity",
            json={"process_id": "a", "max_samples": 3},
        )
        check("capacity a=3", r.status_code == 200, r.text)
        r = http.post(
            f"/steps/{step}/assist",
            json={"process_id": "a", "source_batch_id": 1, "count": 3},
        )
        check("a assist batch 2 [s1..s3]", r.status_code == 201 and r.json()["sample_ids"] == ["s1", "s2", "s3"], r.text)

        r = http.post(
            f"/steps/{step}/capacity",
            json={"process_id": "b", "max_samples": 6},
        )
        check("capacity b=6", r.status_code == 200, r.text)
        r = http.post(
            f"/steps/{step}/batches/claim",
            json={"batch_id": 3, "process_id": "b", "sample_ids": ["s3", "s4", "s5"]},
        )
        check("b claim overlapping batch 3", r.status_code == 201, r.text)

        r = http.get(f"/steps/{step}/capacity/b")
        check("b quota before credit: outstanding=3 rem=3",
              r.status_code == 200 and r.json()["outstanding_uncredited"] == 3
              and r.json()["remaining_capacity"] == 3, r.text)

        # a reports first -> credits s1,s2,s3; b's batch 3 never reported.
        r = http.post(
            f"/steps/{step}/batches/2/report",
            json={"process_id": "a", "average_gradient": [10.0]},
        )
        check("a report batch 2 credited", r.status_code == 200
              and r.json()["batch"]["status"] == "credited", r.text)

        r = http.get(f"/steps/{step}/capacity/b")
        q = r.json()
        check("跨进程入账后 b 余量立即更新: outstanding=2 rem=4",
              r.status_code == 200 and q["outstanding_uncredited"] == 2
              and q["remaining_capacity"] == 4, r.text)

        # b reports its own overlapping batch -> whole batch returned.
        r = http.post(
            f"/steps/{step}/batches/3/report",
            json={"process_id": "b", "average_gradient": [9.0]},
        )
        check("b report batch 3 -> returned", r.status_code == 200
              and r.json()["batch"]["status"] == "returned"
              and r.json()["batch"]["missing_sample_ids"] == ["s4", "s5"], r.text)

        r = http.get(f"/steps/{step}/capacity/b")
        q = r.json()
        check("整批退回后释放仍占用额度: outstanding=0 rem=6",
              q["outstanding_uncredited"] == 0 and q["remaining_capacity"] == 6, r.text)

        # -- concurrent assist race over real HTTP ---------------------------
        race_step = "live-race"
        race_samples = [f"r{i}" for i in range(10)]
        http.post("/steps", json={"step_id": race_step, "sample_ids": race_samples})
        http.post(
            f"/steps/{race_step}/batches/claim",
            json={"batch_id": 1, "process_id": "slow", "sample_ids": race_samples},
        )
        http.post(
            f"/steps/{race_step}/capacity",
            json={"process_id": "racer", "max_samples": 5},
        )

        barrier = threading.Barrier(24)
        outcomes: list[tuple[int, str]] = []
        out_lock = threading.Lock()

        def racing(i: int) -> None:
            barrier.wait()
            resp = http.post(
                f"/steps/{race_step}/assist",
                json={
                    "process_id": "racer",
                    "source_batch_id": 1,
                    "count": 5,
                    "new_batch_id": 5000 + i,
                },
            )
            code = ""
            if resp.status_code != 201:
                try:
                    code = resp.json()["detail"]["code"]
                except Exception:
                    code = f"http_{resp.status_code}"
            with out_lock:
                outcomes.append((resp.status_code, code))

        with ThreadPoolExecutor(max_workers=24) as pool:
            list(pool.map(racing, range(24)))

        wins = [o for o in outcomes if o[0] == 201]
        losses = [o for o in outcomes if o[0] != 201]
        check("24 笔并发补算恰好 1 笔成功", len(wins) == 1, f"wins={len(wins)} outcomes={outcomes}")
        check("其余 23 笔全部 409 且为额度错误",
              len(losses) == 23 and all(code in {"capacity_exhausted", "capacity_exceeded"} for _, code in losses),
              str(outcomes))

        q = http.get(f"/steps/{race_step}/capacity/racer").json()
        check("竞态后计数器: outstanding=5 rem=0（失败领单未扣额度）",
              q["outstanding_uncredited"] == 5 and q["remaining_capacity"] == 0, str(q))
        view = http.get(f"/steps/{race_step}").json()
        racer_batches = [b for b in view["batches"] if b["process_id"] == "racer"]
        check("racer 名下只有 1 个补算批且含 5 个样本",
              len(racer_batches) == 1 and racer_batches[0]["sample_count"] == 5,
              str([(b["batch_id"], b["sample_count"]) for b in racer_batches]))

        # -- events stream sanity --------------------------------------------
        events = http.get(f"/steps/{step}/events").json()
        kinds = [e["type"] for e in events]
        check("事件流水包含入账与退回",
              "report_credited" in kinds and "report_returned" in kinds, str(kinds))

    print(f"\nlive check: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
