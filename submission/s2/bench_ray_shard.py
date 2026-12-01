"""Bonus 4 (+1 pt) · Rewrite S2 Stage 5 (sharded parcel processing) with Ray local
and compare wall time, balance, correctness, and code complexity against multiprocessing spawn.

Install Ray first (inside .venv):
    python -m pip install ray

Run from repo root:
    python submission/s2/bench_ray_shard.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ray  # noqa: E402

from lab.s2.distdata import parcels, run as mp_run  # noqa: E402
from lab.s2.shard import shard_key, shard_of  # noqa: E402
from lab.s2.workloads import w2_checksum  # noqa: E402

OUT_PATH = ROOT / "results" / "s2" / "bonus_ray_shard.json"


@ray.remote
def _ray_shard_worker(rank: int, n: int, ids: list[str]) -> tuple[int, list[str], float]:
    t0 = time.perf_counter()
    mine = [p for p in ids if shard_of(shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    return rank, mine, time.perf_counter() - t0


def _summarize(got: list[tuple[int, list[str], float]], total: int, n: int, wall_s: float) -> dict:
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {r: len(m) for r, m, _ in got}
    secs = {r: round(s, 4) for r, _, s in got}
    return {
        "n": n,
        "total": total,
        "processed_once": sum(1 for v in seen.values() if v == 1),
        "duplicates": sum(1 for v in seen.values() if v > 1),
        "missing": total - len(seen),
        "per_worker": counts,
        "per_worker_s": secs,
        "wall_s": round(wall_s, 4),
        "imbalance": round(max(counts.values()) / max(1, total / n), 4),
    }


def main() -> None:
    n = 4
    ids = parcels()

    print("Bonus 4 · S2 Stage 5: multiprocessing (spawn) vs Ray local\n")

    # 1. Baseline: lab/s2/distdata.py (multiprocessing spawn)
    mp_res = mp_run(n)
    print(
        f"[mp spawn]     wall={mp_res['wall_s']:.3f}s | "
        f"once={mp_res['processed_once']}/{mp_res['total']} | "
        f"dup={mp_res['duplicates']} miss={mp_res['missing']} | "
        f"imbalance={mp_res['imbalance']:.2f}x"
    )

    # 2. Ray local: measure cluster init + first (cold) run + second (warm) run
    t_init0 = time.perf_counter()
    ray.init(num_cpus=n, include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)
    ray_init_s = time.perf_counter() - t_init0

    try:
        # Cold task run (worker processes start up inside Ray)
        t0 = time.perf_counter()
        ids_ref = ray.put(ids)
        got_cold = ray.get([_ray_shard_worker.remote(r, n, ids_ref) for r in range(n)])
        ray_cold_s = time.perf_counter() - t0
        cold_res = _summarize(got_cold, len(ids), n, ray_cold_s)

        # Warm task run (reusing live Ray workers + shared Object Store ref)
        t1 = time.perf_counter()
        got_warm = ray.get([_ray_shard_worker.remote(r, n, ids_ref) for r in range(n)])
        ray_warm_s = time.perf_counter() - t1
        warm_res = _summarize(got_warm, len(ids), n, ray_warm_s)
    finally:
        ray.shutdown()

    print(
        f"[ray init]     {ray_init_s:.3f}s (one-time local cluster startup)\n"
        f"[ray cold job] wall={cold_res['wall_s']:.3f}s (total w/ init={ray_init_s + cold_res['wall_s']:.3f}s) | "
        f"once={cold_res['processed_once']}/{cold_res['total']} | "
        f"dup={cold_res['duplicates']} miss={cold_res['missing']} | "
        f"imbalance={cold_res['imbalance']:.2f}x\n"
        f"[ray warm job] wall={warm_res['wall_s']:.3f}s | "
        f"speedup vs mp spawn={mp_res['wall_s'] / warm_res['wall_s']:.2f}x | "
        f"once={warm_res['processed_once']}/{warm_res['total']} | "
        f"imbalance={warm_res['imbalance']:.2f}x"
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ray_version": ray.__version__,
        "n_workers": n,
        "mp_spawn": {
            "wall_s": round(mp_res["wall_s"], 4),
            "processed_once": mp_res["processed_once"],
            "duplicates": mp_res["duplicates"],
            "missing": mp_res["missing"],
            "imbalance": round(mp_res["imbalance"], 4),
            "per_worker": mp_res["per_worker"],
            "per_worker_s": {k: round(v, 4) for k, v in mp_res["per_worker_s"].items()},
        },
        "ray_init_s": round(ray_init_s, 4),
        "ray_cold_job": cold_res,
        "ray_warm_job": warm_res,
        "warm_speedup_vs_mp": round(mp_res["wall_s"] / warm_res["wall_s"], 3),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
