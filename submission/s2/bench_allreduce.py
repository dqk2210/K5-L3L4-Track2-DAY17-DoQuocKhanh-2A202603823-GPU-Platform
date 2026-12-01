"""Bonus 3 (+2 pts) · torch.distributed (gloo on CPU) all-reduce vs ring formula.

Runs all-reduce with N = 2, 3, 4 CPU processes across tensor sizes S = 1, 4, 16, 64 MB,
verifies numerical correctness, measures median latency, and compares against the
theoretical ring all-reduce formula:
    T_ring(N, S) = 2 * (N - 1) / N * (S / B)

Run from repo root:
    python submission/s2/bench_allreduce.py
"""
from __future__ import annotations

import json
import os
import socket
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "s2" / "bonus_allreduce.json"

WORLD_SIZES = [2, 3, 4]
SIZES_MB = [1, 4, 16, 64]
WARMUP_ITERS = 3
MEASURE_ITERS = 15


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world_size: int, port: int, sizes_mb: list[int], tmp_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("USE_LIBUV", "0")

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        rows = []
        expected_sum = world_size * (world_size + 1) / 2.0
        for mb in sizes_mb:
            numel = (mb * 1024 * 1024) // 4  # float32 = 4 bytes
            # 1. Correctness check
            x = torch.full((numel,), float(rank + 1), dtype=torch.float32)
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
            ok = bool(torch.allclose(x[:1024], torch.full((1024,), expected_sum)))

            # 2. Warmup
            buf = torch.ones((numel,), dtype=torch.float32)
            for _ in range(WARMUP_ITERS):
                dist.barrier()
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                buf.fill_(1.0)

            # 3. Timed iterations
            times_ms = []
            for _ in range(MEASURE_ITERS):
                buf.fill_(1.0)
                dist.barrier()
                t0 = time.perf_counter()
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                times_ms.append(dt_ms)

            if rank == 0:
                med_ms = statistics.median(times_ms)
                p95_ms = sorted(times_ms)[int(0.95 * (len(times_ms) - 1))]
                ring_factor = 2.0 * (world_size - 1) / world_size
                size_bytes = mb * 1024 * 1024
                # Effective per-rank ring bandwidth: B_eff = (2*(N-1)/N * S) / T
                alg_bw_gb_s = (size_bytes / 1e9) / (med_ms / 1000.0)
                bus_bw_gb_s = ring_factor * alg_bw_gb_s
                rows.append({
                    "N": world_size,
                    "size_mb": mb,
                    "size_bytes": size_bytes,
                    "ring_factor": round(ring_factor, 4),
                    "correct": ok,
                    "median_ms": round(med_ms, 3),
                    "p95_ms": round(p95_ms, 3),
                    "alg_bw_gb_s": round(alg_bw_gb_s, 3),
                    "bus_bw_gb_s": round(bus_bw_gb_s, 3),
                })
        if rank == 0:
            Path(tmp_path).write_text(json.dumps(rows), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main() -> None:
    mp.set_start_method("spawn", force=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []

    print("Bonus 3 · torch.distributed (gloo, CPU) all-reduce benchmark")
    print(f"PyTorch {torch.__version__} | N={WORLD_SIZES} | sizes={SIZES_MB} MB\n")

    for n in WORLD_SIZES:
        port = _free_port()
        tmp = OUT_PATH.with_name(f"_tmp_allreduce_n{n}.json")
        mp.spawn(_worker, args=(n, port, SIZES_MB, str(tmp)), nprocs=n, join=True)
        all_rows.extend(json.loads(tmp.read_text(encoding="utf-8")))
        tmp.unlink(missing_ok=True)

    # Reference bandwidth B from N=2, largest tensor (64 MB): ring_factor = 1.0
    ref_row = next(r for r in all_rows if r["N"] == 2 and r["size_mb"] == max(SIZES_MB))
    b_ref_gb_s = ref_row["bus_bw_gb_s"]

    print(f"Reference ring bandwidth B (from N=2, S={ref_row['size_mb']} MB): {b_ref_gb_s:.3f} GB/s\n")
    hdr = f"{'N':>3}  {'S(MB)':>6}  {'2(N-1)/N':>8}  {'Meas(ms)':>9}  {'Ring(ms)':>9}  {'Meas/Ring':>9}  {'BusBW(GB/s)':>11}  {'OK':>3}"
    print(hdr)
    print("-" * len(hdr))
    for r in all_rows:
        t_ring_ms = (r["ring_factor"] * (r["size_bytes"] / 1e9) / b_ref_gb_s) * 1000.0
        ratio = r["median_ms"] / t_ring_ms
        r["t_ring_ms"] = round(t_ring_ms, 3)
        r["meas_over_ring"] = round(ratio, 3)
        print(
            f"{r['N']:3d}  {r['size_mb']:6d}  {r['ring_factor']:8.3f}  "
            f"{r['median_ms']:9.2f}  {t_ring_ms:9.2f}  {ratio:8.2f}x  "
            f"{r['bus_bw_gb_s']:11.3f}  {'YES' if r['correct'] else 'NO':>3}"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "torch": torch.__version__,
        "backend": "gloo",
        "device": "cpu",
        "world_sizes": WORLD_SIZES,
        "sizes_mb": SIZES_MB,
        "warmup_iters": WARMUP_ITERS,
        "measure_iters": MEASURE_ITERS,
        "b_ref_gb_s": b_ref_gb_s,
        "rows": all_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
