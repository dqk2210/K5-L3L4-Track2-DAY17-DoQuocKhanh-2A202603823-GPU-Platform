"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue- and arrival-rate-aware autoscaler accounting for cold start and starting workers.

    Estimates instantaneous arrival rate from served work + queue delta, projects upward
    trends proportional to cold start, adds backlog-drain capacity, and stabilizes scale-down.
    """
    cap = max(obs.capacity, 1e-6)
    current = obs.ready + obs.starting

    # 1. Estimate arrival rate (tasks/s) from conservation of queue flow
    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    if prev_t is None or obs.t <= prev_t:
        lam_inst = float(obs.running + obs.waiting)
    else:
        dt = float(obs.t - prev_t)
        if obs.waiting == 0 and prev_w == 0:
            lam_inst = float(obs.running)
        else:
            lam_inst = max(0.0, obs.running + (obs.waiting - prev_w) / dt)
    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting

    # 2. Dual-EMA smoothing to capture true ramp-up without overreacting to Poisson noise
    lam_fast = mem.get("lam_fast", lam_inst)
    lam_slow = mem.get("lam_slow", lam_inst)
    lam_fast = 0.55 * lam_inst + 0.45 * lam_fast
    lam_slow = 0.20 * lam_inst + 0.80 * lam_slow
    mem["lam_fast"] = lam_fast
    mem["lam_slow"] = lam_slow

    trend = max(0.0, lam_fast - lam_slow)
    lookahead_gain = min(obs.cold_s / 15.0, 2.0)
    lam_proj = max(lam_fast, lam_inst * 0.8) + trend * lookahead_gain

    # 3. Desired total workers (ready + starting): steady-state headroom + backlog drain
    target_util = 0.75 if obs.cold_s >= 15.0 else 0.82
    need_flow = math.ceil(lam_proj / (cap * target_util))

    drain_s = max(float(DECIDE_EVERY), min(15.0, 0.5 * obs.cold_s + 5.0))
    need_drain = math.ceil((lam_fast + obs.waiting / drain_s) / cap) if obs.waiting > 0 else 0

    raw_desired = max(MIN_WORKERS, need_flow, need_drain)

    # 4. Stabilization window on scale-down (avoid paying repeated cold starts)
    window = max(15.0, min(25.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]

    desired = raw_desired
    if desired < current:
        if obs.waiting > 0:
            desired = current
        else:
            desired = max(d for _, d in hist)

    return max(MIN_WORKERS, min(MAX_WORKERS, int(desired)))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
