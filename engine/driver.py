"""Practice replay driver and metric computation for Drafts on Two Clocks."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass
class EngineContext:
    target: Any
    device: str
    eos_id: int
    max_active: int = 8


WARMUP_REQUESTS: list[dict[str, Any]] = [
    {
        "request_id": "warmup-0",
        "arrival_ms": 0.0,
        "prompt_ids": [17] * 32,
        "output_tokens": 3,
    },
    {
        "request_id": "warmup-1",
        "arrival_ms": 0.0,
        "prompt_ids": [21] * 160,
        "output_tokens": 3,
    },
]


def _strip_driver_fields(req: dict[str, Any], scheduled_arrival_ms: float) -> dict[str, Any]:
    return {
        "request_id": str(req["request_id"]),
        "arrival_ms": float(scheduled_arrival_ms),
        "prompt_ids": list(req["prompt_ids"]),
        "output_tokens": int(req["output_tokens"]),
    }


def run_warmup(engine_factory: Callable[[], Any]) -> None:
    """Run the mandatory two-request warmup outside the timed replay."""
    engine = engine_factory()
    run_replay(engine, WARMUP_REQUESTS, device="cpu", is_pressure=False, track_cuda_mem=False)


def run_replay(
    engine: Any,
    requests: list[dict[str, Any]],
    device: str = "cuda",
    is_pressure: bool = False,
    track_cuda_mem: bool = True,
    max_steps: int = 100000,
) -> dict[str, Any]:
    """Replay a trace against ``engine.step(arrivals, emit)`` and record timestamps."""
    if track_cuda_mem and device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    steady_ids: set[str] = set()
    pending: list[tuple[float, int, dict[str, Any]]] = []
    delayed: list[tuple[int, dict[str, Any]]] = []
    expected_lengths: dict[str, int] = {}

    for idx, req in enumerate(requests):
        rid = str(req["request_id"])
        expected_lengths[rid] = int(req["output_tokens"])
        if is_pressure and not req.get("steady", False):
            delayed.append((idx, req))
        else:
            if is_pressure and req.get("steady", False):
                steady_ids.add(rid)
            sched = float(req["arrival_ms"])
            pending.append((sched, idx, _strip_driver_fields(req, sched)))

    pending.sort(key=lambda item: (item[0], item[1]))

    records: dict[str, dict[str, Any]] = {}
    in_flight_ids: set[str] = set()
    completed_count = 0
    total_requests = len(requests)
    trigger_ms: float | None = None

    t0 = time.perf_counter()

    def now_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    step_idx = 0
    while completed_count < total_requests:
        step_idx += 1
        if step_idx > max_steps:
            raise RuntimeError(f"Replay exceeded max_steps={max_steps}")

        cur_ms = now_ms()
        if not in_flight_ids and pending and pending[0][0] > cur_ms:
            sleep_s = (pending[0][0] - cur_ms) / 1000.0
            if sleep_s > 0:
                time.sleep(sleep_s)
            cur_ms = now_ms()

        due: list[dict[str, Any]] = []
        while pending and pending[0][0] <= cur_ms:
            sched, _, clean_req = pending.pop(0)
            rid = clean_req["request_id"]
            records[rid] = {
                "token_ids": [],
                "scheduled_arrival_ms": sched,
                "commit_ms": [],
            }
            in_flight_ids.add(rid)
            due.append(clean_req)

        step_emits: dict[str, int] = {}

        def emit(request_id: str, token_id: int) -> None:
            nonlocal completed_count, trigger_ms
            if not isinstance(request_id, str):
                raise TypeError(f"emit request_id must be str, got {type(request_id)}")
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError(f"emit token_id must be Python int, got {type(token_id)}")
            if request_id not in records:
                raise KeyError(f"Unknown or unarrived request_id: {request_id}")

            step_emits[request_id] = step_emits.get(request_id, 0) + 1
            if step_emits[request_id] > 8:
                raise RuntimeError(f"Exceeded 8 commits in one step for {request_id}")

            rec = records[request_id]
            target_len = expected_lengths[request_id]
            if len(rec["token_ids"]) >= target_len:
                raise RuntimeError(f"Too many tokens emitted for {request_id}")

            commit_t = now_ms()
            rec["token_ids"].append(token_id)
            rec["commit_ms"].append(commit_t)

            if (
                is_pressure
                and trigger_ms is None
                and request_id in steady_ids
                and len(rec["token_ids"]) == 4
            ):
                trigger_ms = commit_t
                for d_idx, d_req in delayed:
                    d_sched = trigger_ms + float(d_req["arrival_ms"])
                    pending.append((d_sched, d_idx, _strip_driver_fields(d_req, d_sched)))
                pending.sort(key=lambda item: (item[0], item[1]))
                delayed.clear()

            if len(rec["token_ids"]) == target_len:
                in_flight_ids.discard(request_id)
                completed_count += 1

        engine.step(due, emit)

    peak_mib = 0.0
    if track_cuda_mem and device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated() / (2**20)

    trial: dict[str, Any] = {"peak_allocated_mib": peak_mib}
    for req in requests:
        rid = str(req["request_id"])
        trial[rid] = records[rid]
    return trial


def nearest_rank_p95(values: list[float]) -> float:
    """Nearest-rank p95: 1-based index ceil(0.95 * n)."""
    if not values:
        raise ValueError("Cannot compute p95 of empty list")
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    return ordered[idx]


def compute_metrics(
    trial: dict[str, Any],
    steady_ids: list[str] | None = None,
    oracle_tokens: dict[str, list[int]] | None = None,
) -> dict[str, float]:
    """Compute Burst / Pressure metrics and optional oracle exactness for a trial."""
    req_ids = [k for k in trial.keys() if k != "peak_allocated_mib"]
    ttfts = [trial[rid]["commit_ms"][0] - trial[rid]["scheduled_arrival_ms"] for rid in req_ids]
    earliest_arrival = min(trial[rid]["scheduled_arrival_ms"] for rid in req_ids)
    final_commit = max(trial[rid]["commit_ms"][-1] for rid in req_ids)

    metrics: dict[str, float] = {
        "p95_ttft_ms": nearest_rank_p95(ttfts),
        "makespan_ms": final_commit - earliest_arrival,
        "peak_allocated_mib": float(trial["peak_allocated_mib"]),
    }

    if steady_ids:
        worst_gaps: list[float] = []
        for rid in steady_ids:
            commits = trial[rid]["commit_ms"]
            gaps = [commits[i + 1] - commits[i] for i in range(len(commits) - 1)]
            worst_gaps.append(max(gaps))
        metrics["p95_worst_gap_ms"] = nearest_rank_p95(worst_gaps)

    if oracle_tokens is not None:
        exact = sum(
            1 for rid in req_ids if trial[rid]["token_ids"] == oracle_tokens[rid]
        )
        metrics["exact_request_fraction"] = exact / len(req_ids)

    return metrics
