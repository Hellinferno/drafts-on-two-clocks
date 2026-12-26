"""Official-envelope stress test and profiler for Drafts on Two Clocks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import make_baseline_engine, run_oracle
from engine.driver import EngineContext, compute_metrics, run_replay, run_warmup
from submission import make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def build_envelope_stress_traces(eos_id: int) -> tuple[list[dict], list[dict]]:
    """Build 24-request Burst and 24-request Pressure stress traces covering envelope bounds."""
    torch.manual_seed(2026)
    base_a = [100, 200, 300, eos_id, 400, 500] * 20
    base_b = [111, 222, eos_id, 333, 444, 555] * 25

    # 1. Burst stress: 24 requests, prompt lengths 1..768 (non-64/128-aligned), output 1..64,
    #    simultaneous & irregular arrivals, eos_id embedded in prompts, shared prefixes.
    burst_specs = [
        (0.0, 1, 1),
        (0.0, 7, 64),
        (0.0, 63, 12),
        (0.0, 64, 3),
        (0.0, 65, 16),
        (0.0, 127, 24),
        (15.0, 128, 32),
        (15.0, 129, 8),
        (25.0, 255, 48),
        (40.0, 256, 1),
        (40.0, 383, 19),
        (55.0, 511, 24),
        (70.0, 512, 16),
        (70.0, 513, 64),
        (90.0, 640, 12),
        (110.0, 767, 8),
        (120.0, 768, 24),
        (120.0, 17, 5),
        (135.0, 193, 33),
        (150.0, 321, 7),
        (165.0, 449, 20),
        (180.0, 577, 15),
        (200.0, 705, 10),
        (220.0, 768, 4),
    ]
    burst_reqs = []
    for i, (arr_ms, plen, out_len) in enumerate(burst_specs):
        if i % 3 == 0:
            raw = (base_a * ((plen // len(base_a)) + 1))[:plen]
        elif i % 3 == 1:
            raw = (base_b * ((plen // len(base_b)) + 1))[:plen]
        else:
            raw = torch.randint(10, 5000, (plen,)).tolist()
            if plen >= 3:
                raw[plen // 2] = eos_id
        burst_reqs.append(
            {
                "request_id": f"stress-b-{i:02d}",
                "arrival_ms": arr_ms,
                "prompt_ids": raw,
                "output_tokens": out_len,
            }
        )

    # 2. Pressure stress: 4 steady streams (lengths 65..193, out 12..64) + 20 delayed requests
    #    (lengths 1..768, out 1..32, offsets 0..300 ms).
    pressure_reqs = [
        {
            "request_id": f"stress-p-steady-{i}",
            "arrival_ms": 0.0,
            "prompt_ids": (base_a * 4)[: plen],
            "output_tokens": out_len,
            "steady": True,
        }
        for i, (plen, out_len) in enumerate([(65, 48), (128, 64), (129, 32), (193, 24)])
    ]
    delayed_specs = [
        (0.0, 768, 16),
        (0.0, 767, 12),
        (20.0, 513, 8),
        (20.0, 1, 1),
        (40.0, 640, 16),
        (60.0, 385, 24),
        (80.0, 768, 16),
        (80.0, 255, 8),
        (100.0, 511, 16),
        (120.0, 127, 32),
        (140.0, 768, 12),
        (140.0, 63, 4),
        (160.0, 768, 16),
        (180.0, 300, 8),
        (200.0, 450, 12),
        (220.0, 768, 8),
        (240.0, 199, 16),
        (260.0, 768, 4),
        (280.0, 99, 8),
        (300.0, 768, 8),
    ]
    for i, (off_ms, plen, out_len) in enumerate(delayed_specs):
        raw = (base_b * ((plen // len(base_b)) + 1))[:plen]
        pressure_reqs.append(
            {
                "request_id": f"stress-p-delay-{i:02d}",
                "arrival_ms": off_ms,
                "prompt_ids": raw,
                "output_tokens": out_len,
                "steady": False,
            }
        )

    return burst_reqs, pressure_reqs


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    assert gpu_name.split()[-1] == "T4", f"Expected T4, got {gpu_name}"
    print(f"GPU: {gpu_name}")

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, torch_dtype=torch.float16
    ).to("cuda").eval()
    eos_id = int(tokenizer.eos_token_id)
    ctx = EngineContext(target=model, device="cuda", eos_id=eos_id, max_active=8)

    burst_reqs, pressure_reqs = build_envelope_stress_traces(eos_id)
    run_warmup(lambda: make_engine(ctx, "optimized"))

    for name, reqs, is_pressure in [
        ("stress_burst_24", burst_reqs, False),
        ("stress_pressure_24", pressure_reqs, True),
    ]:
        steady_ids = [r["request_id"] for r in reqs if r.get("steady", False)] if is_pressure else None
        oracle = run_oracle(model, "cuda", reqs, chunk_size=128)

        base_eng = make_baseline_engine(ctx, chunk_size=128)
        t0 = time.perf_counter()
        base_trial = run_replay(base_eng, reqs, device="cuda", is_pressure=is_pressure)
        base_wall = (time.perf_counter() - t0) * 1000.0
        base_m = compute_metrics(base_trial, steady_ids=steady_ids, oracle_tokens=oracle)
        assert base_m["exact_request_fraction"] == 1.0, f"{name} baseline exactness={base_m['exact_request_fraction']}"

        opt_eng = make_engine(ctx, "optimized")
        t0 = time.perf_counter()
        opt_trial = run_replay(opt_eng, reqs, device="cuda", is_pressure=is_pressure)
        opt_wall = (time.perf_counter() - t0) * 1000.0
        opt_m = compute_metrics(opt_trial, steady_ids=steady_ids, oracle_tokens=oracle)
        assert opt_m["exact_request_fraction"] == 1.0, f"{name} optimized exactness={opt_m['exact_request_fraction']}"

        print(f"\n=== {name} (24 requests) ===")
        print(f"  baseline : wall={base_wall:.1f}ms, metrics={ {k: round(v, 2) for k, v in base_m.items()} }")
        print(f"  optimized: wall={opt_wall:.1f}ms, metrics={ {k: round(v, 2) for k, v in opt_m.items()} }")
        print(f"  opt stats: {opt_eng.stats}")
        assert opt_m["makespan_ms"] <= 1.25 * base_m["makespan_ms"], "Makespan guard exceeded"
        assert opt_wall < 90000.0, "Exceeded 90s replay limit"


if __name__ == "__main__":
    main()
