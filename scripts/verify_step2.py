"""Verify FIFO baseline exact greedy token parity on public-inputs.json (Colab T4)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import make_baseline_engine, run_oracle
from engine.driver import EngineContext, compute_metrics, run_replay, run_warmup

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA required for T4 verification"
        gpu_name = torch.cuda.get_device_name(0)
        assert gpu_name.split()[-1] == "T4", f"Expected T4 GPU, got {gpu_name}"
        print(f"GPU: {gpu_name}")

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, torch_dtype=dtype
    ).to(args.device).eval()

    eos_id = int(tokenizer.eos_token_id)
    ctx = EngineContext(target=model, device=args.device, eos_id=eos_id, max_active=8)

    print("Running warmup...")
    run_warmup(lambda: make_baseline_engine(ctx, chunk_size=128))

    data = json.loads(args.inputs.read_text(encoding="utf-8"))
    for workload_name in ("burst", "pressure"):
        requests = data[workload_name]
        is_pressure = workload_name == "pressure"
        steady_ids = [r["request_id"] for r in requests if r.get("steady", False)] if is_pressure else None

        print(f"\n[{workload_name}] Running independent oracle ({len(requests)} requests)...")
        oracle = run_oracle(model, args.device, requests, chunk_size=128)

        print(f"[{workload_name}] Running FIFO baseline replay...")
        engine = make_baseline_engine(ctx, chunk_size=128)
        trial = run_replay(engine, requests, device=args.device, is_pressure=is_pressure)
        metrics = compute_metrics(trial, steady_ids=steady_ids, oracle_tokens=oracle)

        assert metrics["exact_request_fraction"] == 1.0, (
            f"{workload_name} parity failed: exact_request_fraction={metrics['exact_request_fraction']}"
        )
        print(f"[{workload_name}] EXACT PARITY VERIFIED (1.0)")
        for k, v in metrics.items():
            print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
