"""Reproducible practice experiment runner producing results/practice.json."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import make_baseline_engine, run_oracle
from engine.driver import EngineContext, compute_metrics, run_replay, run_warmup
from submission import make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def _factory_for(ctx: EngineContext, variant_name: str):
    if variant_name == "baseline":
        return lambda: make_baseline_engine(ctx, chunk_size=128)
    return lambda: make_engine(ctx, variant_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA required"
        gpu_name = torch.cuda.get_device_name(0)
        assert gpu_name.split()[-1] == "T4", f"Expected T4 GPU, got {gpu_name}"
    else:
        gpu_name = "cpu"

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, torch_dtype=dtype
    ).to(args.device).eval()

    eos_id = int(tokenizer.eos_token_id)
    ctx = EngineContext(target=model, device=args.device, eos_id=eos_id, max_active=8)

    if not args.inputs.is_file():
        from benchmark.prepare_inputs import PUBLIC_DATA, prepare

        requests_map = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
        args.inputs.write_text(json.dumps(requests_map, indent=2) + "\n", encoding="utf-8")
    else:
        requests_map = json.loads(args.inputs.read_text(encoding="utf-8"))

    oracles: dict[str, dict[str, list[int]]] = {}
    for w_name in ("burst", "pressure"):
        oracles[w_name] = run_oracle(model, args.device, requests_map[w_name], chunk_size=128)

    output: dict[str, Any] = {
        "environment": {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {"burst": {}, "pressure": {}},
    }

    summary: dict[str, dict[str, dict[str, float]]] = {"burst": {}, "pressure": {}}

    for w_name in ("burst", "pressure"):
        requests = requests_map[w_name]
        is_pressure = w_name == "pressure"
        steady_ids = (
            [r["request_id"] for r in requests if r.get("steady", False)] if is_pressure else None
        )
        for variant_name in ("baseline", "optimized", "ablation"):
            factory = _factory_for(ctx, variant_name)
            run_warmup(factory)

            trials: list[dict[str, Any]] = []
            trial_metrics: list[dict[str, float]] = []
            trial_stats: list[dict[str, int]] = []
            for t_idx in range(args.trials):
                engine = factory()
                trial = run_replay(
                    engine,
                    requests,
                    device=args.device,
                    is_pressure=is_pressure,
                    track_cuda_mem=(args.device == "cuda"),
                )
                m = compute_metrics(trial, steady_ids=steady_ids, oracle_tokens=oracles[w_name])
                assert m["exact_request_fraction"] == 1.0, (
                    f"{w_name}/{variant_name} trial {t_idx} exactness={m['exact_request_fraction']}"
                )
                trials.append(trial)
                trial_metrics.append(m)
                if hasattr(engine, "stats"):
                    trial_stats.append(dict(engine.stats))

            output["workloads"][w_name][variant_name] = {"trials": trials}
            med = {
                k: statistics.median(tm[k] for tm in trial_metrics)
                for k in trial_metrics[0].keys()
            }
            summary[w_name][variant_name] = med
            print(f"[{w_name}/{variant_name}] median: " + ", ".join(f"{k}={v:.2f}" for k, v in med.items()))
            if trial_stats:
                med_stats = {
                    k: int(statistics.median(ts[k] for ts in trial_stats))
                    for k in trial_stats[0].keys()
                }
                print(f"[{w_name}/{variant_name}] median stats: {med_stats}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
