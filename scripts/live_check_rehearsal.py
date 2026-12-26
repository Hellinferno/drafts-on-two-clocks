"""Rehearse the 5-minute live technical check mini-trace (4 burst + 4 steady + 2 long)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import run_oracle
from engine.driver import EngineContext, compute_metrics, run_replay, run_warmup
from submission import make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, torch_dtype=torch.float16
    ).to("cuda").eval()
    eos_id = int(tokenizer.eos_token_id)
    ctx = EngineContext(target=model, device="cuda", eos_id=eos_id, max_active=8)

    data = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    mini_burst = data["burst"][:4]
    mini_pressure = [r for r in data["pressure"] if r.get("steady", False)][:4] + [
        r for r in data["pressure"] if not r.get("steady", False)
    ][:2]

    run_warmup(lambda: make_engine(ctx, "optimized"))

    for name, reqs, is_pressure in [
        ("live_mini_burst", mini_burst, False),
        ("live_mini_pressure", mini_pressure, True),
    ]:
        steady_ids = [r["request_id"] for r in reqs if r.get("steady", False)] if is_pressure else None
        oracle = run_oracle(model, "cuda", reqs, chunk_size=128)
        engine = make_engine(ctx, "optimized")
        trial = run_replay(engine, reqs, device="cuda", is_pressure=is_pressure)
        m = compute_metrics(trial, steady_ids=steady_ids, oracle_tokens=oracle)
        assert m["exact_request_fraction"] == 1.0, f"{name} exactness={m['exact_request_fraction']}"
        print(f"[{name}] exact=1.00, metrics={ {k: round(v, 2) for k, v in m.items()} }")
        print(f"[{name}] stats={engine.stats}")
        for req in reqs:
            rid = req["request_id"]
            rec = trial[rid]
            commits = rec["commit_ms"]
            max_gap = max((commits[i + 1] - commits[i] for i in range(len(commits) - 1)), default=0.0)
            print(
                f"  {rid}: scheduled_arrival_ms={rec['scheduled_arrival_ms']:.2f}, "
                f"first_commit_ms={commits[0]:.2f}, last_commit_ms={commits[-1]:.2f}, "
                f"max_gap_ms={max_gap:.2f}, tokens={len(commits)}"
            )


if __name__ == "__main__":
    main()
