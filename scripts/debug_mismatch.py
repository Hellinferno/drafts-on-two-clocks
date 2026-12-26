"""Diagnose exact mismatch in pressure/optimized vs oracle on T4."""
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
from engine.driver import EngineContext, run_replay
from engine.optimized import TwoClocksEngine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, torch_dtype=torch.float16
    ).to("cuda").eval()
    eos_id = int(tokenizer.eos_token_id)

    requests = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))["pressure"]
    oracle = run_oracle(model, "cuda", requests, chunk_size=128)

    for label, kwargs in [
        ("opt_64_512", dict(variant="optimized", decode_chunk_size=64, idle_chunk_size=512)),
        ("opt_128_512", dict(variant="optimized", decode_chunk_size=128, idle_chunk_size=512)),
        ("ablation_512", dict(variant="ablation", decode_chunk_size=64, idle_chunk_size=512)),
    ]:
        ctx = EngineContext(target=model, device="cuda", eos_id=eos_id, max_active=8)
        eng = TwoClocksEngine(ctx, **kwargs)
        trial = run_replay(eng, requests, device="cuda", is_pressure=True)
        diffs = []
        for r in requests:
            rid = r["request_id"]
            got = trial[rid]["token_ids"]
            exp = oracle[rid]
            if got != exp:
                pos = next(i for i, (a, b) in enumerate(zip(got, exp)) if a != b)
                diffs.append((rid, pos, got[pos], exp[pos]))
        print(f"{label}: {len(requests) - len(diffs)}/{len(requests)} exact. diffs={diffs}")


if __name__ == "__main__":
    main()
