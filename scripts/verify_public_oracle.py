"""Verify baseline, optimized, and ablation against official public-oracle.json on Colab T4."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import make_baseline_engine
from engine.driver import EngineContext, run_replay
from submission import make_engine


def main() -> None:
    fixture = json.loads((ROOT / "public-oracle.json").read_text(encoding="utf-8"))

    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    assert gpu_name == fixture["gpu"], f"Expected {fixture['gpu']}, got {gpu_name}"
    assert torch.__version__ == fixture["torch"], f"Expected torch {fixture['torch']}, got {torch.__version__}"
    assert transformers.__version__ == fixture["transformers"], (
        f"Expected transformers {fixture['transformers']}, got {transformers.__version__}"
    )

    tokenizer = AutoTokenizer.from_pretrained(fixture["target"], revision=fixture["revision"])
    model = Qwen2ForCausalLM.from_pretrained(
        fixture["target"], revision=fixture["revision"], torch_dtype=torch.float16
    ).to("cuda").eval()
    ctx = EngineContext(target=model, device="cuda", eos_id=int(tokenizer.eos_token_id), max_active=8)

    req = fixture["request"]
    expected = fixture["expected_token_ids"]

    for name, eng in [
        ("baseline", make_baseline_engine(ctx, chunk_size=128)),
        ("optimized", make_engine(ctx, "optimized")),
        ("ablation", make_engine(ctx, "ablation")),
    ]:
        trial = run_replay(eng, [req], device="cuda", is_pressure=False)
        got = trial[req["request_id"]]["token_ids"]
        assert got == expected, f"{name} mismatch: got {got}, expected {expected}"
        print(f"[{name}] public-oracle EXACT MATCH: {got} == {expected}")

    print("ALL VARIANTS PASSED OFFICIAL PUBLIC-ORACLE CANARY ON TESLA T4.")


if __name__ == "__main__":
    main()
