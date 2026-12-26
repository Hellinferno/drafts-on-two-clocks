"""Unit tests for submission.make_engine ('optimized' and 'ablation') parity and edge cases."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import run_oracle
from engine.driver import EngineContext, compute_metrics, run_replay
from submission import make_engine
from tests.test_baseline import CanaryMockTarget


class TestOptimizedAndAblation(unittest.TestCase):
    def test_canary_both_variants(self) -> None:
        canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
        for variant in ("optimized", "ablation"):
            mock_target = CanaryMockTarget(canary["next_token_logits"])
            ctx = EngineContext(
                target=mock_target,
                device="cpu",
                eos_id=canary["eos_id"],
                max_active=8,
            )
            engine = make_engine(ctx, variant)
            trial = run_replay(engine, [canary["request"]], device="cpu", track_cuda_mem=False)
            rid = canary["request"]["request_id"]
            self.assertEqual(trial[rid]["token_ids"], canary["expected_token_ids"])

    def test_exact_parity_with_prefix_reuse_and_queueing(self) -> None:
        torch.manual_seed(42)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).eval()
        shared_prefix = torch.randint(0, 64, (96,)).tolist()

        # 12 requests: shared prefixes, non-aligned lengths, output_tokens=1..6, >8 queued
        requests = [
            {
                "request_id": f"r-{i}",
                "arrival_ms": float(i),
                "prompt_ids": (
                    shared_prefix + torch.randint(0, 64, (extra,)).tolist()
                    if i % 2 == 0
                    else torch.randint(0, 64, (extra + 10,)).tolist()
                ),
                "output_tokens": (i % 5) + 1,
            }
            for i, extra in enumerate([1, 5, 35, 70, 120, 40, 2, 80, 15, 65, 33, 100])
        ]
        oracle = run_oracle(model, "cpu", requests, chunk_size=128)

        for variant in ("optimized", "ablation"):
            ctx = EngineContext(target=model, device="cpu", eos_id=0, max_active=8)
            engine = make_engine(ctx, variant)
            trial = run_replay(engine, requests, device="cpu", track_cuda_mem=False)
            metrics = compute_metrics(trial, oracle_tokens=oracle)
            self.assertEqual(metrics["exact_request_fraction"], 1.0, f"failed for {variant}")
            self.assertGreater(engine.stats["prefix_hit_tokens"], 0)
            for req in requests:
                rid = req["request_id"]
                self.assertEqual(trial[rid]["token_ids"], oracle[rid])

    def test_pressure_parity_both_variants(self) -> None:
        torch.manual_seed(7)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).eval()
        common = torch.randint(0, 64, (64,)).tolist()

        requests = [
            {
                "request_id": f"s-{i}",
                "arrival_ms": 0.0,
                "prompt_ids": common + torch.randint(0, 64, (64,)).tolist(),
                "output_tokens": 10,
                "steady": True,
            }
            for i in range(4)
        ] + [
            {
                "request_id": f"d-{i}",
                "arrival_ms": float(i * 5),
                "prompt_ids": common + torch.randint(0, 64, (200,)).tolist(),
                "output_tokens": 4,
                "steady": False,
            }
            for i in range(6)
        ]
        oracle = run_oracle(model, "cpu", requests, chunk_size=128)
        steady_ids = [f"s-{i}" for i in range(4)]

        for variant in ("optimized", "ablation"):
            ctx = EngineContext(target=model, device="cpu", eos_id=0, max_active=8)
            engine = make_engine(ctx, variant)
            trial = run_replay(
                engine, requests, device="cpu", is_pressure=True, track_cuda_mem=False
            )
            metrics = compute_metrics(trial, steady_ids=steady_ids, oracle_tokens=oracle)
            self.assertEqual(metrics["exact_request_fraction"], 1.0, f"failed for {variant}")


if __name__ == "__main__":
    unittest.main()
