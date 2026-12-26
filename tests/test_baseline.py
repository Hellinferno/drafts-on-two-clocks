"""Unit tests for FIFO baseline engine, oracle parity, canary, and replay driver."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.baseline import make_baseline_engine, run_oracle
from engine.driver import EngineContext, compute_metrics, run_replay


class CanaryMockTarget:
    """Mock target returning the synthetic logits from adapter-canary.json."""

    def __init__(self, logits_rows: list[list[float]]) -> None:
        self.rows = logits_rows
        self.step_idx = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        seq_len = input_ids.shape[1]
        row = self.rows[self.step_idx]
        self.step_idx += 1
        vocab = len(row)
        logits = torch.zeros((1, seq_len, vocab), dtype=torch.float32)
        logits[0, -1] = torch.tensor(row, dtype=torch.float32)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class TestBaselineAndDriver(unittest.TestCase):
    def test_adapter_canary(self) -> None:
        canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
        mock_target = CanaryMockTarget(canary["next_token_logits"])
        ctx = EngineContext(
            target=mock_target,
            device="cpu",
            eos_id=canary["eos_id"],
            max_active=8,
        )
        engine = make_baseline_engine(ctx, chunk_size=128)
        trial = run_replay(engine, [canary["request"]], device="cpu", track_cuda_mem=False)
        rid = canary["request"]["request_id"]
        self.assertEqual(trial[rid]["token_ids"], canary["expected_token_ids"])

    def test_qwen2_tiny_oracle_parity_and_queueing(self) -> None:
        torch.manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).eval()
        ctx = EngineContext(target=model, device="cpu", eos_id=0, max_active=8)

        # 12 requests (> max_active=8), mixed lengths (non-aligned, multi-chunk) & budgets (1..6)
        requests = [
            {
                "request_id": f"r-{i}",
                "arrival_ms": float(i * 2),
                "prompt_ids": torch.randint(0, 64, (prompt_len,)).tolist(),
                "output_tokens": out_len,
            }
            for i, (prompt_len, out_len) in enumerate(
                [
                    (1, 1),
                    (5, 4),
                    (128, 3),
                    (129, 5),
                    (260, 2),
                    (33, 6),
                    (127, 1),
                    (200, 4),
                    (15, 3),
                    (140, 2),
                    (64, 5),
                    (256, 3),
                ]
            )
        ]

        oracle = run_oracle(model, "cpu", requests, chunk_size=128)
        engine = make_baseline_engine(ctx, chunk_size=128)
        trial = run_replay(engine, requests, device="cpu", track_cuda_mem=False)
        metrics = compute_metrics(trial, oracle_tokens=oracle)

        self.assertEqual(metrics["exact_request_fraction"], 1.0)
        for req in requests:
            rid = req["request_id"]
            self.assertEqual(trial[rid]["token_ids"], oracle[rid])

    def test_streaming_pressure_trigger_and_parity(self) -> None:
        torch.manual_seed(1)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).eval()
        ctx = EngineContext(target=model, device="cpu", eos_id=0, max_active=8)

        requests = [
            {
                "request_id": f"s-{i}",
                "arrival_ms": 0.0,
                "prompt_ids": torch.randint(0, 64, (20,)).tolist(),
                "output_tokens": 8,
                "steady": True,
            }
            for i in range(4)
        ] + [
            {
                "request_id": "d-0",
                "arrival_ms": 0.0,
                "prompt_ids": torch.randint(0, 64, (150,)).tolist(),
                "output_tokens": 3,
                "steady": False,
            },
            {
                "request_id": "d-1",
                "arrival_ms": 5.0,
                "prompt_ids": torch.randint(0, 64, (140,)).tolist(),
                "output_tokens": 3,
                "steady": False,
            },
        ]

        oracle = run_oracle(model, "cpu", requests, chunk_size=128)
        engine = make_baseline_engine(ctx, chunk_size=128)
        trial = run_replay(engine, requests, device="cpu", is_pressure=True, track_cuda_mem=False)
        steady_ids = [f"s-{i}" for i in range(4)]
        metrics = compute_metrics(trial, steady_ids=steady_ids, oracle_tokens=oracle)

        self.assertEqual(metrics["exact_request_fraction"], 1.0)
        self.assertGreater(trial["d-0"]["scheduled_arrival_ms"], 0.0)
        self.assertGreater(trial["d-1"]["scheduled_arrival_ms"], trial["d-0"]["scheduled_arrival_ms"])
        self.assertIn("p95_worst_gap_ms", metrics)


if __name__ == "__main__":
    unittest.main()
