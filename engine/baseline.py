"""Reference FIFO target-only baseline engine and independent oracle."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from transformers import DynamicCache


@dataclass
class _RequestState:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    phase: str = "prefill"  # "prefill" | "decode" | "done"
    prefill_pos: int = 0
    emitted: int = 0
    last_token: int | None = None
    cache: Any = field(default_factory=DynamicCache)


class FifoBaselineEngine:
    """Reference FIFO target-only engine matching the judge specification.

    Admits requests FIFO up to ``context.max_active`` (8). Each step:
      1. Decode one token for each already-decoding request in admission order.
      2. Run one ``chunk_size`` (128) prefill chunk for the oldest prefilling request.
      3. Commit the first token from the final prefill chunk's logits.
    """

    def __init__(self, context: Any, chunk_size: int = 128) -> None:
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = int(context.max_active)
        self.chunk_size = int(chunk_size)
        self.waiting: deque[dict[str, Any]] = deque()
        self.active: list[_RequestState] = []

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.popleft()
            self.active.append(
                _RequestState(
                    request_id=req["request_id"],
                    prompt_ids=list(req["prompt_ids"]),
                    output_tokens=int(req["output_tokens"]),
                )
            )

    def _forward(self, token_ids: list[int], cache: Any) -> tuple[int, Any]:
        input_tensor = torch.tensor([token_ids], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            out = self.target(
                input_ids=input_tensor,
                past_key_values=cache,
                use_cache=True,
            )
        next_token = int(out.logits[0, -1].argmax(dim=-1).item())
        return next_token, out.past_key_values

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            self.waiting.append(req)

        self._admit()

        # 1. Decode phase: 1 token per already-decoding request in admission order.
        for state in self.active:
            if state.phase != "decode":
                continue
            assert state.last_token is not None
            next_token, state.cache = self._forward([state.last_token], state.cache)
            state.last_token = next_token
            state.emitted += 1
            emit(state.request_id, next_token)
            if state.emitted >= state.output_tokens:
                state.phase = "done"

        # 2. Prefill phase: one chunk for the oldest request still in prefill.
        for state in self.active:
            if state.phase != "prefill":
                continue
            end = min(state.prefill_pos + self.chunk_size, len(state.prompt_ids))
            chunk = state.prompt_ids[state.prefill_pos : end]
            next_token, state.cache = self._forward(chunk, state.cache)
            state.prefill_pos = end
            if state.prefill_pos >= len(state.prompt_ids):
                state.last_token = next_token
                state.emitted += 1
                emit(state.request_id, next_token)
                state.phase = "done" if state.emitted >= state.output_tokens else "decode"
            break

        # 3. Free completed slots so waiting requests can be admitted next step.
        if any(s.phase == "done" for s in self.active):
            self.active = [s for s in self.active if s.phase != "done"]


def make_baseline_engine(context: Any, chunk_size: int = 128) -> FifoBaselineEngine:
    """Factory for the reference FIFO target-only baseline."""
    return FifoBaselineEngine(context, chunk_size=chunk_size)


def run_oracle(
    target: Any,
    device: str,
    requests: list[dict[str, Any]],
    chunk_size: int = 128,
) -> dict[str, list[int]]:
    """Independent per-request oracle using the same chunk size and greedy argmax."""
    outputs: dict[str, list[int]] = {}
    with torch.inference_mode():
        for req in requests:
            prompt_ids: list[int] = req["prompt_ids"]
            output_tokens: int = int(req["output_tokens"])
            cache: Any = DynamicCache()
            next_token = 0
            for start in range(0, len(prompt_ids), chunk_size):
                chunk = prompt_ids[start : start + chunk_size]
                inp = torch.tensor([chunk], device=device, dtype=torch.long)
                out = target(input_ids=inp, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_token = int(out.logits[0, -1].argmax(dim=-1).item())

            generated = [next_token]
            while len(generated) < output_tokens:
                inp = torch.tensor([[next_token]], device=device, dtype=torch.long)
                out = target(input_ids=inp, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_token = int(out.logits[0, -1].argmax(dim=-1).item())
                generated.append(next_token)

            outputs[req["request_id"]] = generated
    return outputs
