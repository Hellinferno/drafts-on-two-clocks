"""Optimized and ablation inference engines for Drafts on Two Clocks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import torch
import torch.nn.functional as F
from transformers import DynamicCache


@dataclass
class _OptRequestState:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    arrival_seq: int
    phase: str = "prefill"  # "prefill" | "decode" | "done"
    prefill_pos: int = 0
    emitted: int = 0
    last_token: int | None = None
    cache: Any = field(default_factory=DynamicCache)


class TwoClocksEngine:
    """Batched-decode + prefix-cached + SJF engine with adaptive prefill chunking.

    Variants:
      - ``"optimized"``: Enables batched decode alongside block-wise prefix KV
        reuse, SJF admission, and adaptive prefill chunking (128 tokens when
        decoding streams are active; 512 tokens when idle).
      - ``"ablation"``: Disables batched decode (runs 1-request-per-forward
        decode) while keeping prefix KV reuse, SJF admission, and adaptive
        prefill chunking.
    """

    def __init__(
        self,
        context: Any,
        variant: Literal["optimized", "ablation"] = "optimized",
        decode_chunk_size: int = 128,
        idle_chunk_size: int = 512,
        prefix_block_size: int = 64,
        max_prefix_entries: int = 64,
    ) -> None:
        if variant not in ("optimized", "ablation"):
            raise ValueError(f"Unsupported variant: {variant!r}")
        self.target = context.target
        self.device = context.device
        self.eos_id = int(context.eos_id)
        self.max_active = int(context.max_active)
        self.variant = variant
        self.batched_decode = variant == "optimized"
        self.adaptive_chunking = True
        self.decode_chunk_size = int(decode_chunk_size)
        self.idle_chunk_size = int(idle_chunk_size)
        self.prefix_block_size = int(prefix_block_size)
        self.max_prefix_entries = int(max_prefix_entries)

        self._arrival_counter = 0
        self.waiting: list[tuple[int, int, dict[str, Any]]] = []
        self.active: list[_OptRequestState] = []
        # Maps tuple(prefix_token_ids) -> list[(keys_tensor, values_tensor)] per layer
        self._prefix_cache: dict[tuple[int, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}

        # Internal counters for analysis/reporting
        self.stats = {
            "steps": 0,
            "decode_batches": 0,
            "decode_tokens": 0,
            "prefill_chunks": 0,
            "prefix_hit_tokens": 0,
        }

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            self.waiting.sort(key=lambda item: (item[0], item[1]))
            _, seq, req = self.waiting.pop(0)
            state = _OptRequestState(
                request_id=req["request_id"],
                prompt_ids=list(req["prompt_ids"]),
                output_tokens=int(req["output_tokens"]),
                arrival_seq=seq,
            )
            self._apply_prefix_cache(state)
            self.active.append(state)

    def _apply_prefix_cache(self, state: _OptRequestState) -> None:
        """Populate ``state.cache`` from the longest cached block-aligned prefix."""
        if not self._prefix_cache:
            return
        max_usable = len(state.prompt_ids) - 1
        if max_usable < self.prefix_block_size:
            return
        best_len = 0
        best_layers = None
        for end in range(
            (max_usable // self.prefix_block_size) * self.prefix_block_size,
            0,
            -self.prefix_block_size,
        ):
            key = tuple(state.prompt_ids[:end])
            if key in self._prefix_cache:
                best_len = end
                best_layers = self._prefix_cache[key]
                break
        if best_layers is not None:
            cache = DynamicCache()
            for l_idx, (k, v) in enumerate(best_layers):
                cache.update(k.clone(), v.clone(), l_idx)
            state.cache = cache
            state.prefill_pos = best_len
            self.stats["prefix_hit_tokens"] += best_len

    def _save_prefix_blocks(self, state: _OptRequestState) -> None:
        """Cache newly prefilled block-aligned prefixes from ``state.cache``."""
        layers = getattr(state.cache, "layers", None)
        if not layers:
            return
        cached_len = state.cache.get_seq_length()
        for end in range(self.prefix_block_size, cached_len + 1, self.prefix_block_size):
            if end > len(state.prompt_ids):
                break
            if len(self._prefix_cache) >= self.max_prefix_entries:
                break
            key = tuple(state.prompt_ids[:end])
            if key not in self._prefix_cache:
                self._prefix_cache[key] = [
                    (
                        layer.keys[:, :, :end, :].detach().clone(),
                        layer.values[:, :, :end, :].detach().clone(),
                    )
                    for layer in layers
                ]

    def _forward_single(self, token_ids: list[int], cache: Any) -> tuple[int, Any]:
        inp = torch.tensor([token_ids], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            out = self.target(input_ids=inp, past_key_values=cache, use_cache=True)
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        return next_tok, out.past_key_values

    def _run_decode_batch(
        self, decoding: list[_OptRequestState], emit: Callable[[str, int], None]
    ) -> None:
        if not decoding:
            return
        self.stats["decode_batches"] += 1
        self.stats["decode_tokens"] += len(decoding)

        if (
            not self.batched_decode
            or len(decoding) == 1
            or not getattr(decoding[0].cache, "layers", None)
        ):
            for state in decoding:
                assert state.last_token is not None
                next_tok, state.cache = self._forward_single([state.last_token], state.cache)
                state.last_token = next_tok
                state.emitted += 1
                emit(state.request_id, next_tok)
                if state.emitted >= state.output_tokens:
                    state.phase = "done"
            return

        caches = [s.cache for s in decoding]
        lens = [c.get_seq_length() for c in caches]
        max_len = max(lens)
        num_layers = len(caches[0].layers)

        batched_cache = DynamicCache()
        for l_idx in range(num_layers):
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for c, slen in zip(caches, lens):
                pad = max_len - slen
                k = c.layers[l_idx].keys
                v = c.layers[l_idx].values
                if pad > 0:
                    k = F.pad(k, (0, 0, pad, 0))
                    v = F.pad(v, (0, 0, pad, 0))
                ks.append(k)
                vs.append(v)
            batched_cache.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), l_idx)

        bsz = len(decoding)
        attn_mask = torch.zeros((bsz, max_len + 1), device=self.device, dtype=torch.long)
        for i, slen in enumerate(lens):
            attn_mask[i, max_len - slen :] = 1
        pos_ids = torch.tensor([[slen] for slen in lens], device=self.device, dtype=torch.long)
        cache_pos = torch.tensor([max_len], device=self.device, dtype=torch.long)
        input_ids = torch.tensor(
            [[s.last_token] for s in decoding], device=self.device, dtype=torch.long
        )

        with torch.inference_mode():
            out = self.target(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=cache_pos,
                past_key_values=batched_cache,
                use_cache=True,
            )

        next_tokens = out.logits[:, -1].argmax(dim=-1).tolist()
        out_layers = out.past_key_values.layers
        for i, state in enumerate(decoding):
            for l_idx in range(num_layers):
                state.cache.update(
                    out_layers[l_idx].keys[i : i + 1, :, -1:, :],
                    out_layers[l_idx].values[i : i + 1, :, -1:, :],
                    l_idx,
                )
            next_tok = int(next_tokens[i])
            state.last_token = next_tok
            state.emitted += 1
            emit(state.request_id, next_tok)
            if state.emitted >= state.output_tokens:
                state.phase = "done"

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        self.stats["steps"] += 1
        for req in arrivals:
            self._arrival_counter += 1
            self.waiting.append((len(req["prompt_ids"]), self._arrival_counter, req))

        self._admit()

        # 1. Batched decode for all currently decoding requests.
        decoding = [s for s in self.active if s.phase == "decode"]
        self._run_decode_batch(decoding, emit)

        # 2. Prefill one chunk for the shortest-remaining prefilling request.
        prefilling = [s for s in self.active if s.phase == "prefill"]
        if prefilling:
            target_req = min(
                prefilling,
                key=lambda s: (len(s.prompt_ids) - s.prefill_pos, s.arrival_seq),
            )
            has_active_decode = any(s.phase == "decode" for s in self.active)
            chunk_size = (
                self.decode_chunk_size
                if (self.adaptive_chunking and has_active_decode)
                else self.idle_chunk_size
            )
            end = min(target_req.prefill_pos + chunk_size, len(target_req.prompt_ids))
            chunk = target_req.prompt_ids[target_req.prefill_pos : end]
            self.stats["prefill_chunks"] += 1
            next_tok, target_req.cache = self._forward_single(chunk, target_req.cache)
            target_req.prefill_pos = end
            self._save_prefix_blocks(target_req)

            if target_req.prefill_pos >= len(target_req.prompt_ids):
                target_req.last_token = next_tok
                target_req.emitted += 1
                emit(target_req.request_id, next_tok)
                target_req.phase = (
                    "done" if target_req.emitted >= target_req.output_tokens else "decode"
                )

        if any(s.phase == "done" for s in self.active):
            self.active = [s for s in self.active if s.phase != "done"]
