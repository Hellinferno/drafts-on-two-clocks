# Drafts on Two Clocks — `TwoClocksEngine`

Exact greedy local inference engine for **`Qwen/Qwen2.5-1.5B`** (FP16, revision `8faed761d45a263340a0528343f099c05c9a4323`) on a single Google Colab **NVIDIA Tesla T4** (`max_active=8`), balancing **Burst Time-to-First-Token (TTFT)** and **Streaming Pressure Inter-Token Gap**.

- **Author:** Ravi (`B25BS1273`, Indian Institute of Technology Jodhpur)
- **Technical Report:** [`report.pdf`](report.pdf)
- **Raw Practice Measurements:** [`results/practice.json`](results/practice.json)

---

## Summary of Tesla T4 Results (3-Trial Medians after Warmup)

| Workload | Variant | Exactness | `p95_ttft_ms` | `p95_worst_gap_ms` | `makespan_ms` | `peak_allocated_mib` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Burst** (12 reqs) | `baseline` | `1.00` | `8111.10` | — | `11354.64` | `3071.02` |
| **Burst** (12 reqs) | **`optimized`** | **`1.00`** | **`2417.62`** (`3.35x`) | — | **`3851.26`** (`2.95x`) | `3464.32` |
| **Burst** (12 reqs) | `ablation` | `1.00` | `7873.29` | — | `11462.87` | `3345.33` |
| **Pressure** (12 reqs) | `baseline` | `1.00` | `12158.62` | `445.83` | `13523.40` | `3084.45` |
| **Pressure** (12 reqs) | **`optimized`** | **`1.00`** | **`3861.88`** (`3.15x`) | **`151.04`** (`2.95x`) | **`5027.36`** (`2.69x`) | `3938.46` |
| **Pressure** (12 reqs) | `ablation` | `1.00` | `11939.96` | `380.29` | `13845.99` | `3791.31` |

---

## 1. Install & Prepare on a Hosted Colab NVIDIA T4

Select a **T4 GPU** runtime in Google Colab and install the pinned environment (`torch==2.12.0+cu126`, `torchvision==0.27.0+cu126`, `transformers==5.15.1`):

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
```

*(Note: [`requirements.txt`](requirements.txt) requires no extra third-party packages beyond `benchmark/requirements-t4.txt`.)*

## 2. Reproduce `results/practice.json`

Run the full controlled comparison (`baseline`, `optimized`, and `ablation`, 3 timed trials each after untimed warmup, with independent greedy oracle verification) using one command:

```bash
python scripts/run_practice.py --out results/practice.json
```

*(If `public-inputs.json` does not exist yet, `scripts/run_practice.py` automatically generates it from `public-workloads.json` using the pinned target tokenizer.)*

## 3. Correctness, Canary & Stress Verification

```bash
# Local / CPU unit tests (adapter-canary.json, queueing >8, prefix reuse, Pressure trigger)
python tests/test_baseline.py -v
python tests/test_optimized.py -v

# Official real-model Colab T4 canary check (public-oracle.json -> [16, 13, 220, 16])
python scripts/verify_public_oracle.py

# 24-request official-envelope stress test on T4 (prompts 1-768, outputs 1-64, embedded eos_id)
python scripts/stress_test.py

# 5-minute live technical check mini-trace (4 burst + 4 steady + 2 long prompts)
python scripts/live_check_rehearsal.py
```

---

## 4. Design & Repository Entry Points

- [`submission.py`](submission.py): Judge benchmark adapter exporting `make_engine(context, variant)` for `"optimized"` and `"ablation"`.
- [`engine/optimized.py`](engine/optimized.py): `TwoClocksEngine` implementing:
  1. **Left-padded batched decode** (`_run_decode_batch`, single `Qwen2ForCausalLM` forward per step across all active decoding streams with private unpadded per-request `DynamicCache` slice-back; disabled in `"ablation"`).
  2. **Adaptive two-regime prefill chunking** (`512` tokens when zero streams are decoding; `128` tokens whenever any stream is decoding to bound inter-token stalls and match the 128-token oracle's FP16 attention tiling).
  3. **64-token block-wise prefix KV-cache reuse** (`_apply_prefix_cache` / `_save_prefix_blocks`, replay-scoped immutable `.detach().clone()` blocks).
  4. **Shortest-Job-First (SJF) admission** & **Shortest-Remaining-Prefill** scheduling.
- [`engine/baseline.py`](engine/baseline.py): Reference FIFO target-only baseline (`FifoBaselineEngine`) and independent `run_oracle`.
- [`engine/driver.py`](engine/driver.py): Practice replay driver (`run_warmup`, `run_replay`, `compute_metrics`, `nearest_rank_p95`).
- [`report.pdf`](report.pdf): 4-page technical report covering Hypothesis, Design, Measurements, Analysis, and Contributions.
- [`results/practice.json`](results/practice.json): Raw 3-trial T4 token streams, scheduled arrivals, commit timestamps, and peak GPU memory.
