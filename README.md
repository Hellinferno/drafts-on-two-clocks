# Drafts on Two Clocks · Participant kit

Start with the [participant problem statement](problem-statement.pdf) and the [scoring rules](evaluation.pdf). The [public workload](public-workloads.json) defines the prompts and arrivals. The [Colab notebook](colab.ipynb) prepares tokenized inputs and checks the T4 setup. Start your adapter from [submission.py](submission.py) and check the worked [synthetic token example](adapter-canary.json).

## Prepare the public inputs

Tokenization needs only a CPU. Run these commands from the extracted kit, or use the notebook.

```bash
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json
```

For GPU experiments, select one hosted Colab NVIDIA T4 and run:

```bash
python benchmark/setup_t4.py
```

This script removes Colab’s potentially incompatible TorchAudio package (not required for text inference), installs the pinned requirements including TorchVision, and verifies the Qwen2 import and a CUDA tensor operation. The Colab notebook runs the same setup script. If the check fails, stop before collecting GPU timings. Implement your own target-only baseline and practice replay around the published driver contract. Choose the internal layout and tools for your engine.

## Evaluation scope

The supplied pair is for practice. Official judging uses four private traces per benchmark family, with varied valid inputs and arrivals, with a scoring split of 70 numerical / 20 report / 10 live points. Read the evaluation envelope in the problem statement and aggregation rules in the scoring document. You do not need private fixtures to prepare a valid submission.

## Practice Experiment & Design

Run the full controlled comparison (`baseline`, `optimized`, `ablation`, 3 trials each after warmup) on a Colab T4 and write `results/practice.json`:

```bash
python scripts/run_practice.py --out results/practice.json
```

### Design entry points
- `submission.py`: Judge adapter exporting `make_engine(context, variant)` for `"optimized"` and `"ablation"`.
- `engine/optimized.py`: `TwoClocksEngine` implementing batched decode (disabled in `"ablation"`), block-wise prefix KV reuse, SJF admission, and adaptive prefill chunking (`128` tokens when decoding streams are active vs. `512` when idle).
- `engine/baseline.py`: Reference FIFO target-only baseline (`FifoBaselineEngine`) and independent `run_oracle`.
- `engine/driver.py`: Practice replay harness (`run_replay`, `compute_metrics`, `run_warmup`).

## Submit

Make your repository public before the submission deadline. Provide the GitHub URL and commit SHA as described in the event announcement. Include the hand-typed `report.pdf`, your raw `results/practice.json` measured on a Colab T4, and a documented command to rerun the experiment.

## References

- [Google Colab availability and usage limits](https://research.google.com/colaboratory/faq.html)
- [Pinned Qwen2.5-1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)
- [Pinned Qwen2.5-0.5B optional draft](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
