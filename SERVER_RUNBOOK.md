# Server Runbook

Use this file on the GPU server. The data directory is intentionally not committed.

## 1. Environment

```bash
conda create -n sleep-n1 python=3.11 -y
conda activate sleep-n1
pip install -r requirements.txt
pip install -e .
```

Install the CUDA-matched PyTorch build for your server if the default `pip install -r requirements.txt` chooses a CPU build.

## 2. Data

Place Sleep-EDF Expanded EDF files under:

```text
data/raw/sleep-edf/
```

Convert them:

```bash
python -m sleep_n1.prepare_sleep_edf --raw-dir data/raw/sleep-edf --out-dir data/processed/sleep-edf --channel Fpz-Cz
```

## 3. Sanity Checks

```bash
python - <<'PY'
from sleep_n1.diagnostics import summarize_processed
print(summarize_processed("data/processed/sleep-edf"))
PY
```

Run a tiny fold first:

```bash
python -m sleep_n1.train --config configs/sleep_edf20_full.yaml --max-subjects 4 --epochs 1 --device cuda
```

## 4. Full Runs

Sleep-EDF-20:

```bash
python -m sleep_n1.run_loso --config configs/sleep_edf20_full.yaml --folds all --device cuda
python -m sleep_n1.aggregate_results --result-dir data/results/sleep_edf20_full --out data/results/sleep_edf20_full/summary.json
python -m sleep_n1.analyze_errors --result-dir data/results/sleep_edf20_full --out data/results/sleep_edf20_full/error_report.json
```

Sleep-EDF-78:

```bash
python -m sleep_n1.run_loso --config configs/sleep_edf78_full.yaml --folds all --device cuda
python -m sleep_n1.aggregate_results --result-dir data/results/sleep_edf78_full --out data/results/sleep_edf78_full/summary.json
python -m sleep_n1.analyze_errors --result-dir data/results/sleep_edf78_full --out data/results/sleep_edf78_full/error_report.json
```

## 5. Results to Send Back

Send back these files and logs, not the raw data:

- `data/results/*/fold_*_metrics.json`
- `data/results/*/fold_*_predictions.npz`
- `data/results/*/summary.json`
- `data/results/*/error_report.json`
- terminal logs containing epoch losses, GPU model, CUDA version, and runtime

These are enough to diagnose:

- whether macro-F1 improves,
- whether N1 F1 improves through recall or precision,
- whether gains are concentrated on transition epochs,
- which classes absorb N1 errors,
- whether a failure is due to optimization, data protocol, or model design.
