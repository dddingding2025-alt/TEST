# N1-Aware Sleep-EDF Research Workspace

This workspace implements an autoresearch project for Sleep-EDF sleep staging with a focus on improving N1 and macro-F1 under subject-wise evaluation.

## Quick Start

1. Create an environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Place Sleep-EDF Expanded files under `data/raw/sleep-edf/`.

Expected layout:

```text
data/raw/sleep-edf/
  sleep-cassette/
    SC4001E0-PSG.edf
    SC4001EC-Hypnogram.edf
  sleep-telemetry/
    ST7011J0-PSG.edf
    ST7011JP-Hypnogram.edf
```

3. Convert EDF files into per-subject `.npz` records:

```powershell
python -m sleep_n1.prepare_sleep_edf --raw-dir data/raw/sleep-edf --out-dir data/processed/sleep-edf --channel Fpz-Cz
```

4. Run a smoke test without real EDF data:

```powershell
pytest
```

5. Run a real experiment after preprocessing:

```powershell
python -m sleep_n1.train --config configs/sleep_edf20_full.yaml --max-subjects 4 --epochs 1 --device auto
```

For the GPU server workflow, follow [SERVER_RUNBOOK.md](SERVER_RUNBOOK.md). Send back the generated `summary.json`, `error_report.json`, fold metrics, prediction files, and terminal logs.

## Research Target

Primary metric: macro-F1 on Sleep-EDF-20 and Sleep-EDF-78.  
Secondary metric: N1 F1, N1 recall, and transition error around W/N1/N2/REM boundaries.

The planned method combines:

- raw EEG epoch encoding,
- compact spectral features,
- long context windows,
- N1-aware focal/logit-adjusted loss,
- auxiliary transition prediction,
- validation-only transition smoothing.

## Baselines

The baseline repos are tracked as external dependencies:

- MASS: `https://github.com/AnsonAiTRAY/MASS`
- AttnSleep: `https://github.com/emadeldeen24/AttnSleep`

Use `scripts/fetch_baselines.ps1` after network access is available.
