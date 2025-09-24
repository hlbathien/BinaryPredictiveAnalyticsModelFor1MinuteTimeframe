# Predictive Analytics Model for 1-Minute Timeframe

Short description

This repository contains data preparation, feature engineering, training, and utilities for building predictive models on 1-minute (M1) timeframe forex data. It also includes a 15-minute model subproject and various scripts for experimentation, backtesting, and deployment.

This document gives a quick orientation and commands to get started locally (Windows PowerShell).

## Quickstart (PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Prepare data (example):

```powershell
# This script lives at repo root
python prepare_data.py
# or use the src helper (more project-oriented)
python src/prepare_data.py
```

4. Train a model (example):

```powershell
python train_model.py
# or for transformer/LSTM experiments in src
python src/train_model.py
```

5. Models, checkpoints, and artifacts are stored in `models/`, `BinaryPredictiveAnalyticsModelfor15MinuteCandleForecasting/models/`, and `src/models/`.

## Repository layout (important files)

- `prepare_data.py` - top-level helper for preparing datasets
- `train_model.py` - top-level training launcher
- `src/` - main experimental code, data pipelines, and model training scripts (many helpers and alternate notebooks)
- `data/` - raw and processed datasets (`data/raw/`, `data/processed/`)
- `models/` - trained model artifacts
- `.github/` - CI and issue/PR templates
- `requirements.txt` - Python dependencies

## Contract (short)

- Inputs: CSV time-series data in `data/raw/` (EURUSD M1 raw source files are provided). Typical header columns: `date,time,open,high,low,close,volume` or a combined timestamp column.
- Outputs: trained model files (e.g., `*.keras`, `*.h5`, `*.pth`) in `models/`; evaluation artifacts in `results/` or `plots/`.
- Errors: the scripts will raise exceptions if required data or dependencies are missing. Check logs and `*.log` files for details.

## How to run CI locally (optional)

The repository includes a GitHub Actions workflow at `.github/workflows/python-ci.yml`. To run checks locally, run `black`, `flake8`, and `pytest`:

```powershell
python -m pip install black flake8 pytest
black --check .
flake8 .
pytest -q
```

## Notes and tips

- Large raw data files in `data/raw/` may be large; ensure enough disk space.
- If you use different Python versions, the CI matrix runs 3.10-3.12.
- The repository contains a 15-minute model subproject in `BinaryPredictiveAnalyticsModelfor15MinuteCandleForecasting/`.

## Contributing & governance

See `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and `SECURITY.md` for contribution guidelines, conduct, and security reporting.

## License

This project is available under the MIT License — see `LICENSE`.