# Usage

This page expands on the quickstart in `README.md` with explicit examples and common workflows.

## Environment

Use a virtual environment and install dependencies from `requirements.txt`.

## Prepare data

Primary scripts:

- `prepare_data.py` (root) — wrapper for data preparation pipeline used in experiments.
- `src/prepare_data.py`, `src/prepare_data_for_transformers_model.py` — project-specific preparation utilities.

Example (PowerShell):

```powershell
# Activate venv
.\.venv\Scripts\Activate.ps1
# Run top-level prepare
python prepare_data.py --input data/raw --output data/processed
```

Checkpoints and prepared outputs are typically placed in `data/processed/` or `data/cache/`.

## Train models

Top-level training helpers:

- `train_model.py` — convenience entry for training experiments.
- `src/train_model.py`, `src/train_model_M1_M5.py`, `src/transformers_model_training.py` — various training scripts used in experiments.

Example:

```powershell
python train_model.py --config configs/my_experiment.yaml
```

Model checkpoints and final models: see `models/`, `src/models/`, and `BinaryPredictiveAnalyticsModelfor15MinuteCandleForecasting/models/`.

## Backtesting & deployment

- `src/backtest.py`, `src/backtesting.py` — backtesting tools.
- `src/deploy.py` and `src/deploy_example.py` — deployment helpers.

## Inspecting results

Plots and evaluation artifacts live in `plots/`, `results/`, and the `models/` folder (e.g., `training_history.png`, `confusion_matrix.png`).

## Tips

- Many scripts accept CLI arguments; run with `--help` for details.
- Keep large datasets out of git — they're in `.gitignore`.