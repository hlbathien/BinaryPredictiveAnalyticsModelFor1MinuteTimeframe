# Architecture & Data Flow

This document summarizes the high-level architecture of the project, data flow, and key design decisions.

## High-level components

- Data ingestion: `src/acquisition.py`, `src/read_csv.py` — read raw CSVs and normalize timestamp formats.
- Cleaning & aggregation: `src/cleaning.py`, `src/cleaning_and_aggregate.py`, `cleaning_M5.py` — clean missing values, resample, and aggregate bars.
- Feature engineering: `src/features.py`, `src/features_2.py`, `src/features_3.py`, `src/indicators.py` — compute technical indicators and features.
- Preparation for models: `src/prepare_data_for_transformers_model.py` and `src/prepare_data.py` — build train/test splits, scale features, and serialize datasets.
- Modeling: `src/train_model.py`, `src/transformers_model_training.py`, `train_model.py` — training routines for LSTM, transformer, and other models.
- Evaluation & backtesting: `src/backtest.py`, `src/backtesting.py` — strategy evaluation and performance metrics.

## Data flow

1. Raw CSVs in `data/raw/` are ingested and combined.
2. Cleaning removes corrupt rows and aligns timestamps.
3. Feature engineering computes indicators and creates the feature set.
4. Prepared datasets are saved to `data/processed/` or `data/cache/`.
5. Models read prepared datasets, train, and write artifacts to `models/`.

## Data contracts

- Input CSV: timestamp column (`datetime` or `date,time`), numeric OHLCV columns.
- Prepared dataset: numeric numpy arrays or pandas DataFrames serialized as CSV or pickle; scaler objects saved as `*.pkl`.

## Edge cases

- Missing data: dropping vs forward-filling affects model performance; scripts usually log and drop small gaps.
- Timezone/ DST shifts: timestamps are assumed to be consistent UTC-aligned; verify source files.
- Large files: consider streaming or chunk-based processing in `acquisition.py`.

## Tests and quality gates

- Add unit tests for `acquisition`, `cleaning`, and `features` modules to ensure deterministic behavior.
- CI workflow runs basic linting and pytest; expand tests to cover data contracts and model training smoke tests.
