# Project context for Claude

## Goal
Portfolio project to qualify for senior/staff forecasting roles: retail demand forecasting on the Walmart M5 dataset (Kaggle, "M5 Forecasting – Accuracy").

The owner is an experienced data scientist (12+ years in e-commerce forecasting, pricing and experimentation) who is relearning the current Python tooling. **Explain each step and design choice so it can be discussed in interviews.**

## Scope
- **Core:** data prep, seasonal-naive/ETS baselines, a global gradient-boosting model (LightGBM), rolling-origin backtests, a clear README.
- **Strong (later):** calibrated prediction intervals, explainability, price/promotion what-if scenarios, anomaly detection, a scheduled Spark/DuckDB + Airflow pipeline, an AI-written weekly summary with automated number checks.

## Environment
- Windows 11 + WSL2 Ubuntu; VS Code connected via the WSL extension. 23 GB RAM available to WSL.
- Python 3.12 managed by **uv**: use `uv add` to install packages and `uv run` to run code. Never use bare pip.
- Run commands from the project root: `~/projects/m5-forecasting`.

## Layout
- `data/raw/`: Kaggle CSVs (gitignored, never commit data)
- `data/processed/m5_long/<store_id>.parquet`: long table, one file per store
- `data/tmp/`: DuckDB spill directory (gitignored)
- `pipeline/`: numbered pipeline scripts (`01_build_long_table.py`, ...)
- `notebooks/`: exploration only (`00_explore_raw.ipynb`)
- `docs/data_dictionary.md`: files, joins, design decisions

## Decisions so far
- Use `sales_train_evaluation.csv` (days 1–1941); ignore the validation file and sample_submission.
- Days with no price that week are dropped (treated as not on the shelf yet). Zero-sales days that have a price are kept (real zero demand).
- One `snap` column for the row's own state instead of three state columns.
- Compact dtypes (SMALLINT sales, TINYINT flags) + zstd Parquet.
- DuckDB processes one store at a time; a single-pass sort of ~59M rows ran out of memory at 12 GB.
- Evaluation is kept consistent with Kaggle M5: headline metric is the 12-level WRMSSE (validation phase: train through 2016-04-24, score 2016-04-25 → 2016-05-22). Forecasts come in two setups: `kaggle` (one origin, horizons 1–28, leaderboard-comparable) and `rolling` (28 origins, fixed 28-day lead).

## Working style
- One command at a time when giving terminal instructions.
- Check outputs against expected numbers (30,490 series; 2011-01-29 → 2016-05-22).
- Keep `docs/data_dictionary.md` up to date when a data decision changes.
