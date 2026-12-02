"""Recursive LightGBM forecasts (Kaggle setup): one-step-ahead model, fed its own forecasts.

Direct vs recursive (both forecast 2016-04-25 .. 2016-05-22 from data up to 2016-04-24):
- Direct (05_lightgbm.py): a model with minimum lag L only uses sales at least
  L days old, so it never needs a forecast as an input. Short horizons cannot
  use the most recent days.
- Recursive (this script): one model per store whose sales features start
  1 day back (lag 1, rolling means ending yesterday). Training uses real sales
  only. Forecasting is a loop over the 28 days:
      day 1: features from real history          -> forecast day 1
      day 2: history + forecast of day 1          -> forecast day 2
      ...
      day 28: history + forecasts of days 1..27    -> forecast day 28
  Each day's forecasts are written into the sales history as if they had
  happened. The model always sees "yesterday", but from day 2 on, part of
  its input is its own guesses, so errors can compound over the horizon.

Things to watch:
- Training/serving mismatch: the model is trained on real (spiky, integer)
  lags but forecasts from smooth forecast-filled lags. This is the main risk
  of recursive forecasting on intermittent data.
- Early stopping uses the last 28 training days with real lags (not
  recursive), so its validation RMSE is optimistic; it only picks the tree count.
- Same features, parameters and training rows as 05_lightgbm.py, so the only
  difference from the direct models is the forecasting strategy. The feature
  SQL is shared (05's build_features); for speed each loop step rebuilds only
  the sales features on the last ~400 days, and a check on day 1 asserts they
  equal the full build.

Input:  data/processed/m5_long/<store>.parquet
Output: data/forecasts/lgbm_recursive_kaggle.parquet  (or _te<YYYYMMDD> with --train-end)
        data/models/lgbm_recursive_<store>.txt

Run from the project root:
    uv run python pipeline/08_lightgbm_recursive.py
    uv run python pipeline/08_lightgbm_recursive.py --stores CA_1 --max-rounds 50   # quick test
    uv run python pipeline/08_lightgbm_recursive.py --events      # event-window features
"""

import argparse
from datetime import date, timedelta
import importlib.util
from pathlib import Path
import time

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

# Reuse 05's features, parameters and constants (file names start with a digit,
# so it is loaded by path rather than imported by name).
_spec = importlib.util.spec_from_file_location("lgbm05", Path(__file__).parent / "05_lightgbm.py")
lgbm05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lgbm05)

HORIZON = lgbm05.HORIZON
PARAMS = lgbm05.PARAMS
LONG_DIR, OUT_DIR, MODEL_DIR = lgbm05.LONG_DIR, lgbm05.OUT_DIR, lgbm05.MODEL_DIR

# Features that depend on past sales: recomputed at every step of the loop.
SALES_FEATURES = ["lag_0w", "lag_1w", "lag_2w", "lag_3w", "lag_4w",
                  "rmean_7", "rmean_28", "rmean_56", "rmean_180", "rstd_28", "rmean_7_ly"]
HISTORY_DAYS = 400   # enough for the longest look-back (same week last year: 367 days)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stores", nargs="+", default=None,
                        help="only these stores, e.g. CA_1 (for testing; writes a *_test file)")
    parser.add_argument("--max-rounds", type=int, default=3000)
    parser.add_argument("--train-end", type=date.fromisoformat, default=lgbm05.DEFAULT_TRAIN_END)
    parser.add_argument("--events", action="store_true",
                        help="event-window features (event x day offset), see events.py")
    args = parser.parse_args()
    lgbm05.set_train_end(args.train_end)
    features, categorical = lgbm05.feature_sets(args.events)
    train_end, valid_start = lgbm05.TRAIN_END, lgbm05.VALID_START
    setup = "kaggle" if train_end == lgbm05.DEFAULT_TRAIN_END else f"te{train_end:%Y%m%d}"
    name = "lgbm_recursive" + ("_ev" if args.events else "") + ("_test" if args.stores else "")
    out_file = OUT_DIR / f"{name}_{setup}.parquet"
    model_tag = name if setup == "kaggle" else f"{name}_{setup}"

    for d in (OUT_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    con.execute("SET temp_directory = 'data/tmp'")

    store_files = sorted(LONG_DIR.glob("*.parquet"))
    if args.stores:
        store_files = [f for f in store_files if f.stem in args.stores]

    t0 = time.time()
    preds = []
    print(f"Recursive LightGBM (tweedie, min lag 1), train rows {lgbm05.TRAIN_START} .. {train_end}, "
          f"early-stopping window {valid_start} .. {train_end}, {len(store_files)} stores", flush=True)
    for f in store_files:
        store, t = f.stem, time.time()

        # 1. Train a one-step-ahead model on real sales (same as 05 with min lag 1).
        df = lgbm05.build_features(con, f, min_lag=1)
        lead = (df.date - pd.Timestamp(train_end)).dt.days
        train, static = df[lead <= 0], df[lead >= 1].set_index(["id", "date"])
        fit, valid = train[train.date < pd.Timestamp(valid_start)], train[train.date >= pd.Timestamp(valid_start)]
        dfit = lgb.Dataset(fit[features], fit.y, categorical_feature=categorical)
        dvalid = lgb.Dataset(valid[features], valid.y, reference=dfit)
        m = lgb.train(PARAMS, dfit, num_boost_round=args.max_rounds, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best_iter, valid_rmse = m.best_iteration, m.best_score["valid_0"]["rmse"]
        model = lgb.train(PARAMS, lgb.Dataset(train[features], train.y, categorical_feature=categorical),
                          num_boost_round=best_iter)
        model.save_model(str(MODEL_DIR / f"{model_tag}_{store}.txt"))
        t_train = time.time() - t

        # 2. Forecast day by day, feeding the forecasts back into the history.
        future = pd.DataFrame({"id": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[us]"),
                               "forecast": pd.Series(dtype=float)})
        for h in range(1, HORIZON + 1):
            day = train_end + timedelta(days=h)
            con.register("future", future)
            step = lgbm05.build_features(con, f, min_lag=1, future="future",
                                         history_from=train_end - timedelta(days=HISTORY_DAYS),
                                         rows_from=day, rows_to=day)
            step = step.set_index(["id", "date"])[SALES_FEATURES]
            x = static.loc[step.index].copy()     # calendar, price, item features (full build)
            x[SALES_FEATURES] = step
            if h == 1:
                # Day 1 uses only real history, so the fast build must equal the full build.
                ref = static.loc[step.index, SALES_FEATURES]
                assert np.allclose(ref.to_numpy(float), step.to_numpy(float), equal_nan=True), \
                    f"{store}: fast feature build differs from the full build"
            assert x[x.days_since_launch >= 1].lag_0w.notna().mean() > 0.99, \
                f"{store} day {h}: lag 1 missing"
            p = pd.DataFrame({"id": step.index.get_level_values("id"),
                              "date": step.index.get_level_values("date"),
                              "forecast": model.predict(x[features])})
            future = pd.concat([future, p], ignore_index=True)

        future["store_id"] = store
        preds.append(future)
        print(f"  {store}: {best_iter:>4} trees, valid RMSE (real lags) {valid_rmse:.3f}, "
              f"train {t_train:,.0f}s, 28-step loop {time.time() - t - t_train:,.0f}s", flush=True)
        del df, train, static, fit, valid, dfit, dvalid

    fc = pd.concat(preds, ignore_index=True)
    con.register("fc", fc)
    con.execute(f"""
        COPY (
            SELECT DATE '{train_end}'                                     AS train_end,
                   CAST(date AS DATE)                                     AS target_date,
                   CAST(CAST(date AS DATE) - DATE '{train_end}' AS TINYINT) AS lead_days,
                   id, store_id, forecast
            FROM fc ORDER BY target_date, id
        ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)
    rows, series, first_t, last_t, nulls, dupes = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT id), MIN(target_date), MAX(target_date),
               COUNT(*) FILTER (WHERE forecast IS NULL OR isnan(forecast)),
               COUNT(*) - COUNT(DISTINCT (id, target_date))
        FROM '{out_file}'
    """).fetchone()
    n = 3_049 * len(store_files)
    print(f"\nWrote {out_file} in {(time.time() - t0) / 60:,.1f} min")
    print(f"  rows:          {rows:,}   (expect {n * HORIZON:,})")
    print(f"  series:        {series:,}   (expect {n:,})")
    print(f"  targets:       {first_t} -> {last_t}   "
          f"(expect {train_end + timedelta(days=1)} -> {train_end + timedelta(days=HORIZON)})")
    print(f"  missing/NaN:   {nulls:,}")
    print(f"  duplicates:    {dupes:,}")


if __name__ == "__main__":
    main()
