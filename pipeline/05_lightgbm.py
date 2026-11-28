"""LightGBM forecasts for all 30,490 item-store series (Kaggle setup).

Setup: one origin, the M5 validation phase.
    train on history up to 2016-04-24, forecast 2016-04-25 .. 2016-05-22
    (horizons 1-28); scored by 03_evaluate.py (12-level WRMSSE), comparable to
    sNaive (0.870) and ETS (0.757).

Two modes:
- single (default): one model per store; every sales feature is at least
  28 days old, so the one model serves all 28 horizons. WRMSSE 0.675.
- --weekly: four models per store, one per forecast week. The week-k model
  (k = 1..4) uses sales features at least 7k days old and forecasts horizons
  7k-6 .. 7k, so short horizons can use the most recent sales. The week-4
  model is the single-mode model. WRMSSE 0.665 (gain mostly at levels 1-4, 8, 10-12).

Model design:
- One model per store, trained on all ~3,049 items of that store ("global"
  across items: sparse items borrow strength from similar ones). Per-store
  models also keep memory small.
- Tweedie objective: suits zero-inflated, right-skewed count data (a point
  mass at zero plus a long tail); predictions are always positive.
- Direct, non-recursive: a model with minimum lag L only forecasts horizons
  <= L, so it never needs its own predictions as inputs.
- Leakage guard: sales after the training end are set to NULL before any
  feature is built, so no feature can see the target period.
- Number of trees: early stopping on the last 28 training days (2016-03-28 ..
  2016-04-24), then a refit on all training data with that number of trees.

Features (per item-store series, ordered by date; the long table has no date
gaps, so ROWS windows are day windows). L = the model's minimum lag (28 in
single mode):
    sales history   lag_0w .. lag_4w = sales L, L+7, ..., L+28 days back;
                    rolling mean of the 7 / 28 / 56 / 180 days ending L days
                    back, rolling std (28 days); mean of the same week last
                    year (days t-367 .. t-361; yearly signal, ETS has none)
    price           sell_price, discount vs the item's highest price so far,
                    change vs one week earlier
    calendar        weekday, day of month (tracks SNAP timing), month,
                    week of year, event name/type, snap
    item            item_id, dept_id, cat_id (categorical), days since launch

Input:  data/processed/m5_long/<store>.parquet
Output: data/forecasts/lgbm_kaggle.parquet         (single)
        data/forecasts/lgbm_weekly_kaggle.parquet  (--weekly)
        data/forecasts/lgbm[_weekly]_te<YYYYMMDD>.parquet  (--train-end other than 2016-04-24)
        data/models/<name>_<store>[_w<k>].txt      (trained models)
        data/metrics/<name>_feature_importance.parquet (gain per feature, store, model)

Run from the project root:
    uv run python pipeline/05_lightgbm.py
    uv run python pipeline/05_lightgbm.py --weekly
    uv run python pipeline/05_lightgbm.py --stores CA_1 --max-rounds 200   # quick test
    uv run python pipeline/05_lightgbm.py --weekly --events        # event-window features
    uv run python pipeline/05_lightgbm.py --train-end 2016-03-27   # earlier window ->
                                                                   # lgbm_te20160327.parquet
"""

import argparse
from datetime import date, timedelta
from pathlib import Path
import time

import duckdb

import events
import lightgbm as lgb
import pandas as pd

LONG_DIR = Path("data/processed/m5_long")
OUT_DIR = Path("data/forecasts")
MODEL_DIR = Path("data/models")
METRICS_DIR = Path("data/metrics")

DEFAULT_TRAIN_END = date(2016, 4, 24)                   # M5 validation phase
HORIZON = 28
# Set by set_train_end() (from --train-end); defaults reproduce the Kaggle setup.
TRAIN_END = VALID_START = TRAIN_START = None


def set_train_end(train_end: date) -> None:
    """Training end, early-stopping window (last 28 training days) and the
    first training row (3 years back) all move together with the origin."""
    global TRAIN_END, VALID_START, TRAIN_START
    TRAIN_END = train_end
    VALID_START = TRAIN_END - timedelta(days=HORIZON - 1)   # 2016-03-28 by default
    TRAIN_START = TRAIN_END - timedelta(days=1095)          # 2013-04-25 by default

CATEGORICAL = ["item_id", "dept_id", "cat_id", "event_name_1", "event_type_1"]
FEATURES = [
    "item_id", "dept_id", "cat_id",
    "sell_price", "price_discount", "price_change_7",
    "wday", "dom", "month", "week", "event_name_1", "event_type_1", "snap",
    "days_since_launch",
    "lag_0w", "lag_1w", "lag_2w", "lag_3w", "lag_4w",
    "rmean_7", "rmean_28", "rmean_56", "rmean_180", "rstd_28",
    "rmean_7_ly",
]

# --events: replace the event-day features (event_name_1/event_type_1, set only
# on the event day itself) with two labels per day that carry the event and the
# day offset, e.g. event_ahead "Thanksgiving-1", event_behind "Easter+1"
# (see events.py). Each event keeps its own identity, so the model learns each
# holiday's pre/post pattern from past occurrences of that same holiday.
OLD_EVENT_FEATURES = ["event_name_1", "event_type_1"]
EVENT_WINDOW_FEATURES = ["event_ahead", "event_behind"]


def feature_sets(use_events: bool) -> tuple[list[str], list[str]]:
    """(features, categorical features) for the default or the --events model."""
    if not use_events:
        return FEATURES, CATEGORICAL
    drop = set(OLD_EVENT_FEATURES)
    return ([c for c in FEATURES if c not in drop] + EVENT_WINDOW_FEATURES,
            [c for c in CATEGORICAL if c not in drop] + EVENT_WINDOW_FEATURES)


PARAMS = dict(
    objective="tweedie",
    tweedie_variance_power=1.1,
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=0.1,
    metric="rmse",
    seed=42,
    verbose=-1,
)


def build_features(con: duckdb.DuckDBPyConnection, store_file: Path, min_lag: int,
                   future: str | None = None, history_from: date | None = None,
                   rows_from: date | None = None, rows_to: date | None = None) -> pd.DataFrame:
    """One row per item-day from TRAIN_START to the last target day, with features.

    All sales-based features are at least `min_lag` days old.

    Optional arguments, used by the recursive model (08_lightgbm_recursive.py):
      future        name of a registered table (id, date, forecast); its forecasts
                    fill the sales history after the train end, as if they were
                    real sales (this is what makes forecasting recursive)
      history_from  read only history from this date (faster; the sales features
                    need at most ~400 days, but price_discount, price_change_7 and
                    days_since_launch are then wrong and must come from a full build)
      rows_from/to  return only rows in this date range (default TRAIN_START ..)
    """
    last_target = TRAIN_END + timedelta(days=HORIZON)
    L = min_lag
    events.ensure_event_window(con)
    future_sales = "f.forecast" if future else "NULL"
    future_join = f"LEFT JOIN {future} f USING (id, date)" if future else ""
    history_filter = f"AND date >= DATE '{history_from}'" if history_from else ""
    rows_filter = f"date >= DATE '{rows_from or TRAIN_START}'"
    if rows_to:
        rows_filter += f" AND date <= DATE '{rows_to}'"

    def window(days: int) -> str:
        # the `days` days ending L days back: rows t-(L+days-1) .. t-L
        return f"w ROWS BETWEEN {L + days - 1} PRECEDING AND {L} PRECEDING"

    df = con.execute(f"""
        WITH base AS (
            SELECT id, item_id, dept_id, cat_id, date,
                   CAST(sales AS DOUBLE) AS y,
                   -- Leakage guard: history visible to features stops at the train end.
                   CASE WHEN date <= DATE '{TRAIN_END}' THEN CAST(sales AS DOUBLE)
                        ELSE {future_sales} END AS s,
                   sell_price, wday, month, event_name_1, event_type_1, snap,
                   ew.event_ahead, ew.event_behind
            FROM '{store_file}' {future_join}
            LEFT JOIN event_window_cal ew USING (date)
            WHERE date <= DATE '{last_target}' {history_filter}
        ),
        feat AS (
            SELECT *,
                   LAG(s, {L})      OVER w AS lag_0w,
                   LAG(s, {L + 7})  OVER w AS lag_1w,
                   LAG(s, {L + 14}) OVER w AS lag_2w,
                   LAG(s, {L + 21}) OVER w AS lag_3w,
                   LAG(s, {L + 28}) OVER w AS lag_4w,
                   AVG(s)         OVER ({window(7)})   AS rmean_7,
                   AVG(s)         OVER ({window(28)})  AS rmean_28,
                   AVG(s)         OVER ({window(56)})  AS rmean_56,
                   AVG(s)         OVER ({window(180)}) AS rmean_180,
                   STDDEV_SAMP(s) OVER ({window(28)})  AS rstd_28,
                   -- same week last year: the 7 days centred on t - 364
                   AVG(s)         OVER (w ROWS BETWEEN 367 PRECEDING AND 361 PRECEDING) AS rmean_7_ly,
                   -- prices are known in advance (M5 provides them for the forecast period)
                   sell_price / MAX(sell_price) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING
                                                       AND CURRENT ROW) - 1  AS price_discount,
                   sell_price / LAG(sell_price, 7) OVER w - 1                AS price_change_7,
                   date - MIN(date) OVER (PARTITION BY id)                   AS days_since_launch,
                   dayofmonth(date)                                          AS dom,
                   weekofyear(date)                                          AS week
            FROM base
            WINDOW w AS (PARTITION BY id ORDER BY date)
        )
        SELECT * EXCLUDE (s) FROM feat
        WHERE {rows_filter}
        ORDER BY id, date
    """).df()
    for c in CATEGORICAL + EVENT_WINDOW_FEATURES:
        df[c] = df[c].astype("category")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weekly", action="store_true",
                        help="one model per forecast week (minimum lags 7, 14, 21, 28)")
    parser.add_argument("--stores", nargs="+", default=None,
                        help="only these stores, e.g. CA_1 (for testing; writes a *_test file)")
    parser.add_argument("--max-rounds", type=int, default=3000)
    parser.add_argument("--train-end", type=date.fromisoformat, default=DEFAULT_TRAIN_END,
                        help="last training day (default 2016-04-24, the Kaggle setup); "
                             "e.g. 2016-03-27 for the window before it")
    parser.add_argument("--events", action="store_true",
                        help="event-window features (event x day offset), see events.py")
    args = parser.parse_args()
    set_train_end(args.train_end)
    features, categorical = feature_sets(args.events)
    # Kaggle origin -> *_kaggle; any other origin -> *_te<YYYYMMDD> (nothing is overwritten)
    setup = "kaggle" if TRAIN_END == DEFAULT_TRAIN_END else f"te{TRAIN_END:%Y%m%d}"
    name = ("lgbm_weekly" if args.weekly else "lgbm") + ("_ev" if args.events else "") \
        + ("_test" if args.stores else "")
    if setup != "kaggle":
        name += f"_{setup}"
    out_file = OUT_DIR / (f"{name}_kaggle.parquet" if setup == "kaggle" else f"{name}.parquet")

    # (tag, minimum lag, first horizon, last horizon) for each model per store
    if args.weekly:
        models = [(f"w{k}", 7 * k, 7 * k - 6, 7 * k) for k in range(1, 5)]
    else:
        models = [("all", 28, 1, HORIZON)]

    for d in (OUT_DIR, MODEL_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    con.execute("SET temp_directory = 'data/tmp'")

    store_files = sorted(LONG_DIR.glob("*.parquet"))
    if args.stores:
        store_files = [f for f in store_files if f.stem in args.stores]

    t0 = time.time()
    preds, importance = [], []
    print(f"LightGBM (tweedie), {'weekly' if args.weekly else 'single'} mode, "
          f"train rows {TRAIN_START} .. {TRAIN_END}, "
          f"early-stopping window {VALID_START} .. {TRAIN_END}, {len(store_files)} stores", flush=True)
    for f in store_files:
        store = f.stem
        for tag, min_lag, h_first, h_last in models:
            t = time.time()
            df = build_features(con, f, min_lag)
            lead = (df.date - pd.Timestamp(TRAIN_END)).dt.days
            train = df[lead <= 0]
            test = df[(lead >= h_first) & (lead <= h_last)]
            fit = train[train.date < pd.Timestamp(VALID_START)]
            valid = train[train.date >= pd.Timestamp(VALID_START)]
            # Every forecast row must have its most recent lag available
            # (only new items without history may have NULLs).
            assert test.lag_0w.notna().mean() > 0.99, f"{store} {tag}: lags missing in test rows"

            # 1. Early stopping on the last 28 training days -> number of trees.
            dfit = lgb.Dataset(fit[features], fit.y, categorical_feature=categorical)
            dvalid = lgb.Dataset(valid[features], valid.y, reference=dfit)
            m = lgb.train(PARAMS, dfit, num_boost_round=args.max_rounds, valid_sets=[dvalid],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            best_iter, valid_rmse = m.best_iteration, m.best_score["valid_0"]["rmse"]

            # 2. Refit on all training rows with that number of trees.
            dall = lgb.Dataset(train[features], train.y, categorical_feature=categorical)
            model = lgb.train(PARAMS, dall, num_boost_round=best_iter)
            suffix = "" if tag == "all" else f"_{tag}"
            model.save_model(str(MODEL_DIR / f"{name}_{store}{suffix}.txt"))

            p = test[["id", "date"]].copy()
            p["forecast"] = model.predict(test[features])
            p["store_id"] = store
            preds.append(p)
            importance.append(pd.DataFrame({
                "store_id": store, "model": tag, "feature": features,
                "gain": model.feature_importance(importance_type="gain"),
            }))
            print(f"  {store} {tag:>3} (min lag {min_lag:>2}, h {h_first:>2}-{h_last:>2}): "
                  f"{best_iter:>4} trees, valid RMSE {valid_rmse:.3f}, {time.time() - t:,.0f}s",
                  flush=True)
            del df, train, test, fit, valid, dfit, dvalid, dall

    fc = pd.concat(preds, ignore_index=True)
    con.register("fc", fc)
    con.execute(f"""
        COPY (
            SELECT DATE '{TRAIN_END}'                                     AS train_end,
                   CAST(date AS DATE)                                     AS target_date,
                   CAST(CAST(date AS DATE) - DATE '{TRAIN_END}' AS TINYINT) AS lead_days,
                   id, store_id, forecast
            FROM fc ORDER BY target_date, id
        ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)
    imp = pd.concat(importance, ignore_index=True)
    imp.to_parquet(METRICS_DIR / f"{name}_feature_importance.parquet")

    rows, series, first_t, last_t, nulls, dupes = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT id), MIN(target_date), MAX(target_date),
               COUNT(*) FILTER (WHERE forecast IS NULL OR isnan(forecast)),
               COUNT(*) - COUNT(DISTINCT (id, target_date))
        FROM '{out_file}'
    """).fetchone()
    n_stores = len(store_files)
    print(f"\nWrote {out_file} in {(time.time() - t0) / 60:,.1f} min")
    print(f"  rows:          {rows:,}   (expect {3_049 * n_stores * HORIZON:,})")
    print(f"  series:        {series:,}   (expect {3_049 * n_stores:,})")
    print(f"  targets:       {first_t} -> {last_t}   "
          f"(expect {TRAIN_END + timedelta(days=1)} -> {TRAIN_END + timedelta(days=HORIZON)})")
    print(f"  missing/NaN:   {nulls:,}")
    print(f"  duplicates:    {dupes:,}")

    for tag in imp.model.unique():
        sub = imp[imp.model == tag]
        share = (sub.groupby("feature").gain.sum() / sub.gain.sum()).sort_values(ascending=False)
        print(f"  feature importance, model {tag} (share of total gain, top 8):")
        for feat, s in share.head(8).items():
            print(f"    {feat:<18} {100 * s:5.1f}%")


if __name__ == "__main__":
    main()
