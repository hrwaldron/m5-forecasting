"""ETS forecasts for all 30,490 item-store series (Kaggle setup).

Setup: one origin, the M5 validation phase.
    train on history up to 2016-04-24, forecast 2016-04-25 .. 2016-05-22
    (horizons 1-28), so the 12-level WRMSSE from 03_evaluate.py is directly
    comparable to the seasonal-naive benchmark (0.870) and the leaderboard.

Model: statsforecast's AutoETS with weekly seasonality (season_length = 7),
fitted separately to each item-store series. For each series it fits the
candidate exponential-smoothing models (error / trend / season each none,
additive or multiplicative, trend optionally damped) and keeps the one with
the lowest AICc, as R's forecast::ets does. Multiplicative components need
strictly positive data, so on these zero-heavy series it nearly always picks
additive models, most often ETS(A,N,A) (level + weekly pattern, no trend) or
ETS(A,N,N) (level only, i.e. simple exponential smoothing).

Design choices:
- Training window: by default the full history of each series from its first
  priced day (as in the M5 ETS benchmarks). --train-days N keeps only the
  last N days. On a 500-series sample, full / 2-year / 1-year windows gave
  the same accuracy within noise; the shorter windows are 1.5-2x faster.
- Negative forecasts are clipped to 0 (additive ETS can go below zero on
  low-volume series; sales cannot). The number clipped is reported.
- Aggregate levels are scored bottom-up: 03_evaluate.py sums these
  item-store forecasts to each level.
- Processed one store at a time (~3,000 series), all CPU cores per store.

Holidays (--events): ETS cannot take holiday inputs, so holidays are handled
around it ("clean, forecast, adjust", as in classic retail planning):
  1. Lifts: for each event x day offset (-3..+3) x store x department, how
     much sales differ from a normal day, from past occurrences of the same
     event (events.py). Mother's Day 2016 gets the Mother's Day lift of
     2011-2015; a big holiday never affects a small one.
  2. Clean: history sales on event days are divided by their lift (store
     closures, lift < 0.3 i.e. Christmas, are replaced by the item's average of
     the same weekday 1-2 weeks around), so ETS learns the normal pattern.
  3. Adjust: the ETS forecast for a future event day is multiplied by its lift.

Input:  data/processed/m5_long/<store>.parquet
Output: data/forecasts/ets_kaggle.parquet            (full history)
        data/forecasts/ets_te<YYYYMMDD>.parquet      (with --train-end other than 2016-04-24)
        data/forecasts/ets_ev_<setup>.parquet        (with --events)
        data/forecasts/ets_<N>d_kaggle.parquet       (with --train-days N)

Run from the project root (about 1-1.5 hours with full history on 8 cores):
    uv run python pipeline/04_ets.py
    uv run python pipeline/04_ets.py --train-days 365
    uv run python pipeline/04_ets.py --train-end 2016-03-27   # earlier window -> ets_te20160327.parquet
    uv run python pipeline/04_ets.py --events                 # clean, forecast, adjust for holidays
"""

import argparse
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import time

import duckdb
import pandas as pd

import events
from statsforecast import StatsForecast
from statsforecast.models import AutoETS

LONG_DIR = Path("data/processed/m5_long")
OUT_DIR = Path("data/forecasts")

DEFAULT_TRAIN_END = date(2016, 4, 24)   # M5 validation phase; --train-end overrides
HORIZON = 28
SEASON = 7
MIN_OBS = 14   # AutoETS fails below 8 points; shorter series (items launched days before the
               # origin, common at 2015 origins) get the mean of their history instead


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-days", type=int, default=None,
                        help="use only the last N days of history (default: all)")
    parser.add_argument("--stores", nargs="+", default=None,
                        help="only these stores, e.g. CA_1 (for testing; writes a *_test file)")
    parser.add_argument("--train-end", type=date.fromisoformat, default=DEFAULT_TRAIN_END,
                        help="last training day (default 2016-04-24, the Kaggle setup); "
                             "e.g. 2016-03-27 for the window before it")
    parser.add_argument("--events", action="store_true",
                        help="clean holiday effects from history, re-apply them to the forecast")
    args = parser.parse_args()
    train_days = args.train_days
    TRAIN_END = args.train_end
    # Kaggle origin -> *_kaggle; any other origin -> *_te<YYYYMMDD> (nothing is overwritten)
    setup = "kaggle" if TRAIN_END == DEFAULT_TRAIN_END else f"te{TRAIN_END:%Y%m%d}"
    base = "ets_ev" if args.events else "ets"
    name = f"{base}_{train_days}d_{setup}" if train_days else f"{base}_{setup}"
    if args.stores:
        name += "_test"
    out_file = OUT_DIR / f"{name}.parquet"
    train_start = TRAIN_END - timedelta(days=train_days - 1) if train_days else date(2011, 1, 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    parts, lift_parts, model_counts = [], [], Counter()
    last_target = TRAIN_END + timedelta(days=HORIZON)

    store_files = sorted(LONG_DIR.glob("*.parquet"))
    if args.stores:
        store_files = [f for f in store_files if f.stem in args.stores]
    print(f"AutoETS(season_length={SEASON}), train {train_start} .. {TRAIN_END}, "
          f"horizon {HORIZON}, {len(store_files)} stores")
    for f in store_files:
        t = time.time()
        # statsforecast's input format: unique_id, ds (date), y (target).
        if not args.events:
            df = con.execute(f"""
                SELECT id AS unique_id, CAST(date AS TIMESTAMP) AS ds, CAST(sales AS DOUBLE) AS y
                FROM '{f}'
                WHERE date BETWEEN DATE '{train_start}' AND DATE '{TRAIN_END}'
                ORDER BY id, date
            """).df()
        else:
            # Lifts from this store's history up to the train end; the day's lift is
            # the product over its labels (a day can be e.g. Easter-2 and Purim End+1).
            events.create_event_lifts(con, str(f), TRAIN_END)
            con.execute("""
                CREATE OR REPLACE TEMP TABLE lift_day AS
                SELECT d.date, l.store_id, l.dept_id, EXP(SUM(LN(l.lift))) AS lift
                FROM event_day d JOIN event_lift l USING (event, event_offset)
                GROUP BY ALL
            """)
            lift_parts.append(con.execute(f"""
                SELECT * FROM lift_day
                WHERE date > DATE '{TRAIN_END}' AND date <= DATE '{last_target}'
            """).df())
            df = con.execute(f"""
                WITH h AS (
                    SELECT id, store_id, dept_id, date, CAST(sales AS DOUBLE) AS y
                    FROM '{f}'
                    WHERE date BETWEEN DATE '{train_start}' AND DATE '{TRAIN_END}'
                ),
                hl AS (
                    SELECT h.*, COALESCE(ld.lift, 1) AS lift
                    FROM h LEFT JOIN lift_day ld USING (date, store_id, dept_id)
                ),
                closed AS (   -- store closed (Christmas): item's same weekday 1-2 weeks around
                    SELECT a.id, a.date, AVG(b.y) AS normal
                    FROM hl a JOIN h b ON b.id = a.id AND b.date - a.date IN (-14, -7, 7, 14)
                    WHERE a.lift < {events.CLOSED_LIFT}
                    GROUP BY ALL
                )
                SELECT a.id AS unique_id, CAST(a.date AS TIMESTAMP) AS ds,
                       CASE WHEN a.lift >= {events.CLOSED_LIFT} THEN a.y / a.lift
                            ELSE COALESCE(c.normal, a.y) END AS y
                FROM hl a LEFT JOIN closed c USING (id, date)
                ORDER BY a.id, a.date
            """).df()

        n_obs = df.groupby("unique_id").y.transform("size")
        short, df = df[n_obs < MIN_OBS], df[n_obs >= MIN_OBS]
        sf = StatsForecast(models=[AutoETS(season_length=SEASON)], freq="D", n_jobs=-1)
        sf.fit(df)
        fc = sf.predict(h=HORIZON)

        # Which ETS model was chosen for each series (fitted_ is one row per series).
        # For a constant series (e.g. no sales in the window) AutoETS skips the
        # model search and fits a flat level; its result has no "method" name,
        # only "components" (error, trend, season, damped), e.g. "ANNN".
        def method_name(model: dict) -> str:
            if "method" in model:
                return model["method"]
            e, t, s, _ = model["components"]
            return f"ETS({e},{t},{s})"

        methods = [method_name(m.model_) for m in sf.fitted_[:, 0]]
        model_counts.update(methods)
        fc["ets_model"] = fc["unique_id"].map(dict(zip(sf.uids, methods)))
        if len(short):
            means = short.groupby("unique_id").y.mean()
            days = pd.date_range(pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1), periods=HORIZON)
            fc_short = pd.DataFrame([(u, d, m) for u, m in means.items() for d in days],
                                    columns=["unique_id", "ds", "AutoETS"])
            fc_short["ets_model"] = f"MEAN(<{MIN_OBS} obs)"
            fc = pd.concat([fc, fc_short], ignore_index=True)
            model_counts[f"MEAN(<{MIN_OBS} obs)"] += len(means)
        parts.append(fc)
        print(f"  {f.stem}: {df.unique_id.nunique():,} series"
              + (f" + {short.unique_id.nunique():,} short (mean)" if len(short) else "")
              + f" in {time.time() - t:,.0f}s")

    fc = pd.concat(parts, ignore_index=True)
    n_negative = int((fc["AutoETS"] < 0).sum())

    con.register("fc", fc)
    # Future event days: forecast x lift (1 when there is no event or no history).
    lifts = (pd.concat(lift_parts, ignore_index=True) if lift_parts else
             pd.DataFrame({"date": pd.Series(dtype="datetime64[us]"), "store_id": pd.Series(dtype=str),
                           "dept_id": pd.Series(dtype=str), "lift": pd.Series(dtype=float)}))
    con.register("lifts", lifts)
    con.execute(f"""
        COPY (
            SELECT DATE '{TRAIN_END}'                         AS train_end,
                   CAST(ds AS DATE)                           AS target_date,
                   CAST(CAST(ds AS DATE) - DATE '{TRAIN_END}' AS TINYINT) AS lead_days,
                   unique_id                                  AS id,
                   split_part(unique_id, '_', 4) || '_' || split_part(unique_id, '_', 5) AS store_id,
                   GREATEST("AutoETS", 0) * COALESCE(l.lift, 1) AS forecast,  -- clip negatives
                   ets_model
            FROM fc
            LEFT JOIN lifts l
                   ON CAST(l.date AS DATE) = CAST(fc.ds AS DATE)
                  AND l.store_id = split_part(unique_id, '_', 4) || '_' || split_part(unique_id, '_', 5)
                  AND l.dept_id  = split_part(unique_id, '_', 1) || '_' || split_part(unique_id, '_', 2)
            ORDER BY target_date, id
        ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)

    rows, series, first_t, last_t, nulls = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT id), MIN(target_date), MAX(target_date),
               COUNT(*) FILTER (WHERE forecast IS NULL OR isnan(forecast))
        FROM '{out_file}'
    """).fetchone()
    print(f"\nWrote {out_file} in {(time.time() - t0) / 60:,.1f} min")
    print(f"  rows:          {rows:,}   (expect {30_490 * HORIZON:,})")
    print(f"  series:        {series:,}   (expect 30,490)")
    print(f"  targets:       {first_t} -> {last_t}   "
          f"(expect {TRAIN_END + timedelta(days=1)} -> {TRAIN_END + timedelta(days=HORIZON)})")
    print(f"  missing/NaN:   {nulls:,}")
    print(f"  clipped to 0:  {n_negative:,} negative forecasts")
    print("  models chosen:")
    for m, n in model_counts.most_common():
        print(f"    {m:<14} {n:>7,}  ({100 * n / sum(model_counts.values()):.1f}%)")


if __name__ == "__main__":
    main()
