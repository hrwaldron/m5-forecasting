"""Seasonal-naive forecasts for all 30,490 item-store series.

Two backtest setups (--setup):

  rolling (default): 28 origins, 1 target day each, lead 28 days.
      origin k (k = 0..27): train on 2011-01-29 .. 2016-03-28 + k days,
                            forecast train end + 28 days
      origin 0:  train end 2016-03-28 -> forecast 2016-04-25
      origin 27: train end 2016-04-24 -> forecast 2016-05-22
      Every target day is forecast exactly 28 days ahead.

  kaggle: 1 origin, 28 target days, horizons 1-28 (the M5 validation phase).
      train on 2011-01-29 .. 2016-04-24, forecast 2016-04-25 .. 2016-05-22
      Scored with the 12-level WRMSSE, the result is comparable to the
      Kaggle validation leaderboard.

Both setups target the last four weeks of data, so every forecast can be
scored against actual sales (see pipeline/03_evaluate.py).

Method: forecast = sales on the same weekday at least one season (S days,
a multiple of 7) before the target day, and no later than the train end:
    source day = latest same-weekday day <= min(train end, target - S)
- S = 7   (weekly):  rolling: the train-end day itself (lead = 4 weeks).
                     kaggle: the last observed week, repeated (horizons 1-7
                     use last week, 8-14 the same days again, ...), which is
                     M5's "sNaive" benchmark.
- S = 364 (yearly):  the same weekday 52 weeks before the target. 364 rather
                     than 365 keeps the weekday, and it also lines up
                     weekday-anchored holidays such as Mother's Day.
If the item had no price on that day (not on the shelf), it falls back to the
latest earlier same-weekday observation; `source_date` records which day was
used. Items with no history that far back get no forecast (NULL).

Implemented as a DuckDB ASOF join: for each (origin, series, target) row, take
the latest long-table row with the same id and weekday on or before the cutoff.

Input:  data/processed/m5_long/*.parquet
Output: data/forecasts/seasonal_naive_<S>d_<setup>.parquet

Run from the project root:
    uv run python pipeline/02_seasonal_naive.py                                   # weekly, rolling
    uv run python pipeline/02_seasonal_naive.py --season-days 364                 # yearly, rolling
    uv run python pipeline/02_seasonal_naive.py --setup kaggle                    # weekly, Kaggle
    uv run python pipeline/02_seasonal_naive.py --setup te20160327                # earlier window
    uv run python pipeline/02_seasonal_naive.py --setup te20160228                # third window (holdout)
    uv run python pipeline/02_seasonal_naive.py --train-end 2015-06-21            # any origin, horizons 1-28
"""

import argparse
from datetime import date, timedelta
from pathlib import Path
import time

import duckdb

LONG = "data/processed/m5_long/*.parquet"
OUT_DIR = Path("data/forecasts")

# first train end, lead to the first target day, number of origins, target days per origin
SETUPS = {
    "rolling": dict(first_train_end=date(2016, 3, 28), lead_days=28, n_origins=28, n_targets=1),
    "kaggle":  dict(first_train_end=date(2016, 4, 24), lead_days=1,  n_origins=1,  n_targets=28),
    # The Kaggle setup moved back 28 days: the earlier backtest window used by
    # the --train-end 2016-03-27 runs of 04/05/08 (scores 2016-03-28 .. 04-24).
    "te20160327": dict(first_train_end=date(2016, 3, 27), lead_days=1, n_origins=1, n_targets=28),
    "te20160228": dict(first_train_end=date(2016, 2, 28), lead_days=1, n_origins=1, n_targets=28),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season-days", type=int, default=7,
                        help="season length in days; must be a multiple of 7")
    parser.add_argument("--setup", choices=SETUPS, default="rolling")
    parser.add_argument("--train-end", type=date.fromisoformat, default=None,
                        help="one origin with horizons 1-28 from this train end (setup te<YYYYMMDD>); "
                             "overrides --setup")
    args = parser.parse_args()
    season, setup = args.season_days, args.setup
    assert season % 7 == 0, "season must be a multiple of 7 to keep the weekday"
    if args.train_end:
        setup = "kaggle" if args.train_end == SETUPS["kaggle"]["first_train_end"] else f"te{args.train_end:%Y%m%d}"
        cfg = dict(first_train_end=args.train_end, lead_days=1, n_origins=1, n_targets=28)
    else:
        cfg = SETUPS[setup]
    out_file = OUT_DIR / f"seasonal_naive_{season}d_{setup}.parquet"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    con.execute("SET temp_directory = 'data/tmp'")

    # 1. The forecast grid: origin x target day x series.
    #    Weekday uses isodow() on both sides of the join, so it works for any
    #    target date (calendar.csv's `wday` stops at 2016-06-19).
    con.execute(f"""
        CREATE TABLE grid AS
        WITH origins AS (
            SELECT DATE '{cfg['first_train_end']}' + CAST(k AS INTEGER) AS train_end
            FROM range({cfg['n_origins']}) t(k)
        ),
        targets AS (
            SELECT o.train_end,
                   o.train_end + CAST({cfg['lead_days']} + j AS INTEGER) AS target_date
            FROM origins o, range({cfg['n_targets']}) t(j)
        ),
        series AS (SELECT DISTINCT id, store_id FROM '{LONG}')
        SELECT t.train_end, t.target_date,
               CAST(t.target_date - t.train_end AS TINYINT) AS lead_days,
               isodow(t.target_date)                        AS target_dow,
               s.id, s.store_id
        FROM targets t, series s
    """)

    # 2. Seasonal naive: latest same-weekday sales on or before the cutoff
    #    min(train end, target - season).
    con.execute(f"""
        COPY (
            SELECT g.train_end, g.target_date, g.lead_days,
                   g.id, g.store_id,
                   l.sales  AS forecast,
                   l.date   AS source_date
            FROM grid g
            ASOF LEFT JOIN (SELECT id, date, isodow(date) AS dow, sales FROM '{LONG}') l
              ON  l.id   = g.id
              AND l.dow  = g.target_dow
              AND l.date <= LEAST(g.train_end, g.target_date - CAST({season} AS INTEGER))
            ORDER BY g.train_end, g.target_date, g.id
        ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)

    # 3. Checks.
    rows, series, origins, first_t, last_t, leads, missing = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT id), COUNT(DISTINCT train_end),
               MIN(target_date), MAX(target_date),
               list_sort(list_distinct(list(lead_days))),
               COUNT(*) FILTER (WHERE forecast IS NULL)
        FROM '{out_file}'
    """).fetchone()
    first_target = cfg["first_train_end"] + timedelta(days=cfg["lead_days"])
    last_target = first_target + timedelta(days=cfg["n_origins"] - 1 + cfg["n_targets"] - 1)

    print(f"Wrote {out_file} (season = {season} days, setup = {setup}) in {time.time() - t0:,.0f}s")
    print(f"  rows:         {rows:,}   (expect {cfg['n_origins'] * cfg['n_targets'] * 30_490:,})")
    print(f"  series:       {series:,}   (expect 30,490)")
    print(f"  origins:      {origins}   (expect {cfg['n_origins']})")
    print(f"  targets:      {first_t} -> {last_t}   (expect {first_target} -> {last_target})")
    print(f"  lead days:    {leads[0]} .. {leads[-1]}")
    print(f"  no forecast:  {missing:,}   (no same-weekday history before the cutoff)")

    print("\n  Days between source day and target day:")
    for gap, n in con.execute(f"""
        SELECT CAST(target_date - source_date AS INTEGER) AS gap, COUNT(*)
        FROM '{out_file}' WHERE source_date IS NOT NULL
        GROUP BY 1 ORDER BY 1 LIMIT 10
    """).fetchall():
        print(f"    {gap:>4}: {n:>10,}")


if __name__ == "__main__":
    main()
