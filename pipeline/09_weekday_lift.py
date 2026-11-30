"""Weekday lift for ETS series that were fitted without a weekly pattern.

Problem: AutoETS picks a model per series by AICc. For about a third of the
series (mostly sparse items) it picks ETS(A,N,N), level only, because a
weekly pattern estimated from that one noisy series does not pay for its 7
extra parameters. Those series get the same forecast on every weekday,
although the store as a whole sells far more on weekends.

Fix (pooling, as with the holiday lifts): borrow the weekday pattern from the
item's store x department, which has plenty of data.
    profile(store, dept, weekday) = mean sales on that weekday
                                    / mean sales over all weekdays
over the 364 days (52 full weeks) up to the train end, leaving out days within
3 days of an event (they would bias the weekdays that holidays fall on). The
7 values average 1, so the forecast's weekly total is unchanged; only its
split across the week changes:
    forecast = ETS forecast x profile(store, dept, weekday of the target day)
Series whose ETS model already has a seasonal component keep their own
pattern and are left as they are.

Input:  an ETS forecast file (with the ets_model column), e.g. data/forecasts/ets_ev_kaggle.parquet
Output: the same file name with _wd after the model name, e.g. ets_ev_wd_kaggle.parquet

Run from the project root:
    uv run python pipeline/09_weekday_lift.py data/forecasts/ets_ev_kaggle.parquet
"""

import argparse
from pathlib import Path

import duckdb

import events

LONG = "data/processed/m5_long/*.parquet"
PROFILE_DAYS = 364   # 52 full weeks: every weekday counted equally often


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ets_file", type=Path)
    args = parser.parse_args()
    stem = args.ets_file.stem                       # e.g. ets_ev_kaggle
    model, setup = stem.rsplit("_", 1)
    out_file = args.ets_file.with_name(f"{model}_wd_{setup}.parquet")

    con = duckdb.connect()
    events.ensure_event_window(con)
    train_end = con.execute(f"SELECT MAX(train_end) FROM '{args.ets_file}'").fetchone()[0]

    # Weekday profile per store x department, from normal (non-event) days.
    con.execute(f"""
        CREATE TABLE profile AS
        WITH cell AS (
            SELECT l.store_id, l.dept_id, l.date, dayofweek(l.date) AS dow,
                   SUM(l.sales)::DOUBLE AS s
            FROM '{LONG}' l
            JOIN event_window_cal ew USING (date)
            WHERE l.date > DATE '{train_end}' - {PROFILE_DAYS} AND l.date <= DATE '{train_end}'
              AND ew.event_ahead = 'none' AND ew.event_behind = 'none'
            GROUP BY ALL
        ),
        by_dow AS (
            SELECT store_id, dept_id, dow, AVG(s) AS s FROM cell GROUP BY ALL
        )
        SELECT store_id, dept_id, dow, s / AVG(s) OVER (PARTITION BY store_id, dept_id) AS profile
        FROM by_dow
    """)

    con.execute(f"""
        COPY (
            SELECT f.train_end, f.target_date, f.lead_days, f.id, f.store_id,
                   CASE WHEN f.ets_model LIKE '%,N)' THEN f.forecast * p.profile
                        ELSE f.forecast END AS forecast,
                   f.ets_model
            FROM '{args.ets_file}' f
            LEFT JOIN profile p
                   ON p.store_id = f.store_id
                  AND p.dept_id = split_part(f.id, '_', 1) || '_' || split_part(f.id, '_', 2)
                  AND p.dow = dayofweek(f.target_date)
            ORDER BY f.target_date, f.id
        ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)

    rows, series, adjusted, nulls, tot_in, tot_out = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT o.id),
               COUNT(DISTINCT o.id) FILTER (WHERE o.ets_model LIKE '%,N)'),
               COUNT(*) FILTER (WHERE o.forecast IS NULL),
               (SELECT SUM(forecast) FROM '{args.ets_file}'), SUM(o.forecast)
        FROM '{out_file}' o
    """).fetchone()
    lo, hi = con.execute("SELECT MIN(profile), MAX(profile) FROM profile").fetchone()
    print(f"Wrote {out_file}")
    print(f"  train end {train_end}; profile from {PROFILE_DAYS} days, event days left out")
    print(f"  rows: {rows:,}   series: {series:,}   adjusted (no ETS season): {adjusted:,}")
    print(f"  profile range: {lo:.2f} .. {hi:.2f}   missing forecasts: {nulls:,}")
    print(f"  total units: {tot_in:,.0f} -> {tot_out:,.0f}  "
          f"({100 * (tot_out / tot_in - 1):+.2f}%, ~0 expected over 4 full weeks)")


if __name__ == "__main__":
    main()
