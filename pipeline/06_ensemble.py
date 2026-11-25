"""Weighted average of forecast files (an ensemble).

    forecast = sum_i  w_i * forecast_i      (weights are normalised to sum to 1)

Why it helps: ETS and LightGBM make different kinds of errors (ETS smooths
each series' own history; LightGBM learns shared calendar/price effects across
items). Averaging cancels part of the errors that are not shared, and each
model wins on roughly half the series, so the average is usually better than
either one.

The default is an equal-weight average. Weights are NOT tuned on the scoring
window (2016-04-25 .. 2016-05-22): choosing the weight that scores best on the
same days we report would be fitting to the test set. Tuning would need a
separate validation window with forecasts from both models.

Middle-out reconciliation (--reconcile-to FILE):
    M5 levels 1-9 (total, state, store, category, department and their
    combinations) are all sums of store x department cells. A plain average
    of ETS and LightGBM helps at item level but drags those aggregates toward
    ETS's weaker pattern. With --reconcile-to, the averaged item forecasts are
    rescaled so that each store x department x day sums to the total of FILE:
        forecast_i = avg_i * total_FILE(cell, day) / total_avg(cell, day)
    Levels 1-9 then equal FILE's forecasts exactly; the average only decides
    how each cell's total is split across its items (levels 10-12).
    Result on the validation window: WRMSSE 0.668 vs 0.675 (LightGBM alone)
    and 0.693 (plain 50/50 average).

Input:  forecast Parquet files with (train_end, target_date, lead_days, id, store_id, forecast)
Output: data/forecasts/<name>.parquet

Run from the project root:
    uv run python pipeline/06_ensemble.py                       # ETS + LightGBM, 50/50
    uv run python pipeline/06_ensemble.py --reconcile-to data/forecasts/lgbm_kaggle.parquet \\
        --name ens_ets_lgbm_mo_kaggle                           # 50/50, middle-out to LightGBM
    uv run python pipeline/06_ensemble.py --inputs a.parquet b.parquet --weights 0.3 0.7 --name ens_x
"""

import argparse
from pathlib import Path

import duckdb

DEFAULT_INPUTS = ["data/forecasts/ets_kaggle.parquet", "data/forecasts/lgbm_kaggle.parquet"]
OUT_DIR = Path("data/forecasts")
LONG = "data/processed/m5_long/*.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument("--weights", nargs="+", type=float, default=None,
                        help="one weight per input (default: equal)")
    parser.add_argument("--reconcile-to", default=None,
                        help="forecast file whose store x department x day totals to match")
    parser.add_argument("--name", default="ens_ets_lgbm_kaggle")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    weights = args.weights or [1.0] * len(args.inputs)
    assert len(weights) == len(args.inputs), "need one weight per input"
    weights = [w / sum(weights) for w in weights]
    out_file = Path(args.out_dir) / f"{args.name}.parquet"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    # Stack the inputs with their weights, then sum weight x forecast per item-day.
    stacked = " UNION ALL ".join(
        f"SELECT train_end, target_date, lead_days, id, store_id, "
        f"CAST(forecast AS DOUBLE) AS forecast, {w} AS w, {i} AS src FROM '{f}'"
        for i, (f, w) in enumerate(zip(args.inputs, weights))
    )
    con.execute(f"""
        CREATE TABLE avg AS
        SELECT ANY_VALUE(train_end) AS train_end, target_date,
               ANY_VALUE(lead_days) AS lead_days, id, ANY_VALUE(store_id) AS store_id,
               SUM(w * forecast)    AS forecast
        FROM ({stacked})
        WHERE forecast IS NOT NULL
        GROUP BY id, target_date
        -- only item-days where every input has a forecast
        HAVING COUNT(DISTINCT src) = {len(args.inputs)}
    """)

    if args.reconcile_to:
        # Rescale within each store x department x day so the cell total matches
        # the reference file's total for the same items.
        con.execute(f"""
            CREATE TABLE result AS
            WITH a AS (
                SELECT a.*, d.dept_id, r.forecast AS ref
                FROM avg a
                JOIN '{args.reconcile_to}' r USING (id, target_date)
                JOIN (SELECT DISTINCT id, dept_id FROM '{LONG}') d USING (id)
            ),
            cell AS (
                SELECT store_id, dept_id, target_date,
                       SUM(forecast) AS avg_tot, SUM(ref) AS ref_tot
                FROM a GROUP BY ALL
            )
            SELECT a.train_end, a.target_date, a.lead_days, a.id, a.store_id,
                   CASE WHEN c.avg_tot > 0 THEN a.forecast * c.ref_tot / c.avg_tot
                        ELSE a.ref END AS forecast
            FROM a JOIN cell c USING (store_id, dept_id, target_date)
        """)
    else:
        con.execute("CREATE TABLE result AS SELECT * FROM avg")

    con.execute(f"""
        COPY (SELECT * FROM result ORDER BY target_date, id)
        TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)

    rows, series = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT id) FROM '{out_file}'").fetchone()
    in_rows = [con.execute(f"SELECT COUNT(*) FROM '{f}'").fetchone()[0] for f in args.inputs]
    print(f"Wrote {out_file}")
    for f, w, n in zip(args.inputs, weights, in_rows):
        print(f"  {w:.3f} x {f}  ({n:,} rows)")
    if args.reconcile_to:
        print(f"  reconciled to store x department x day totals of {args.reconcile_to}")
    print(f"  rows: {rows:,}  series: {series:,}")


if __name__ == "__main__":
    main()
