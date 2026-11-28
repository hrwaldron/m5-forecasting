"""Choose between two forecast models using their accuracy on the previous window.

The idea: instead of a fixed 50/50 average, use whichever model was more
accurate on the 28 days *before* the target window. Both models are re-run
from an earlier origin (04_ets.py / 05_lightgbm.py --train-end 2016-03-27),
scored on 2016-03-28 .. 2016-04-24 (actuals known at forecast time), and the
result decides how to combine their forecasts for 2016-04-25 .. 2016-05-22.
Nothing from the target window is used to choose; that would be hindsight.

Rules (--rule):
    series       per item-store: keep the model with the lower MSE on the
                 previous window (hard selection, 30,490 decisions).
    cell         per store x department: keep the model with the lower
                 weighted RMSSE of its items on the previous window
                 (70 decisions, each based on ~40-500 series, so far less noise).
    inverse_mse  per item-store: weights proportional to 1 / MSE on the
                 previous window (a soft version of `series`; when the two
                 errors are close the weights stay close to 50/50).

Why MSE for the per-series rules: within one series both models share the
same RMSSE scale, so comparing MSE is the same as comparing RMSSE, and
1/MSE weights equal 1/RMSSE^2 weights. The `cell` rule compares across series,
so there each series' error is scaled (RMSSE) and dollar-weighted, as in the
level-12 WRMSSE.

Series without a previous-window score (not yet on the shelf then) get 50/50.

Result (ETS vs weekly LightGBM; 12-level WRMSSE on 2016-04-25 .. 05-22):
    series 0.676, cell 0.671, inverse_mse 0.693; with middle-out 0.664 / 0.665 / 0.661.
    None beats the plain 50/50 average with middle-out (0.661). The March
    winner of a series wins again in the test window for only 50.4% of series,
    so per-series past accuracy is noise here: combining beats selecting.

Middle-out (as in 06_ensemble.py): pass the result to
    06_ensemble.py --inputs <this file> --reconcile-to lgbm_kaggle.parquet
so levels 1-9 come from LightGBM and the selection only decides the split
across items.

Input:  --prev A_prev B_prev  forecasts for the previous window (same model order as --test)
        --test A B            forecasts for the target window
Output: data/forecasts/<name>.parquet
        data/metrics/<name>_choice.parquet   (per series: prev-window MSE of each
                                              model and the weight given to model A)

Run from the project root:
    uv run python pipeline/07_select.py --rule series --name sel_series_kaggle
    uv run python pipeline/07_select.py --rule cell --name sel_cell_kaggle
    uv run python pipeline/07_select.py --rule inverse_mse --name sel_invmse_kaggle
"""

import argparse
from pathlib import Path

import duckdb

LONG = "data/processed/m5_long/*.parquet"
OUT_DIR = Path("data/forecasts")
METRICS_DIR = Path("data/metrics")
WEIGHT_DAYS = 28
DEFAULT_PREV = ["data/forecasts/ets_te20160327.parquet", "data/forecasts/lgbm_te20160327.parquet"]
DEFAULT_TEST = ["data/forecasts/ets_kaggle.parquet", "data/forecasts/lgbm_kaggle.parquet"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule", choices=["series", "cell", "inverse_mse"], required=True)
    parser.add_argument("--prev", nargs=2, default=DEFAULT_PREV)
    parser.add_argument("--test", nargs=2, default=DEFAULT_TEST)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    out_file = OUT_DIR / f"{args.name}.parquet"
    choice_file = METRICS_DIR / f"{args.name}_choice.parquet"
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    (a_prev, b_prev), (a_test, b_test) = args.prev, args.test
    prev_end = con.execute(f"SELECT MAX(target_date) FROM '{a_prev}'").fetchone()[0]
    prev_start, scale_end = con.execute(
        f"SELECT MIN(target_date), MIN(target_date) - 1 FROM '{a_prev}'").fetchone()
    test_start = con.execute(f"SELECT MIN(target_date) FROM '{a_test}'").fetchone()[0]
    assert prev_end < test_start, "previous window must end before the target window starts"

    # 1. Previous-window MSE of each model per series (rows where both forecast).
    con.execute(f"""
        CREATE TABLE prev AS
        SELECT a.id, l.store_id, l.dept_id,
               AVG(POWER(a.forecast - l.sales, 2)) AS mse_a,
               AVG(POWER(b.forecast - l.sales, 2)) AS mse_b
        FROM '{a_prev}' a
        JOIN '{b_prev}' b USING (id, target_date)
        JOIN '{LONG}' l ON l.id = a.id AND l.date = a.target_date
        GROUP BY ALL
    """)

    # 2. RMSSE scale and dollar weight per series, from history before the
    #    previous window (same definitions as 03_evaluate.py, level 12).
    con.execute(f"""
        CREATE TABLE sw AS
        WITH h AS (
            SELECT id, date, CAST(sales AS DOUBLE) AS sales, sell_price,
                   MIN(date) FILTER (WHERE sales > 0) OVER (PARTITION BY id) AS first_sale
            FROM '{LONG}' WHERE date <= DATE '{scale_end}'
        ),
        d AS (
            SELECT id, date, sales, sell_price, first_sale,
                   sales - LAG(sales) OVER (PARTITION BY id ORDER BY date) AS step
            FROM h WHERE date >= first_sale
        )
        SELECT id,
               SUM(step * step) / NULLIF(DATE '{scale_end}' - ANY_VALUE(first_sale), 0) AS scale,
               SUM(sales * sell_price) FILTER (WHERE date > DATE '{scale_end}' - {WEIGHT_DAYS}) AS revenue
        FROM d GROUP BY id
    """)

    # 3. Weight given to model A per series.
    if args.rule == "series":
        w_a = "CASE WHEN mse_a < mse_b THEN 1.0 WHEN mse_a > mse_b THEN 0.0 ELSE 0.5 END"
        con.execute(f"CREATE TABLE choice AS SELECT *, {w_a} AS w_a FROM prev")
    elif args.rule == "inverse_mse":
        # w_a = (1/mse_a) / (1/mse_a + 1/mse_b) = mse_b / (mse_a + mse_b)
        con.execute("""
            CREATE TABLE choice AS
            SELECT *, CASE WHEN mse_a + mse_b > 0 THEN mse_b / (mse_a + mse_b) ELSE 0.5 END AS w_a
            FROM prev
        """)
    else:  # cell
        con.execute("""
            CREATE TABLE choice AS
            WITH s AS (
                SELECT p.*, sw.scale, COALESCE(sw.revenue, 0) AS revenue
                FROM prev p LEFT JOIN sw USING (id)
            ),
            cell AS (
                SELECT store_id, dept_id,
                       SUM(revenue * SQRT(mse_a / scale)) FILTER (WHERE scale > 0) AS wrmsse_a,
                       SUM(revenue * SQRT(mse_b / scale)) FILTER (WHERE scale > 0) AS wrmsse_b
                FROM s GROUP BY ALL
            )
            SELECT s.id, s.store_id, s.dept_id, s.mse_a, s.mse_b,
                   CASE WHEN c.wrmsse_a < c.wrmsse_b THEN 1.0
                        WHEN c.wrmsse_a > c.wrmsse_b THEN 0.0 ELSE 0.5 END AS w_a
            FROM s JOIN cell c USING (store_id, dept_id)
        """)

    con.execute(f"COPY choice TO '{choice_file}' (FORMAT parquet)")

    # 4. Combine the target-window forecasts with those weights (50/50 if no prev score).
    con.execute(f"""
        COPY (
            SELECT a.train_end, a.target_date, a.lead_days, a.id, a.store_id,
                   COALESCE(c.w_a, 0.5) * a.forecast
                   + (1 - COALESCE(c.w_a, 0.5)) * b.forecast AS forecast
            FROM '{a_test}' a
            JOIN '{b_test}' b USING (id, target_date)
            LEFT JOIN choice c USING (id)
            ORDER BY a.target_date, a.id
        ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
    """)

    n, n_choice, mean_wa, pick_a, pick_b, rows = con.execute(f"""
        SELECT (SELECT COUNT(DISTINCT id) FROM '{a_test}'),
               COUNT(*), AVG(w_a),
               COUNT(*) FILTER (WHERE w_a = 1), COUNT(*) FILTER (WHERE w_a = 0),
               (SELECT COUNT(*) FROM '{out_file}')
        FROM choice
    """).fetchone()
    print(f"Wrote {out_file}  (rule: {args.rule})")
    print(f"  previous window: {prev_start} -> {prev_end}   target window starts {test_start}")
    print(f"  A = {a_test}\n  B = {b_test}")
    print(f"  series scored on previous window: {n_choice:,} of {n:,} (rest get 50/50)")
    print(f"  mean weight on A: {mean_wa:.3f}   all-A: {pick_a:,}   all-B: {pick_b:,}")
    print(f"  rows: {rows:,}")
    print(f"  per-series choices: {choice_file}")


if __name__ == "__main__":
    main()
