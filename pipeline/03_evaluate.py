"""Score one or more forecast files against actual sales at the item-store level.

Each forecast file is a Parquet with columns (id, target_date, forecast) and at
most one forecast per (id, target_date). The model name is the file name
without `.parquet`.

Scoring rules:
- Only days where the item was on the shelf (it has a row in the long table)
  are scored; a forecast for a day with no price has no actual.
- With several files, every model is scored on the SAME rows: the item-days
  where all of them have a forecast. Otherwise a model that skips hard cases
  (e.g. new items with no history) would look better than it is.

Metrics are computed per item-store series (`id`) over its scored target days:
    bias %   = (sum forecast - sum actual) / sum actual
    WAPE %   = sum |forecast - actual| / sum actual
    MAE      = mean |forecast - actual|
    RMSE     = sqrt(mean (forecast - actual)^2)
    RMSSE    = RMSE / sqrt(scale), the M5 competition metric, where
               scale = mean of (y_t - y_{t-1})^2 over the series' history,
               from its first non-zero sale to the scale end (the day before
               the first target day). It is the in-sample MSE of a one-day
               naive forecast, so RMSSE < 1 means "better than the naive
               forecast's typical in-sample error". Being squared-error based,
               it is not fooled by forecasting zeros on intermittent series.
    weight   = the series' share of dollar sales (units x price) over the 28
               days up to the scale end; the M5 weights.
    WRMSSE   = sum(weight x RMSSE) / sum(weight) over a group of series
               (item-store level, M5 level 12, in the detail tables).

Headline: the M5 competition score, WRMSSE averaged over 12 aggregation levels
(42,840 series). At each level, forecasts and actuals are summed to that level
(e.g. per store, per state x department), each aggregate series gets its own
RMSSE scale (from its own aggregated history) and weight (its dollar share at
that level; each level's weights sum to 1), and the level's WRMSSE is the
weighted sum. Levels:
     1 total            5 department         9 store x department
     2 state            6 state x category  10 item
     3 store            7 state x department 11 item x state
     4 category         8 store x category  12 item x store
Aggregates are built from the common item-days only, so models stay comparable.
The score is comparable to the Kaggle leaderboard only when coverage is
complete (every model forecasts every series on every target day) and the
forecasts come from the Kaggle setup (02_seasonal_naive.py --setup kaggle:
one origin, horizons 1-28); the script reports whether coverage is complete.

With the default targets (2016-04-25 .. 2016-05-22) the scale end is
2016-04-24, so scales and weights match the M5 validation phase exactly.

bias % and WAPE % are undefined for a series with zero actual sales in the
window, and RMSSE for a series with no sales history (or a flat one) before
the scale end; such series are counted and left out of those summaries only.
Series metrics are summarised across series with equal weight per series
(mean and median), plus WRMSSE.

Outputs:
    printed: 12-level WRMSSE, then item-store detail (overall, by category,
             by store, head-to-head) and daily totals
    data/metrics/series_metrics.parquet  one row per (model, id), for drill-down
    data/metrics/level_metrics.parquet   one row per (model, level): WRMSSE

Run from the project root:
    uv run python pipeline/03_evaluate.py                     # weekly seasonal naive, Kaggle setup
    uv run python pipeline/03_evaluate.py data/forecasts/a.parquet data/forecasts/b.parquet
"""

from pathlib import Path
import sys

import duckdb

LONG = "data/processed/m5_long/*.parquet"
DEFAULT_FORECASTS = ["data/forecasts/seasonal_naive_7d_kaggle.parquet"]
METRICS_DIR = Path("data/metrics")
SERIES_FILE = METRICS_DIR / "series_metrics.parquet"
LEVEL_FILE = METRICS_DIR / "level_metrics.parquet"
WEIGHT_DAYS = 28

# The 12 M5 aggregation levels: (level, name, grouping columns).
LEVELS = [
    (1,  "total",                []),
    (2,  "state",                ["state_id"]),
    (3,  "store",                ["store_id"]),
    (4,  "category",             ["cat_id"]),
    (5,  "department",           ["dept_id"]),
    (6,  "state x category",     ["state_id", "cat_id"]),
    (7,  "state x department",   ["state_id", "dept_id"]),
    (8,  "store x category",     ["store_id", "cat_id"]),
    (9,  "store x department",   ["store_id", "dept_id"]),
    (10, "item",                 ["item_id"]),
    (11, "item x state",         ["item_id", "state_id"]),
    (12, "item x store",         ["id"]),
]


def group_key(cols: list[str]) -> str:
    """SQL expression naming the aggregate series a row belongs to."""
    if not cols:
        return "'total'"
    if len(cols) == 1:
        return cols[0]
    return "concat_ws('|', " + ", ".join(cols) + ")"

# Summary across series; each series counts once, except WRMSSE.
SUMMARY = """
    COUNT(*)                                   AS n_series,
    COUNT(*) FILTER (WHERE actual = 0)         AS zero_sales,
    MEDIAN(bias_pct)                           AS med_bias,
    MEDIAN(wape_pct)                           AS med_wape,
    AVG(mae)                                   AS mean_mae,
    AVG(rmse)                                  AS mean_rmse,
    AVG(rmsse)                                 AS mean_rmsse,
    MEDIAN(rmsse)                              AS med_rmsse,
    SUM(weight * rmsse) FILTER (WHERE rmsse IS NOT NULL)
      / SUM(weight)     FILTER (WHERE rmsse IS NOT NULL) AS wrmsse
"""


def main() -> None:
    files = sys.argv[1:] or DEFAULT_FORECASTS
    models = [Path(f).stem for f in files]
    assert len(set(models)) == len(models), f"duplicate model names: {models}"
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    con.execute("SET temp_directory = 'data/tmp'")

    # 1. Stack all forecasts into one long table. `pos` keeps the command-line
    #    order for printing.
    con.execute("""CREATE TABLE fc (pos INTEGER, model VARCHAR, id VARCHAR,
                                    target_date DATE, forecast DOUBLE)""")
    for pos, (model, f) in enumerate(zip(models, files)):
        con.execute(f"""
            INSERT INTO fc
            SELECT {pos}, '{model}', id, target_date, CAST(forecast AS DOUBLE) FROM '{f}'
        """)
        dupes = con.execute(f"""
            SELECT COUNT(*) - COUNT(DISTINCT (id, target_date)) FROM fc WHERE model = '{model}'
        """).fetchone()[0]
        assert dupes == 0, (f"{f}: {dupes:,} repeated (id, target_date) rows; "
                            "score one origin/lead at a time")

    # 2. Attach actuals (NULL = not on the shelf that day).
    con.execute(f"""
        CREATE TABLE fa AS
        SELECT fc.*, l.item_id, l.dept_id, l.cat_id, l.store_id, l.state_id,
               CAST(l.sales AS DOUBLE) AS actual
        FROM fc LEFT JOIN '{LONG}' l ON l.id = fc.id AND l.date = fc.target_date
    """)

    # 3. Common rows: on the shelf, and every model has a forecast.
    con.execute(f"""
        CREATE TABLE common AS
        SELECT id, target_date FROM fa
        WHERE forecast IS NOT NULL AND actual IS NOT NULL
        GROUP BY id, target_date
        HAVING COUNT(*) = {len(models)}
    """)
    n_common = con.execute("SELECT COUNT(*) FROM common").fetchone()[0]

    print("Coverage (item-days)")
    print(f"  {'model':<24} {'rows':>10} {'off shelf':>10} {'no fcst':>9} {'scored':>10}")
    for model in models:
        rows, off, nof = con.execute(f"""
            SELECT COUNT(*),
                   COUNT(*) FILTER (WHERE actual IS NULL),
                   COUNT(*) FILTER (WHERE forecast IS NULL AND actual IS NOT NULL)
            FROM fa WHERE model = '{model}'
        """).fetchone()
        print(f"  {model:<24} {rows:>10,} {off:>10,} {nof:>9,} {n_common:>10,}")

    con.execute("CREATE TABLE scored AS SELECT fa.* FROM fa JOIN common USING (id, target_date)")

    # 4. RMSSE scale and M5 weight for every aggregate series at all 12 levels,
    #    from history before the targets. Level 12 (g = id) feeds the
    #    item-store detail; all levels feed the headline WRMSSE.
    scale_end = con.execute("SELECT MIN(target_date) - 1 FROM scored").fetchone()[0]
    con.execute("CREATE TABLE level_scales (level INTEGER, g VARCHAR, scale DOUBLE, weight DOUBLE)")
    for level, _, cols in LEVELS:
        con.execute(f"""
            INSERT INTO level_scales
            WITH hist AS (
                -- daily sales and dollar sales of the aggregate series
                SELECT {group_key(cols)} AS g, date,
                       SUM(CAST(sales AS DOUBLE))              AS sales,
                       SUM(CAST(sales AS DOUBLE) * sell_price) AS revenue
                FROM '{LONG}' WHERE date <= DATE '{scale_end}'
                GROUP BY 1, 2
            ),
            first_sale AS (
                SELECT g, MIN(date) AS first_sale FROM hist WHERE sales > 0 GROUP BY g
            ),
            steps AS (
                SELECT h.g, h.date, h.sales, f.first_sale,
                       LAG(h.date)  OVER w AS prev_date,
                       LAG(h.sales) OVER w AS prev_sales
                FROM hist h JOIN first_sale f USING (g)
                WHERE h.date >= f.first_sale
                WINDOW w AS (PARTITION BY h.g ORDER BY h.date)
            ),
            sq AS (
                -- The long table has no rows for days without a price; in the
                -- raw data those days are zeros. Across such a gap the daily
                -- steps are prev -> 0, 0 -> ... -> 0, 0 -> current, so the
                -- squared steps sum to prev^2 + current^2. A gap at the very
                -- end (off the shelf on the scale end) adds last^2.
                -- (Checked: there are no such gaps up to 2016-04-24, so on this
                -- data every step is a normal day-to-day change.)
                SELECT g,
                       SUM(CASE WHEN prev_date IS NULL         THEN 0
                                WHEN date - prev_date = 1      THEN POWER(sales - prev_sales, 2)
                                ELSE POWER(prev_sales, 2) + POWER(sales, 2) END)
                       + CASE WHEN MAX(date) < DATE '{scale_end}'
                              THEN POWER(ARG_MAX(sales, date), 2) ELSE 0 END  AS sum_sq,
                       DATE '{scale_end}' - ANY_VALUE(first_sale)            AS n_steps
                FROM steps GROUP BY g
            ),
            revenue AS (
                SELECT g, SUM(revenue) AS revenue
                FROM hist WHERE date > DATE '{scale_end}' - {WEIGHT_DAYS}
                GROUP BY g
            )
            SELECT {level}, s.g,
                   CASE WHEN s.n_steps > 0 AND s.sum_sq > 0
                        THEN s.sum_sq / s.n_steps END                        AS scale,
                   COALESCE(r.revenue, 0) / SUM(COALESCE(r.revenue, 0)) OVER () AS weight
            FROM sq s LEFT JOIN revenue r USING (g)
        """)

    # 5. Headline: WRMSSE per level and the 12-level average, per model.
    #    Coverage is complete when every series has a scored forecast on every
    #    target day (needed for a leaderboard-comparable score).
    n_ids, n_days = con.execute(f"""
        SELECT COUNT(DISTINCT id), COUNT(DISTINCT target_date) FROM fa
    """).fetchone()
    complete = n_common == n_ids * n_days
    con.execute("CREATE TABLE level_metrics (pos INTEGER, model VARCHAR, level INTEGER, "
                "name VARCHAR, n_series BIGINT, wrmsse DOUBLE)")
    for level, name, cols in LEVELS:
        con.execute(f"""
            INSERT INTO level_metrics
            WITH agg AS (
                SELECT pos, model, {group_key(cols)} AS g, target_date,
                       SUM(forecast) AS f, SUM(actual) AS a
                FROM scored GROUP BY ALL
            ),
            mse AS (
                SELECT pos, model, g, AVG(POWER(f - a, 2)) AS mse FROM agg GROUP BY ALL
            )
            SELECT m.pos, m.model, {level}, '{name}', COUNT(*),
                   SUM(ls.weight * SQRT(m.mse / ls.scale)) FILTER (WHERE ls.scale IS NOT NULL)
                     / SUM(ls.weight)                      FILTER (WHERE ls.scale IS NOT NULL)
            FROM mse m JOIN level_scales ls ON ls.level = {level} AND ls.g = m.g
            GROUP BY m.pos, m.model
        """)
    con.execute(f"""
        COPY (SELECT * EXCLUDE (pos) FROM level_metrics ORDER BY pos, level)
        TO '{LEVEL_FILE}' (FORMAT parquet)
    """)

    print(f"\nM5 WRMSSE by aggregation level (scale end {scale_end}; "
          f"coverage {'complete' if complete else 'INCOMPLETE: not leaderboard-comparable'})")
    print(f"  {'level':<24} {'series':>7} " + " ".join(f"{m[:24]:>24}" for m in models))
    for level, name, _ in LEVELS:
        vals = dict(con.execute(
            "SELECT model, wrmsse FROM level_metrics WHERE level = ?", [level]).fetchall())
        n = con.execute(
            "SELECT MAX(n_series) FROM level_metrics WHERE level = ?", [level]).fetchone()[0]
        print(f"  {f'{level:>2} {name}':<24} {n:>7,} " + " ".join(f"{vals[m]:>24.3f}" for m in models))
    means = dict(con.execute(
        "SELECT model, AVG(wrmsse) FROM level_metrics GROUP BY model").fetchall())
    print(f"  {'WRMSSE (mean of 12)':<24} {'':>7} " + " ".join(f"{means[m]:>24.3f}" for m in models))

    # 6. Per-series metrics (item-store level): one row per (model, id).
    con.execute("""
        CREATE TABLE series AS
        SELECT sc.pos, sc.model, sc.id,
               ANY_VALUE(sc.cat_id)   AS cat_id,
               ANY_VALUE(sc.store_id) AS store_id,
               COUNT(*)               AS n_days,
               SUM(sc.actual)         AS actual,
               SUM(sc.forecast)       AS forecast,
               CASE WHEN SUM(sc.actual) > 0
                    THEN 100.0 * (SUM(sc.forecast) - SUM(sc.actual)) / SUM(sc.actual) END AS bias_pct,
               CASE WHEN SUM(sc.actual) > 0
                    THEN 100.0 * SUM(ABS(sc.forecast - sc.actual)) / SUM(sc.actual) END   AS wape_pct,
               AVG(ABS(sc.forecast - sc.actual))                  AS mae,
               SQRT(AVG(POWER(sc.forecast - sc.actual, 2)))       AS rmse,
               SQRT(AVG(POWER(sc.forecast - sc.actual, 2)) / ANY_VALUE(s.scale)) AS rmsse,
               COALESCE(ANY_VALUE(s.weight), 0)                   AS weight,
               ANY_VALUE(s.scale)                                 AS scale
        FROM scored sc
        LEFT JOIN (SELECT g AS id, scale, weight FROM level_scales WHERE level = 12) s USING (id)
        GROUP BY sc.pos, sc.model, sc.id
    """)
    con.execute(f"""
        COPY (SELECT * EXCLUDE (pos) FROM series ORDER BY pos, id)
        TO '{SERIES_FILE}' (FORMAT parquet, COMPRESSION zstd)
    """)
    no_scale, w_no_scale = con.execute("""
        SELECT COUNT(*), COALESCE(SUM(weight), 0) FROM series WHERE pos = 0 AND rmsse IS NULL
    """).fetchone()
    print(f"\nRMSSE scale and weights: history to {scale_end}, "
          f"weights = dollar sales over the last {WEIGHT_DAYS} days")
    print(f"  series without a scale (no or flat sales history): {no_scale:,} "
          f"(their weight share: {100 * w_no_scale:.3f}%)")

    # 7. Item-store detail: summaries across series.
    def show(title: str, group_by: str | None) -> None:
        sel = f"{group_by}, " if group_by else ""
        rows = con.execute(f"""
            SELECT {sel}model, {SUMMARY} FROM series
            GROUP BY {sel}pos, model ORDER BY {sel}pos
        """).fetchall()
        print(f"\n{title}")
        print(f"  {group_by or '':<10} {'model':<22} {'series':>7} {'zero':>5} {'med bias%':>9} "
              f"{'med WAPE%':>9} {'mean MAE':>8} {'mean RMSE':>9} "
              f"{'mean RMSSE':>10} {'med RMSSE':>9} {'WRMSSE':>7}")
        prev = None
        for r in rows:
            key, vals = (str(r[0]), r[1:]) if group_by else ("all", r)
            model, n, zero, mbias, mwape, mae, rmse, rmsse, mrmsse, wrmsse = vals
            shown = key if key != prev else ""
            prev = key
            print(f"  {shown:<10} {model:<22} {n:>7,} {zero:>5,} {mbias:>9.1f} "
                  f"{mwape:>9.1f} {mae:>8.3f} {rmse:>9.3f} "
                  f"{rmsse:>10.3f} {mrmsse:>9.3f} {wrmsse:>7.3f}")

    show("Item-store detail (metrics per item-store series, summarised across series)", None)
    show("By category", "cat_id")
    show("By store", "store_id")

    # 8. Head-to-head: share of series where each model has the lowest RMSSE.
    #    (Within a series the scale is fixed, so this is the same ranking as RMSE.)
    if len(models) > 1:
        # is_min: this model has the lowest RMSSE for the series; n_min: how many
        # models share it (> 1 = tie). Errors are integers over the same days,
        # so exact ties are real ties.
        con.execute("""
            CREATE TABLE best AS
            WITH m AS (SELECT id, MIN(rmse) AS min_err FROM series GROUP BY id),
                 c AS (SELECT s.id, COUNT(*) FILTER (WHERE s.rmse = m.min_err) AS n_min
                       FROM series s JOIN m USING (id) GROUP BY s.id)
            SELECT s.id, s.cat_id, s.model, s.rmse = m.min_err AS is_min, c.n_min
            FROM series s JOIN m USING (id) JOIN c USING (id)
        """)
        print("\nHead-to-head: % of series where the model has the strictly lowest RMSSE")
        cats = [r[0] for r in con.execute("SELECT DISTINCT cat_id FROM best ORDER BY 1").fetchall()]
        print(f"  {'model':<24} {'all':>8} " + " ".join(f"{c:>10}" for c in cats))

        def wins(where: str) -> tuple[dict[str, float], float]:
            rows = dict(con.execute(f"""
                SELECT model, 100.0 * COUNT(*) FILTER (WHERE is_min AND n_min = 1) / COUNT(*)
                FROM best WHERE {where} GROUP BY model
            """).fetchall())
            ties = con.execute(f"""
                SELECT 100.0 * COUNT(DISTINCT id) FILTER (WHERE n_min > 1) / COUNT(DISTINCT id)
                FROM best WHERE {where}
            """).fetchone()[0]
            return rows, ties

        table = {"all": wins("TRUE")} | {c: wins(f"cat_id = '{c}'") for c in cats}
        for m in models:
            print(f"  {m:<24} {table['all'][0][m]:>8.1f} "
                  + " ".join(f"{table[c][0][m]:>10.1f}" for c in cats))
        print(f"  {'(tie)':<24} {table['all'][1]:>8.1f} "
              + " ".join(f"{table[c][1]:>10.1f}" for c in cats))

    # 9. Aggregate check: bias of each day's total units, one column per model.
    con.execute("""
        CREATE TABLE daily AS
        SELECT target_date, model,
               SUM(actual) AS actual,
               100.0 * (SUM(forecast) - SUM(actual)) / SUM(actual) AS bias_pct
        FROM scored GROUP BY target_date, model
    """)
    print("\nDaily total units (all series summed): bias % of each day's total")
    print(f"  {'target_date':<12} {'actual':>9} " + " ".join(f"{m[:20]:>20}" for m in models))
    for (d,) in con.execute("SELECT DISTINCT target_date FROM daily ORDER BY 1").fetchall():
        vals = dict(con.execute(
            "SELECT model, bias_pct FROM daily WHERE target_date = ?", [d]).fetchall())
        actual = con.execute(
            "SELECT ANY_VALUE(actual) FROM daily WHERE target_date = ?", [d]).fetchone()[0]
        print(f"  {str(d):<12} {actual:>9,.0f} " + " ".join(f"{vals[m]:>20.1f}" for m in models))
    print(f"  {'mean |bias|':<12} {'':>9} " + " ".join(
        f"{con.execute('SELECT AVG(ABS(bias_pct)) FROM daily WHERE model = ?', [m]).fetchone()[0]:>20.1f}"
        for m in models))

    print(f"\nPer-series metrics written to {SERIES_FILE}")


if __name__ == "__main__":
    main()
