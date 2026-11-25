"""Build the long-format M5 table: one row per item-store-day.

Input  (data/raw):       sales_train_evaluation.csv (wide), calendar.csv, sell_prices.csv
Output (data/processed): m5_long/<store_id>.parquet   (one file per store, 10 files)

Processing one store at a time keeps peak memory small (~6M rows per store
instead of ~59M at once), and per-store files are a natural partition for
the backtests and the pipeline later on.

Run from the project root:
    uv run python pipeline/01_build_long_table.py
"""

from pathlib import Path
import time

import duckdb

RAW = Path("data/raw")
OUT_DIR = Path("data/processed/m5_long")
TMP_DIR = Path("data/tmp")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    con.execute(f"SET temp_directory = '{TMP_DIR}'")    # spill to disk instead of failing
    con.execute("SET preserve_insertion_order = false")  # we sort explicitly; saves memory
    con.execute("SET threads = 4")                       # fewer threads = less memory in flight

    # 1. Load the raw files once into DuckDB tables (all small enough: < 1 GB total).
    con.execute(f"CREATE TABLE sales_wide AS SELECT * FROM read_csv_auto('{RAW / 'sales_train_evaluation.csv'}')")
    con.execute(f"CREATE TABLE calendar   AS SELECT * FROM read_csv_auto('{RAW / 'calendar.csv'}')")
    con.execute(f"CREATE TABLE prices     AS SELECT * FROM read_csv_auto('{RAW / 'sell_prices.csv'}')")

    stores = [r[0] for r in con.execute("SELECT DISTINCT store_id FROM sales_wide ORDER BY 1").fetchall()]
    print(f"Loaded raw files in {time.time() - t0:,.0f}s. Processing {len(stores)} stores...")

    # 2. One store at a time: wide -> long, join calendar + prices, write Parquet.
    for store in stores:
        t_store = time.time()
        out_file = OUT_DIR / f"{store}.parquet"

        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE store_long AS
            UNPIVOT (SELECT * FROM sales_wide WHERE store_id = '{store}')
            ON COLUMNS('^d_')
            INTO NAME d VALUE sales
        """)

        con.execute(f"""
            COPY (
                SELECT
                    s.id,
                    s.item_id,
                    s.dept_id,
                    s.cat_id,
                    s.store_id,
                    s.state_id,
                    CAST(c.date AS DATE)                    AS date,
                    CAST(substr(s.d, 3) AS SMALLINT)        AS d_num,
                    CAST(s.sales AS SMALLINT)               AS sales,
                    CAST(p.sell_price AS FLOAT)             AS sell_price,
                    c.wm_yr_wk,
                    CAST(c.wday  AS TINYINT)                AS wday,
                    CAST(c.month AS TINYINT)                AS month,
                    CAST(c.year  AS SMALLINT)               AS year,
                    c.event_name_1,
                    c.event_type_1,
                    c.event_name_2,
                    c.event_type_2,
                    CAST(CASE s.state_id
                            WHEN 'CA' THEN c.snap_CA
                            WHEN 'TX' THEN c.snap_TX
                            ELSE c.snap_WI
                         END AS TINYINT)                    AS snap
                FROM store_long s
                JOIN calendar c
                  ON s.d = c.d
                JOIN prices p                               -- inner join: no price = not on the shelf yet
                  ON  p.store_id = s.store_id
                  AND p.item_id  = s.item_id
                  AND p.wm_yr_wk = c.wm_yr_wk
                ORDER BY s.id, date
            ) TO '{out_file}' (FORMAT parquet, COMPRESSION zstd)
        """)

        print(f"  {store}: done in {time.time() - t_store:,.0f}s")

    con.execute("DROP TABLE IF EXISTS store_long")

    # 3. Sanity checks across all store files.
    glob = f"{OUT_DIR}/*.parquet"
    rows, series, first_day, last_day, total_units = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT id), MIN(date), MAX(date), SUM(sales)
        FROM read_parquet('{glob}')
    """).fetchone()

    raw_units = con.execute(
        "SELECT SUM(COLUMNS('^d_')) FROM sales_wide"
    ).fetchone()
    raw_units = sum(v for v in raw_units if v is not None)

    size_mb = sum(f.stat().st_size for f in OUT_DIR.glob("*.parquet")) / 1e6
    print(f"\nWrote {OUT_DIR}/ ({size_mb:,.0f} MB total) in {time.time() - t0:,.0f}s")
    print(f"  rows:        {rows:,}")
    print(f"  series:      {series:,}   (expect 30,490)")
    print(f"  date range:  {first_day} -> {last_day}   (expect 2011-01-29 -> 2016-05-22)")
    print(f"  total units: {total_units:,}   (raw file: {raw_units:,}; "
          f"difference = units on days with no price: {raw_units - total_units:,})")


if __name__ == "__main__":
    main()
