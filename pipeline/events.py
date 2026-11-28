"""Holiday / event helpers shared by the forecasting scripts.

Event windows: every calendar day gets up to two labels (event_name_1 or
event_name_2 in calendar.csv):
    event_ahead   the nearest event today or in the next 3 days, with its
                  offset, e.g. "Thanksgiving-1" (the day before), "Thanksgiving+0"
    event_behind  the nearest event 1-3 days ago, e.g. "Thanksgiving+1"
Each event keeps its own identity, so past Thanksgivings inform future
Thanksgivings and a big holiday does not spill onto a small one. Two labels
keep overlapping events apart: Good Friday 2016 is both "Easter-2" and
"Purim End+1", so it still gets Easter's pre-holiday effect. Days with no
event nearby are "none". The calendar includes the forecast period, so these
labels are known in advance (no leakage).

Event lifts (used by 04_ets.py --events): for each event x offset x store x
department, how much sales differ from a normal day:
    ratio = cell sales on the day / median of the same weekday 1-4 weeks
            before and after (the median ignores another holiday in the
            reference days)
    lift  = exp( sum(log ratio) / (n + SHRINK) )
(a day with two labels counts toward both), i.e. the geometric mean of past occurrences, shrunk toward 1 (no effect):
with n = 5 past occurrences and SHRINK = 2, 5/7 of the observed effect is
kept. Minor events whose ratios are noise around 1 end up with lifts near 1,
so they barely change anything. Only history up to the training end is used. A day with two labels gets
the product of the two lifts.
"""

import duckdb

CALENDAR = "data/raw/calendar.csv"
WINDOW = 3        # days before/after each event
SHRINK = 2        # pseudo-occurrences with no effect (shrinkage toward lift 1)
CLOSED_LIFT = 0.3 # below this the store is effectively closed (Christmas)


def ensure_event_window(con: duckdb.DuckDBPyConnection) -> None:
    """Temp tables:
    event_window_cal(date, event_ahead, event_behind)   labels, 'none' if no event nearby
    event_day(date, event, event_offset)                one row per (day, label), for lifts
    """
    con.execute(f"""
        CREATE TEMP TABLE IF NOT EXISTS event_day AS
        WITH ev AS (
            SELECT CAST(date AS DATE) AS event_date, event_name_1 AS event, 1 AS src
            FROM '{CALENDAR}' WHERE event_name_1 IS NOT NULL
            UNION ALL
            SELECT CAST(date AS DATE), event_name_2, 2
            FROM '{CALENDAR}' WHERE event_name_2 IS NOT NULL
        ),
        cand AS (
            SELECT CAST(c.date AS DATE) AS date, ev.event, ev.src,
                   CAST(CAST(c.date AS DATE) - ev.event_date AS INTEGER) AS event_offset
            FROM '{CALENDAR}' c
            JOIN ev ON CAST(c.date AS DATE) BETWEEN ev.event_date - {WINDOW}
                                                AND ev.event_date + {WINDOW}
        )
        -- nearest event on each side: ahead = offset -3..0, behind = offset 1..3
        SELECT date, event, event_offset FROM cand
        QUALIFY ROW_NUMBER() OVER (PARTITION BY date, event_offset > 0
                                   ORDER BY ABS(event_offset), src) = 1
    """)
    con.execute(f"""
        CREATE TEMP TABLE IF NOT EXISTS event_window_cal AS
        SELECT CAST(c.date AS DATE) AS date,
               COALESCE(MAX(e.event || CAST(e.event_offset AS VARCHAR)) FILTER (WHERE e.event_offset <= 0),
                        'none') AS event_ahead,
               COALESCE(MAX(e.event || '+' || CAST(e.event_offset AS VARCHAR)) FILTER (WHERE e.event_offset > 0),
                        'none') AS event_behind
        FROM '{CALENDAR}' c LEFT JOIN event_day e ON e.date = CAST(c.date AS DATE)
        GROUP BY 1
    """)


def create_event_lifts(con: duckdb.DuckDBPyConnection, sales_source: str, train_end) -> None:
    """Temp table event_lift(event, event_offset, store_id, dept_id, n, lift)
    from the sales in `sales_source` (a Parquet path or glob) up to train_end."""
    ensure_event_window(con)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE event_lift AS
        WITH cell AS (
            SELECT store_id, dept_id, date, SUM(sales)::DOUBLE AS s
            FROM '{sales_source}' WHERE date <= DATE '{train_end}'
            GROUP BY ALL
        ),
        ref AS (
            SELECT c.store_id, c.dept_id, c.date, ANY_VALUE(c.s) AS s, MEDIAN(r.s) AS ref
            FROM cell c
            JOIN cell r ON r.store_id = c.store_id AND r.dept_id = c.dept_id
                       AND r.date - c.date IN (-28, -21, -14, -7, 7, 14, 21, 28)
            WHERE c.date IN (SELECT date FROM event_day)
            GROUP BY c.store_id, c.dept_id, c.date
        ),
        ratio AS (
            SELECT e.event, e.event_offset, f.store_id, f.dept_id,
                   LN(LEAST(GREATEST(f.s / f.ref, 0.01), 10)) AS lr
            FROM ref f JOIN event_day e USING (date)
            WHERE f.ref > 0
        )
        SELECT event, event_offset, store_id, dept_id, COUNT(*) AS n,
               EXP(SUM(lr) / (COUNT(*) + {SHRINK})) AS lift
        FROM ratio GROUP BY ALL
    """)
