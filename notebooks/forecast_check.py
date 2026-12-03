# %% [markdown]
# # Forecast check: history, forecast and actuals
#
# Visual check of the kept model (`ens_best` = ETS ev + recursive ev + weekly
# LightGBM, middle-out) at any origin and any level of the hierarchy.
#
# How to run in VS Code: open this file, click "Run Cell" above a `# %%` line
# (or Shift+Enter inside it). Charts open in the Interactive Window. Pick the
# project's `.venv` as the kernel the first time.
#
# Every backtest window lies inside the data, so actual sales are drawn for the
# forecast period too: the chart shows what the model said next to what happened.
# No prediction intervals yet: all models produce point forecasts (next step).

# %%
from datetime import date, timedelta
from pathlib import Path

import duckdb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path.cwd()
while not (ROOT / "pyproject.toml").exists():   # the Interactive Window starts in notebooks/
    ROOT = ROOT.parent
LONG = ROOT / "data/processed/m5_long/*.parquet"
FORECASTS = ROOT / "data/forecasts"

MODELS = {   # short name -> forecast file prefix
    "ens_best": "ens_etsev_recev_dir_mo",
    "snaive": "seasonal_naive_7d",
    "lgbm_weekly": "lgbm_weekly",
    "lgbm_recursive_ev": "lgbm_recursive_ev",
    "ets_ev": "ets_ev",
}
ORIGINS = {   # train end -> setup suffix of the forecast files
    "2015-01-04": "te20150104", "2015-03-01": "te20150301", "2015-04-26": "te20150426",
    "2015-06-21": "te20150621", "2015-08-16": "te20150816", "2015-11-08": "te20151108",
    "2015-12-06": "te20151206", "2016-01-31": "te20160131",                      # dev
    "2016-02-28": "te20160228", "2016-03-27": "te20160327", "2016-04-24": "kaggle",  # final
}
LEVELS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

con = duckdb.connect()
# id -> hierarchy, so forecasts (which only carry id and store) can be filtered by any level
con.execute(f"CREATE TABLE ids AS SELECT DISTINCT {', '.join(LEVELS)} FROM '{LONG}'")
con.execute(f"""CREATE TABLE cal AS
                SELECT DISTINCT date, event_name_1 FROM '{LONG}' WHERE event_name_1 IS NOT NULL""")


def _where(filters: dict, prefix: str = "") -> str:
    bad = set(filters) - set(LEVELS)
    assert not bad, f"unknown level {bad}; use {LEVELS}"
    return " AND ".join(f"{prefix}{k} = '{v}'" for k, v in filters.items()) or "TRUE"


def _forecast(model: str, origin: str, filters: dict):
    f = FORECASTS / f"{MODELS.get(model, model)}_{ORIGINS[origin]}.parquet"
    assert f.exists(), f"no forecast file {f.name}"
    return con.execute(f"""
        SELECT f.target_date AS date, SUM(f.forecast) AS forecast
        FROM '{f}' f JOIN ids i USING (id)
        WHERE {_where(filters, 'i.')}
        GROUP BY 1 ORDER BY 1""").df()


def _scores(actual, fc) -> str:
    m = actual.merge(fc, on="date")
    a, f = m.sales.sum(), m.forecast.sum()
    if a == 0:
        return f"forecast {f:,.0f} units, actual 0"
    return f"bias {100 * (f / a - 1):+.1f}%, WAPE {100 * (m.forecast - m.sales).abs().sum() / a:.0f}%"


def plot_forecast(origin: str = "2016-04-24", model: str = "ens_best", compare: str | None = None,
                  history_days: int = 112, ax=None, **filters):
    """History, forecast and actuals for one slice of the hierarchy.

    filters: any of id, item_id, dept_id, cat_id, store_id, state_id; none = all of Walmart.
    compare: a second model drawn as a thin dashed line (e.g. "snaive").
    """
    te = date.fromisoformat(origin)
    actual = con.execute(f"""
        SELECT date, SUM(sales)::DOUBLE AS sales FROM '{LONG}'
        WHERE {_where(filters)} AND date BETWEEN DATE '{te - timedelta(days=history_days - 1)}'
                                         AND DATE '{te + timedelta(days=28)}'
        GROUP BY 1 ORDER BY 1""").df()
    fc = _forecast(model, origin, filters)

    ax = ax or plt.subplots(figsize=(12, 4))[1]
    hist, after = actual[actual.date <= str(te)], actual[actual.date > str(te)]
    ax.plot(hist.date, hist.sales, color="0.35", lw=1, label="history")
    ax.plot(after.date, after.sales, color="k", lw=1.4, ls=":", label="actual (not seen by model)")
    ax.plot(fc.date, fc.forecast, color="C0", lw=2, label=f"{model}: {_scores(actual, fc)}")
    if compare:
        fc2 = _forecast(compare, origin, filters)
        ax.plot(fc2.date, fc2.forecast, color="C3", lw=1, ls="--", label=f"{compare}: {_scores(actual, fc2)}")
    ax.axvline(te, color="0.6", lw=0.8)
    ev = con.execute(f"""SELECT date, event_name_1 FROM cal
                         WHERE date BETWEEN DATE '{actual.date.min().date()}' AND DATE '{actual.date.max().date()}'""").df()
    for d, name in ev.itertuples(index=False):   # all events marked, only forecast-window ones named
        ax.axvline(d, color="C1", lw=0.6, alpha=0.5)
        if d.date() > te:
            ax.text(d, 1.0, name, rotation=90, va="top", ha="right", fontsize=7, color="C1",
                    transform=ax.get_xaxis_transform())
    ax.set_title(f"{' / '.join(filters.values()) or 'Total'}: origin {origin}", loc="left")
    ax.set_ylabel("units per day")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="lower left", fontsize=8)
    return ax


def plot_grid(by: str = "store_id", origin: str = "2016-04-24", model: str = "ens_best",
              compare: str | None = None, history_days: int = 56, **filters):
    """One small chart per value of `by` (e.g. every store, or every department in a store)."""
    values = [r[0] for r in con.execute(
        f"SELECT DISTINCT {by} FROM ids WHERE {_where(filters)} ORDER BY 1").fetchall()]
    rows = -(-len(values) // 2)
    fig, axes = plt.subplots(rows, 2, figsize=(14, 3 * rows), squeeze=False)
    for ax, v in zip(axes.flat, values):
        plot_forecast(origin, model, compare, history_days, ax=ax, **filters, **{by: v})
    for ax in axes.flat[len(values):]:
        ax.set_visible(False)
    fig.tight_layout()


# %% Total sales, Kaggle window, with sNaive for reference
plot_forecast("2016-04-24", compare="snaive")

# %% Every store
plot_grid("store_id", "2016-04-24")

# %% Departments in one store, Christmas window
plot_grid("dept_id", "2015-12-06", store_id="CA_3")

# %% One item-store series (the level the model is trained on: noisy, mostly small counts)
plot_forecast("2016-04-24", id="FOODS_3_090_CA_3_evaluation", compare="snaive")
