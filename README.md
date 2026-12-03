# Retail demand forecasting on Walmart M5

Daily unit-sales forecasts, 28 days ahead, for 30,490 item × store series (3,049 products in 10 Walmart stores across California, Texas and Wisconsin), using the [Kaggle M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) data.

The emphasis is on **evaluation discipline**: models are compared on a fixed set of backtest origins with a decision rule written down before the results existed, so that the reported accuracy is not the product of trying many things on the same few weeks.

## Results

Metric: the official M5 score, WRMSSE averaged over all 12 aggregation levels (total → state → store → category → department → … → item × store); lower is better. Every table also shows how much better than seasonal-naive (same weekday last week) each model is, and the M5 winner as a reference.

**Final windows** (three 2016 windows, report only; 04-24 is the Kaggle validation window and comparable to the leaderboard):

| Model | 2016-02-28 | 2016-03-27 | 2016-04-24 (Kaggle) | Mean | % better than sNaive |
|---|---|---|---|---|---|
| Seasonal naive | 0.889 | 0.923 | 0.870 | 0.894 | — |
| ETS + holiday adjustment | 0.708 | 0.690 | 0.709 | 0.702 | 21% |
| LightGBM, direct (weekly horizons) | 0.640 | 0.525 | 0.665 | 0.610 | 32% |
| **Ensemble: ETS + recursive + direct LightGBM, middle-out** | **0.628** | **0.546** | **0.532** | **0.569** | **36%** |
| M5 winner (competition's final 28 days) | | | 0.520 | | 39% |

**Development backtest** (8 origins through 2015, used for every model decision):

| Model | Mean WRMSSE | SD across origins | % better than sNaive |
|---|---|---|---|
| Seasonal naive | 1.001 | 0.212 | — |
| ETS + holiday adjustment | 0.701 | 0.098 | 29% |
| LightGBM, recursive + holidays | 0.811 | 0.060 | 16% |
| LightGBM, direct (weekly horizons) | 0.614 | 0.076 | 38% |
| **Ensemble (kept)** | 0.621 | **0.036** | 36% |
| Challenger ensemble (rejected) | 0.611 | 0.077 | 38% |
| M5 winner (competition period) | 0.520 | | 39% |

The winner's 0.520 was scored on a different 28-day window, so that comparison is indicative only.

## Approach

**Data preparation** ([pipeline/01_build_long_table.py](pipeline/01_build_long_table.py)). The wide sales file is reshaped to one row per item × store × day (~47M rows) with DuckDB, one store at a time, into compact zstd Parquet. Days before an item first has a price are dropped: those zeros mean "not on the shelf yet", not "no demand". All 12.3M dropped rows have zero sales, which supports the rule.

**Baselines.** Seasonal naive, and AutoETS per series ([statsforecast](https://github.com/Nixtla/statsforecast)).

**LightGBM, one global model per store** (Tweedie loss, for intermittent counts):
- *Direct:* four models, one per forecast week, each using only lags at least as old as its horizon. No feedback loop, so no error accumulation.
- *Recursive:* one next-day model fed its own forecasts for 28 steps. It uses the freshest data but accumulates bias.

**Holidays** ([pipeline/events.py](pipeline/events.py)). Each day is labelled with the nearest event and its offset (e.g. `Thanksgiving-1`, `Easter+2`), so every holiday keeps its own pattern. LightGBM gets the labels as features. ETS uses *clean, forecast, adjust*: holiday effects are divided out of history, ETS is fitted on the cleaned series, and the future is multiplied back by shrunken per-event lifts.

**Ensemble with middle-out reconciliation** ([pipeline/06_ensemble.py](pipeline/06_ensemble.py)). Item forecasts are averaged, then rescaled within each store × department × day to the LightGBM totals. The aggregate levels (1–9 of the 12) come from the models that are best at totals; the item mix comes from the average.

## Evaluation protocol

After about 15 variants had been tried on the same 2016 windows, a third window showed that single-window results were misleading: the "best" ensemble looked level with the M5 winner on one window and was well behind on the next. So the protocol ([pipeline/10_backtest.py](pipeline/10_backtest.py), [docs section 7](docs/data_dictionary.md#7-evaluation-protocol-pipeline10_backtestpy)) was fixed *before* any new result:

- **8 dev origins** through 2015, in non-overlapping 28-day windows that cover the year's main events (Super Bowl, Easter, July 4, back to school, Thanksgiving, Christmas). All decisions are made here.
- **3 final windows** in 2016, frozen: reported once, never used to choose.
- **Decision rule:** a challenger replaces the incumbent only if it is better on **at least 6 of 8** origins **and** the mean paired difference has **t ≤ −2**, **and** that mean gain is at least **0.005** (about 1% of the score). Paired differences remove each window's shared difficulty; a consistent sign and a size beyond the noise guard against one lucky window, and the minimum gain (added after the ETS result below) keeps out differences that are real but too small to matter. A simpler or cheaper model may replace the incumbent if it is not worse by more than 0.005.

The rule was then used. The challenger had the better mean (0.611 vs 0.621) but won only 4 of 8 origins, with t = −0.49, so the incumbent was kept. That incumbent varies half as much between windows, which matters more for planning than a 0.01 average that is half a standard error.

## Findings, including what did not work

- **Black Friday is a dip, not a peak, for this assortment.** M5 covers Foods, Household and Hobbies. Store sales on Black Friday are 23–32% *below* a normal Friday in every year (2012–2015); the stock-up happens on the Wednesday before (+20–28%). Cyber Monday shows no consistent effect, so it is left unlabelled.
- **Holiday handling helps ETS and recursive LightGBM, but not direct LightGBM.** Direct LightGBM already sees the raw event name and weekday; ~100 rare event × offset labels gave it room to fit noise.
- **A plain 50/50 average of ETS and LightGBM is worse than LightGBM alone.** ETS is weak at the aggregate levels, and the 12-level score punishes that. Middle-out reconciliation fixes it.
- **A weekday-profile lift for ETS looked like a gain on three windows and was flat over eight.** It was worst in the Christmas window, where last year's weekly pattern stops applying. This is the selection effect that motivated the protocol.
- **Cross-store and intermittency features** (item sales in other stores, days since last sale, share of zero days): better on one window, worse on another, not adopted. Item-level scores sit at about 0.82–0.83 for every model tried, which looks like the noise floor of daily item sales. The differences between models come from bias and level at the aggregate levels.
- **ETS in the ensemble is statistically real but practically negligible.** Removing it changes the score by 0.001 (better with ETS on 6 of 8 origins, t = −2.3). Middle-out fixes the totals to LightGBM, so ETS only improves how each store × department total is split across items. This passed the original rule, which led to adding a minimum effect size (0.005) to the protocol. In production, the two-model ensemble would be the better trade for about an hour less compute per run.
- **The recursive model over-forecasts total units, typically by 3–12%**, and the bias grows once it starts feeding on its own forecasts (likely cause: it was trained on integer lags but is fed fractional expected values). It is the weakest model alone and still useful in the ensemble, because its bad windows differ from the direct model's. Fixing that bias is the clearest next lever.

Full detail, including every intermediate result: [docs/data_dictionary.md](docs/data_dictionary.md).

## Design choices worth noting

- **Kaggle-consistent scoring.** [pipeline/03_evaluate.py](pipeline/03_evaluate.py) implements the 12-level WRMSSE and was checked against an independent pandas/NumPy implementation (exact match for seasonal naive at 0.870).
- **DuckDB, one store at a time.** A single sort of ~59M rows ran out of memory at a 12 GB cap. Per-store processing keeps every step small, and stores are a natural partition for training as well.
- **Resumable runs.** The backtest skips forecast files that already exist and are complete, so a 30-hour run on a laptop survives sleep and shutdowns.
- **New items at early origins** are expected rather than treated as errors: lag checks cover established items only, and series with under 14 days of history get a mean forecast instead of ETS.

## How to run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The data is not included; download it from Kaggle after accepting the competition rules.

```bash
uv sync
uv run kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip data/raw/m5-forecasting-accuracy.zip -d data/raw

uv run python pipeline/01_build_long_table.py                       # long table, ~1 min
uv run python pipeline/10_backtest.py run --set final --models ens_best   # builds all inputs, then scores
uv run python pipeline/10_backtest.py report --set final
```

Single models can also be run directly, e.g. `uv run python pipeline/05_lightgbm.py --weekly --train-end 2016-04-24`. The full 8-origin dev backtest takes about 30 hours on a laptop (23 GB RAM, CPU only); LightGBM is most of that.

## Repository layout

```
pipeline/   numbered scripts: 01 build data, 02 seasonal naive, 03 evaluate, 04 ETS,
            05 direct LightGBM, 06 ensemble, 07 model selection, 08 recursive LightGBM,
            09 ETS weekday lift, 10 backtest protocol; events.py holiday helpers
docs/       data_dictionary.md: data, every experiment and result, design decisions, protocol
data/       raw, processed, forecasts, metrics (not in the repo)
```

## Next steps

- Fix the recursive model's upward bias.
- Calibrated prediction intervals (the M5 Uncertainty track's quantiles).
- Explainability, and price / promotion what-if scenarios.
- A scheduled pipeline (DuckDB + Airflow) with an AI-written weekly summary whose numbers are checked automatically. It would run the two-model ensemble (recursive + direct LightGBM) without ETS: under the "not worse by more than 0.005" rule it matches the reported model and saves about an hour of compute per run.

## Note on tooling

This project was built with Claude Code as a pair programmer. [CLAUDE.md](CLAUDE.md) holds the project instructions it works from. The modelling decisions, the evaluation protocol and the reading of results are mine.
