# M5 Data Dictionary

Source: [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Kaggle, 2020). Walmart unit sales for 3,049 products across 10 stores in 3 US states, daily from 2011-01-29 to 2016-05-22.

Raw files live in `data/raw/` and are not committed (Kaggle's rules don't allow redistributing them). See the README for the download command.

> Row counts marked "≈" are from the competition documentation. The pipeline's sanity checks confirm the exact numbers.

---

## 1. The product and store hierarchy

| Level | Values | Count |
|---|---|---|
| State (`state_id`) | CA, TX, WI | 3 |
| Store (`store_id`) | CA_1–CA_4, TX_1–TX_3, WI_1–WI_3 | 10 |
| Category (`cat_id`) | FOODS, HOBBIES, HOUSEHOLD | 3 |
| Department (`dept_id`) | FOODS_1–3, HOBBIES_1–2, HOUSEHOLD_1–2 | 7 |
| Item (`item_id`) | e.g. `HOBBIES_1_001` | 3,049 |
| Item × store (`id`) | e.g. `HOBBIES_1_001_CA_1_evaluation` | 30,490 |

Item IDs encode their department: `FOODS_3_090` is item 090 in department FOODS_3. The bottom-level series is one item at one store. Summing up through store, state, department and category gives the 12 aggregation levels (42,840 series in total) that the competition was scored on.

---

## 2. Raw files

### `sales_train_evaluation.csv` (core table, used)
Wide format: one row per item × store, one column per day.

| Column | Type | Description |
|---|---|---|
| `id` | string | `item_id` + `store_id` + `_evaluation`. Unique per row. |
| `item_id` | string | Product |
| `dept_id` | string | Department |
| `cat_id` | string | Category |
| `store_id` | string | Store |
| `state_id` | string | State |
| `d_1` … `d_1941` | integer | Units sold that day (d_1 = 2011-01-29, d_1941 = 2016-05-22) |

Rows: 30,490. Columns: 1,947.

### `sales_train_validation.csv` (not used)
Same layout, but stops at `d_1913` and the IDs end in `_validation`. Kaggle released it first, during the competition. It's a subset of the evaluation file, so the pipeline ignores it.

### `calendar.csv` (used)
One row per day, including the 28 days after the sales history ends (the competition's forecast horizon).

| Column | Type | Description |
|---|---|---|
| `date` | date | Calendar date |
| `wm_yr_wk` | integer | Walmart week ID. **Join key to prices.** |
| `weekday` | string | Saturday … Friday |
| `wday` | integer | 1 = Saturday … 7 = Friday (Walmart weeks start on Saturday) |
| `month`, `year` | integer | |
| `d` | string | Day code `d_1` … `d_1969`. **Join key to sales.** |
| `event_name_1`, `event_type_1` | string | Holiday or event on that day, if any. Types: Sporting, Cultural, National, Religious |
| `event_name_2`, `event_type_2` | string | A second event on the same day (rare) |
| `snap_CA`, `snap_TX`, `snap_WI` | 0/1 | Whether SNAP (food-assistance) purchases were allowed that day in that state |

Rows: ≈1,969 (2011-01-29 to 2016-06-19).

### `sell_prices.csv` (used)
| Column | Type | Description |
|---|---|---|
| `store_id` | string | Store |
| `item_id` | string | Product |
| `wm_yr_wk` | integer | Walmart week |
| `sell_price` | float | Price in USD, averaged over that week |

Rows: ≈6.8M. Expected grain: one row per store × item × week. **If an item has no row for a week, it wasn't on sale that week.**

### `sample_submission.csv` (not used)
Kaggle's upload format (`id`, `F1`…`F28`). This project evaluates with its own rolling-origin backtests instead.

---

## 3. How the files join

```
sales (item_id, store_id, d) ──d──► calendar (d, date, wm_yr_wk, …)
          │                                     │
          └───── item_id + store_id + wm_yr_wk ──┴──► sell_prices
```

1. **Sales → calendar on `d`.** After unpivoting, each sales row carries a day code that matches exactly one calendar row.
2. **Sales → prices on `store_id` + `item_id` + `wm_yr_wk`.** Prices are weekly, so the calendar is the bridge: it maps each day to its Walmart week.

**Key checks before trusting a join:**
- `calendar.d` is unique.
- `sell_prices` is unique on (`store_id`, `item_id`, `wm_yr_wk`); otherwise the join duplicates sales rows.
- After the join: 30,490 distinct series, and total units unchanged apart from the rows deliberately dropped (see 5.1).

---

## 4. Processed table: `data/processed/m5_long/<store_id>.parquet`

Built by `pipeline/01_build_long_table.py`. One row per item × store × day, from the day the item first has a price. One file per store (10 files); read them as one table with `read_parquet('data/processed/m5_long/*.parquet')`.

Checked output (last build): 46,881,677 rows, 30,490 series, 2011-01-29 → 2016-05-22, 48 MB on disk. No duplicate (`id`, `d_num`) rows. Total units 66,927,173, the same as the raw file, so every dropped row had zero sales.

| Column | Type | Description |
|---|---|---|
| `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` | string | Hierarchy (as above) |
| `date` | DATE | Calendar date |
| `d_num` | SMALLINT | Day number 1–1941 (handy for time-based splits) |
| `sales` | SMALLINT | Units sold (the forecast target) |
| `sell_price` | FLOAT | That week's price |
| `wm_yr_wk` | INTEGER | Walmart week |
| `wday`, `month` | TINYINT | Calendar parts |
| `year` | SMALLINT | |
| `event_name_1/2`, `event_type_1/2` | string | Events (null if none) |
| `snap` | TINYINT | SNAP flag **for the row's own state** |

Within each file, sorted by `id`, `date`. Compressed with zstd.

### 4.1 Forecasts: `data/forecasts/seasonal_naive_<S>d_<setup>.parquet`

Built by `pipeline/02_seasonal_naive.py`, scored by `pipeline/03_evaluate.py`. Both setups target 2016-04-25 → 2016-05-22, the last four weeks of the data (the M5 validation period), so every forecast has an actual. Only days where the item has a price are scored; in this window, every series was on the shelf on every target day.

- `setup = kaggle`: one origin, trained through 2016-04-24, horizons 1–28 days. This is the M5 validation setup; use it for leaderboard-comparable scores.
- `setup = rolling`: 28 origins, one target day each, always 28 days ahead. Origin *k* trains through 2016-03-28 + *k* days.
- `setup = te20160327`: the Kaggle setup moved back 28 days (trained through 2016-03-27, scores 2016-03-28 → 04-24), matching the `--train-end 2016-03-27` runs of the other models. sNaive WRMSSE 0.923 (vs 0.870 on the Kaggle window).
- `S` is the season length in days. `7d`: latest same weekday no later than the train end (Kaggle setup: last week repeated, M5's "sNaive"; rolling: the train-end day). `364d`: same weekday 52 weeks before the target, which is the same under both setups. The yearly files have a NULL forecast for 10,825 item-days (1.3%) whose items had no history a year before the target day.

| Column | Type | Description |
|---|---|---|
| `train_end` | DATE | Last day of training data for this origin |
| `target_date` | DATE | Day being forecast |
| `lead_days` | TINYINT | `target_date − train_end` (1–28 Kaggle, 28 rolling) |
| `id`, `store_id` | string | Series |
| `forecast` | SMALLINT | Sales on the latest same-weekday day ≤ `train_end` |
| `source_date` | DATE | The day the forecast value was copied from |

853,720 rows per file (28 × 30,490). In the last build the fallback to earlier weeks was never needed.

### 4.1b Forecasts: `data/forecasts/ets_kaggle.parquet`

Built by `pipeline/04_ets.py`. Kaggle setup (train through 2016-04-24, horizons 1–28). statsforecast `AutoETS(season_length=7)` fitted per item-store series on its full history; the model (error/trend/season type) is chosen per series by AICc. Same columns as the seasonal-naive files plus `ets_model` (e.g. `ETS(A,N,A)`). `forecast` is DOUBLE and clipped at 0. With `--train-days N` the file is `ets_<N>d_kaggle.parquet`.

- Series with no sales in the training window are constant; AutoETS fits a flat level (`ETS(A,N,N)`) to them without a model search.
- Aggregate M5 levels are scored bottom-up (sums of these item-store forecasts).

### 4.1c Forecasts: `data/forecasts/lgbm_kaggle.parquet`

Built by `pipeline/05_lightgbm.py`. Kaggle setup. One LightGBM model per store (tweedie objective), trained on all items of the store, training rows 2013-04-25 → 2016-04-24. Direct (non-recursive): every sales feature is at least 28 days old, so one model covers horizons 1–28. Sales after 2016-04-24 are blanked before features are built (leakage guard). Number of trees chosen by early stopping on 2016-03-28 → 2016-04-24, then refit on all training rows. Columns: `train_end`, `target_date`, `lead_days`, `id`, `store_id`, `forecast` (DOUBLE, always positive).

Also written: `data/models/lgbm_<store>.txt` (trained models) and `data/metrics/lgbm_feature_importance.parquet` (`store_id`, `model`, `feature`, `gain`). The feature list and parameters are in the script's docstring. Sales features are named relative to the model's minimum lag L (`lag_0w` = L days back, `lag_1w` = L + 7, …; rolling windows end L days back). The first `lgbm_kaggle` run used absolute names (`lag_28` … `lag_56`); the features themselves are identical.

**Weekly mode** (`--weekly`) → `lgbm_weekly_kaggle.parquet`: four models per store, one per forecast week. The week-*k* model uses minimum lag 7*k* and forecasts horizons 7*k*−6 … 7*k*, so week 1 can use sales up to 7 days back. Models are saved as `lgbm_weekly_<store>_w<k>.txt`.

### 4.1d Forecasts: ensembles (`data/forecasts/ens_*.parquet`)

Built by `pipeline/06_ensemble.py` from other forecast files. Same columns as the inputs.

- `ens_ets_lgbm_kaggle`: equal-weight average of ETS and LightGBM. WRMSSE 0.693, worse than LightGBM alone: better at item levels, but ETS drags down every aggregate level.
- `ens_ets_lgbm_mo_kaggle`: the same average, reconciled middle-out. Within each store × department × day the item forecasts are rescaled to sum to LightGBM's total. M5 levels 1–9 are sums of store × department cells, so they equal LightGBM exactly, while levels 10–12 get the averaged item mix. WRMSSE 0.668 (best so far).
- `ens_ets_lgbmw_mo_kaggle`: the same, with weekly LightGBM (`lgbm_weekly_kaggle`, 0.665) instead of the single model. WRMSSE **0.661** (best so far).
- Weights are not tuned on the scoring window.
- Second-window check (origin 2016-03-27, scoring 2016-03-28 → 04-24, files `*_te20160327`): weekly LightGBM 0.525, plain 50/50 average 0.587, middle-out 0.525. The plain average failing is confirmed; middle-out never loses to LightGBM (levels 1–9 are LightGBM's by construction), but its item-level gain varies by window (0.822 vs 0.832 on the test window, 0.826 vs 0.826 on the earlier one).

### 4.1e Forecasts: model selection (`data/forecasts/sel_*.parquet`)

Built by `pipeline/07_select.py`: choose between ETS and weekly LightGBM per series using their accuracy on the previous window (2016-03-28 → 04-24, from `--train-end 2016-03-27` runs), then apply the choice to the test window. `data/metrics/sel_*_choice.parquet` holds each series' previous-window MSE and weight.

| Rule | Plain | Middle-out to weekly LightGBM |
|---|---|---|
| `series` (lower MSE per item-store) | 0.676 | 0.664 |
| `cell` (lower weighted RMSSE per store × dept) | 0.671 | 0.665 |
| `inverse_mse` (weights ∝ 1/MSE per item-store) | 0.693 | 0.661 |
| reference: 50/50 average | 0.693 | 0.661 |

Selection never beats the fixed 50/50 average. Reason: the previous window's winner wins again on the test window for only 50.4% of series (a coin flip, at every volume level); where one model won by 30%+ in the previous window, it wins again only 39.8% of the time (a lucky window does not repeat). Per-series past accuracy carries no usable information here, which matches the forecasting literature (combination beats selection when the selection data are noisy).

### 4.1f Forecasts: recursive LightGBM (`data/forecasts/lgbm_recursive_*.parquet`)

Built by `pipeline/08_lightgbm_recursive.py`: one model per store with sales features from 1 day back, trained on real sales; forecasting loops over the 28 days and writes each day's forecasts into the history before forecasting the next. Same features, parameters and training rows as `05_lightgbm.py` (shared `build_features`).

| 12-level WRMSSE | Test window (origin 04-24) | Earlier window (origin 03-27) | Mean |
|---|---|---|---|
| Direct weekly LightGBM | 0.665 | 0.525 | 0.595 |
| Recursive LightGBM | 0.548 | 0.795 | 0.672 |
| Recursive + direct weekly, 50/50 | 0.538 | 0.586 | 0.562 |
| ETS + recursive + direct, middle-out to rec+dir | 0.536 | 0.586 | 0.561 |

The recursive model over-forecasts in both windows (+3% and +10% on total units), and the bias jumps between day 1 (no forecasts in the history yet) and days 2–3 in both windows (−2.9% → +5–8%; +4.6% → +11–18%), so the feedback itself adds upward bias. Likely cause: the model was trained on integer lags (mostly 0) but is fed fractional expected values (e.g. 0.4), which a tree can treat like a sale. On the earlier window the origin is Easter Sunday, so the most recent history was also unusual. Lesson: a single-window result can be badly misleading; the recursive + direct combination is the most robust across both windows.

### 4.1g Holidays: event windows (`pipeline/events.py`, `--events`)

Every calendar day gets two labels: `event_ahead` (nearest event today or in the next 3 days, e.g. `Thanksgiving-1`) and `event_behind` (nearest event 1–3 days ago, e.g. `Easter+1`); `none` otherwise. Each event keeps its own identity, so past Mother's Days inform future Mother's Days and a big holiday does not spill onto a small one. Two labels keep overlapping events apart (Good Friday 2016 is both `Easter-2` and `Purim End+1`). The calendar covers the forecast period, so the labels are known in advance.

- LightGBM (`05 --events`, `08 --events`): `event_ahead` and `event_behind` replace `event_name_1` / `event_type_1` as categorical features. Outputs `lgbm_weekly_ev_*`, `lgbm_recursive_ev_*`.
- ETS (`04 --events`, output `ets_ev_*`): clean, forecast, adjust. Lift per event × day offset × store × department = geometric mean over past occurrences of (cell sales ÷ median of the same weekday 1–4 weeks around), shrunk toward 1 with 2 pseudo-occurrences. History is divided by the lift (Christmas closures, lift < 0.3, replaced by the item's same-weekday average), ETS is fitted on the cleaned history, and future event days are multiplied by the lift (product of both labels' lifts).
- Example lifts (CA_1, mean over departments): Thanksgiving −1 day 1.07, day 0 0.64, +1 0.85; Easter −3..−1 ≈ 1.12, day 0 0.84; Mother's Day day 0 0.88; Purim End ≈ 1.0 throughout.
- Results (12-level WRMSSE; % better than sNaive, which scores 0.870 on the test window and 0.923 on the earlier window). The M5 winner scored 0.520 on the competition period, 39% better than sNaive there:

  | Model | Test (train end 04-24) | Earlier (train end 03-27) |
  |---|---|---|
  | ETS → ETS + holidays | 0.757 → **0.709** (13% → 19%) | 0.712 → **0.690** (23% → 25%) |
  | Weekly LightGBM → + holidays | **0.665** → 0.678 (24% → 22%) | **0.525** → 0.542 (43% → 41%) |
  | Recursive LightGBM → + holidays | **0.548** → 0.553 (37% → 36%) | 0.795 → **0.682** (14% → 26%) |
  | Recursive + weekly, 50/50 → recursive + holidays | 0.538 → **0.535** | 0.586 → **0.546** |
  | ETS + rec + dir, middle-out → all with holidays except weekly | 0.536 → **0.532** (38% → 39%) | 0.586 → **0.546** (37% → 41%) |

- Reading:
  - ETS improves on both windows. It has no calendar inputs, so removing holiday effects before fitting gives it a cleaner level and seasonality.
  - Direct (weekly) LightGBM gets worse on both windows. It already has `event_name_1`, weekday and SNAP, and the ~100 rare labels (about 5 past examples each) give it room to fit noise.
  - Recursive LightGBM is unchanged on the test window but much better on the earlier window. That window's origin is Easter Sunday: without event labels the model reads the holiday-distorted last days as normal, and the feedback loop carries the error through all 28 days. Over-forecast of daily totals falls from 11.2% to 8.2%.
- Best ensemble: `ens_etsev_recev_dir_mo_*` = ETS + holidays, recursive + holidays and weekly LightGBM without holidays, equal weights, middle-out to the recursive + weekly average. Scores 0.532 / 0.546, 39% / 41% better than sNaive, level with the M5 winner's 39%.
  - *Caveat:* the holiday/no-holiday choice for each model was made after seeing both windows, so this ensemble's scores are slightly optimistic. A clean test needs a third, untouched window (4.1i).

### 4.1h ETS weekday lift (`pipeline/09_weekday_lift.py`)

AutoETS fits about 39% of series (mostly sparse items) without a weekly pattern (ETS(·,·,N)), so they get the same forecast every weekday. The script multiplies those forecasts by the store × department weekday profile: mean sales per weekday ÷ mean over all weekdays, over the 52 weeks up to the train end, leaving out days within 3 days of an event. The profile averages 1, so weekly totals are unchanged (checked: −0.01 to −0.03%). It is post-processing on the ETS output, with no refit. Output `ets_ev_wd_<setup>`.

- ETS + holidays → + weekday lift: 0.709 → 0.684 (test), 0.690 → 0.657 (earlier), 0.708 → 0.690 (third). The gain is mostly at the aggregate levels; item level improves by under 0.005.
- Inside the middle-out ensemble it changes nothing (0.532 / 0.546): levels 1–9 come from LightGBM, which already has the weekday shape.
- **Not confirmed on the dev backtest (7.1):** over the 8 dev origins it is level with ETS + holidays (0.704 vs 0.701), and worse in the Christmas window. The gain above came from looking at too few windows.

### 4.1i Third window (holdout): train through 2016-02-28, score 2016-02-29 → 03-27

No modelling decision used this window. The ensemble recipes are the ones fixed on the first two windows. Setup `te20160228` (sNaive 0.889).

| Model | Test (04-24) | Earlier (03-27) | Third (02-28) | Mean % better than sNaive |
|---|---|---|---|---|
| sNaive | 0.870 | 0.923 | 0.889 | — |
| ETS | 0.757 | 0.712 | 0.734 | 18% |
| ETS + holidays + weekday lift | 0.684 | 0.657 | 0.690 | 24% |
| Weekly LightGBM | 0.665 | 0.525 | 0.640 | 32% |
| Recursive LightGBM | 0.548 | 0.795 | 0.794 | 21% |
| Recursive + holidays | 0.553 | 0.682 | 0.781 | 25% |
| ETS ev wd + weekly, middle-out | 0.661 | 0.525 | 0.636 | 32% |
| ETS + rec + weekly, middle-out (old best) | 0.536 | 0.586 | 0.650 | 34% |
| ETS ev + rec ev + weekly, middle-out (new best) | **0.532** | **0.546** | **0.628** | **36%** |
| M5 winner (competition period) | 0.520 | | | 39% |

- The holiday choices hold on the holdout: ETS + holidays (0.734 → 0.708) and recursive + holidays (0.794 → 0.781) both improve, and the new best ensemble beats the old one (0.628 vs 0.650).
- The headline changes: the best ensemble is 39% / 41% / 29% better than sNaive on the three windows, 36% on average, against the winner's 39%. "Level with the winner" came from one window; averaged over three, it is about 3 points behind.
- Recursive LightGBM is the unstable part: best single model on the test window (0.548), poor on the other two (0.79), with daily totals over-forecast by about 10%. Its ensemble share helps on average (36% vs 32% without it) but adds window-to-window variance. Fixing its upward bias is the main remaining lever.

### 4.1j Cross-store and intermittency features (`05 --extra`): no consistent gain

Six extra features: the item's mean sales per stocking store across all stores and within the state (7 and 28 days), days since the last sale, and the share of zero days in 28. All are at least the minimum lag old. Output `lgbm_weekly_x_*`.

| Model | Test | Earlier |
|---|---|---|
| Weekly LightGBM → + extra | 0.665 → 0.658 | 0.525 → 0.534 |
| Best ensemble → with weekly + extra | 0.532 → 0.532 | 0.546 → 0.550 |

- Better on one window and worse on the other, so not adopted. The third window was not run, because a mixed result on the first two would not justify it.
- Each new feature gets about 1–1.5% of the gain. `rmean_28` alone gets about 69%. With `item_id` and 3 years of the item's own history, the other stores add little that the model does not already have.
- The extra model wins more individual series (28–31% vs 25–26% in a head-to-head), but item-level WRMSSE barely moves (0.832 → 0.831). Level 10–12 scores sit at about 0.82–0.83 for every model tried. That is close to the noise floor of daily item sales, so the differences between models come from the aggregate levels 1–9, which are driven by bias and level, not by item detail.

### 4.2 Metrics: `data/metrics/series_metrics.parquet`

Written by `pipeline/03_evaluate.py`, overwritten on each run. One row per (`model`, `id`) for the forecast files passed in, computed over the target days that all those models share (and where the item was on the shelf). Columns: `model`, `id`, `cat_id`, `store_id`, `n_days`, `actual` and `forecast` (sums over the window), `bias_pct`, `wape_pct` (both NULL when the series sold nothing in the window), `mae`, `rmse`, `rmsse`, `weight`, `scale`. Summaries average these with equal weight per series, except WRMSSE.

- `scale`: mean squared day-to-day change in sales from the series' first non-zero sale to the day before the first target day (2016-04-24 for the default backtest). `rmsse = rmse / sqrt(scale)`.
- `weight`: the series' share of dollar sales (units × price) over the 28 days up to that same day, across all 30,490 series. WRMSSE = Σ weight × RMSSE / Σ weight over the series being summarised (renormalised, because series without a common forecast are excluded).
- With the default backtest these match the M5 validation-phase scales and weights; checked against a direct calculation from the raw wide CSV on a sample of series (exact match). WRMSSE in this file is the item-store level (M5 level 12).

### 4.3 Metrics: `data/metrics/level_metrics.parquet`

Written by `pipeline/03_evaluate.py`, overwritten on each run. One row per (`model`, `level`) with `name`, `n_series` and `wrmsse`, for the 12 M5 aggregation levels (total, state, store, category, department, state × category, state × department, store × category, store × department, item, item × state, item × store; 42,840 series). The headline metric is the mean of the 12 level WRMSSEs, the Kaggle M5 score. Each aggregate series has its own scale (from its own aggregated history) and weight (dollar share within its level).

Checked against an independent pandas/NumPy implementation from the raw CSVs: weekly sNaive in the Kaggle setup scores 0.870 on both, matching on every level. The score is leaderboard-comparable only with the Kaggle setup and complete coverage (the script reports coverage).

---

## 5. Design decisions

### 5.1 Pre-launch zeros are dropped
In the raw file, an item shows 0 sales on every day before it goes on sale. Those zeros mean "not on the shelf," not "no demand." Keeping them would:
- pull forecasts toward zero for newly launched items,
- make the data look much sparser (more intermittent) than it really is,
- distort error metrics that scale by historical demand (e.g. RMSSE).

Rule: a day is kept only if the item has a price that week (inner join to `sell_prices`). Zeros **after** launch are kept, since they are real (if noisy) demand observations.

*Caveat:* a gap in prices in the middle of an item's history (temporarily delisted) is dropped by the same rule. *Checked:* through 2016-04-24 there are no such gaps. Once an item has a price, it has one every week, so each series in the long table is a continuous daily run from its first priced day.

### 5.2 One SNAP column instead of three
Each state has its own SNAP days, and only the row's own state matters. Collapsing `snap_CA/TX/WI` into one `snap` column avoids giving the model two irrelevant columns per row.

### 5.3 Compact types and Parquet
Daily sales fit in 2 bytes (`SMALLINT`) and flags in 1 byte (`TINYINT`). With columnar Parquet and zstd compression, the long table is far smaller than the raw CSVs and loads much faster.

### 5.4 DuckDB for the reshape
Unpivoting to about 59M rows in pandas would need the whole table in memory. DuckDB streams it and writes Parquet directly, with memory capped at 12 GB.

### 5.5 One store at a time, one file per store
A single sort of the full ~59M-row long table ran out of memory at the 12 GB cap. Processing one store at a time (~6M rows before the price filter) keeps each sort small; the full build takes about a minute. DuckDB spills to `data/tmp/` if a step still exceeds the cap. Stores are also a natural partition for later work: backtests and model training can read or run one store at a time.

### 5.6 Pre-launch filter removes ~21% of rows, 0 units
The full grid has 30,490 × 1,941 = 59,181,090 item-days; the price filter keeps 46,881,677. All 12.3M dropped rows have zero sales, which supports the rule in 5.1: before an item has a price, its zeros carry no demand information.

---

## 6. Known quirks to watch

- **Weeks start on Saturday.** `wday = 1` is Saturday, not Monday. Watch for this when aggregating to weeks.
- **Christmas Day:** stores are closed, so sales are near zero every year. Treat it as a known holiday, not an anomaly.
- **Heavy intermittency:** many item-store series are mostly zeros even after launch, especially in HOBBIES and HOUSEHOLD. This affects metric choice and model design.
- **Prices are weekly averages,** so a mid-week price change shows up as an in-between price.

---

## 7. Evaluation protocol (`pipeline/10_backtest.py`)

Written on 2026-11-30, before any dev-origin result existed. Changing it later requires a note here saying when and why.

**Why.** By this point about 15 variants had been tried on the same two 2016 windows, and a third (holdout) window showed that a single-window result can be misleading: the best ensemble looked level with the M5 winner on one window but was 29% better than sNaive on the next. Choosing many times on the same windows overfits to them. Differences of 0.005–0.01 are also well below the window-to-window spread of about 0.05–0.1.

**Origin sets.** Each origin trains through a Sunday and forecasts the next 28 days.

| Set | Train ends | Use |
|---|---|---|
| `dev` | 2015-01-04, 2015-03-01, 2015-04-26, 2015-06-21, 2015-08-16, 2015-11-08, 2015-12-06, 2016-01-31 | All development decisions |
| `final` | 2016-02-28, 2016-03-27, 2016-04-24 (Kaggle) | Report only, once at the end of a round of changes |

- The dev windows don't overlap and cover the main events of a year: MLK/Super Bowl, March, Mother's Day, July 4, back to school/Labor Day, Veterans Day/Thanksgiving, Christmas/New Year, Valentine's/Presidents' Day. They end before the final windows start.
- The final windows were already used for earlier choices (sections 4.1d–4.1j). They are now frozen: their scores are reported but never used to pick between models. The Kaggle window stays the leaderboard-comparable number.

**Decision rule.** A challenger replaces the incumbent only if, over the 8 dev origins:
1. it has a lower 12-level WRMSSE on at least **6 of 8** origins, and
2. the mean paired difference (challenger − incumbent) is at most **−2 standard errors** (t ≤ −2; sd of the 8 differences / √8).

Both must hold. Paired differences remove the shared difficulty of each window: some windows are harder for every model. Requiring both a consistent sign and a size relative to the noise guards against one big window carrying the result, and against wins too small to tell apart from noise.

**Amendment (2026-12-03): minimum effect size.** Conditions 1 and 2 test whether a difference is *real*, not whether it is *worth having*. A small but very consistent difference passes them: removing ETS from the ensemble (7.1) changes the score by only 0.001 (about 0.2%), yet t = −2.26 on 6 of 8 origins. From now on a challenger must also satisfy:

3. the mean paired difference is at most **−0.005** (about 1% of the score), roughly a tenth of the window-to-window spread.

A simpler or cheaper challenger may replace the incumbent when it is *not worse* by more than 0.005 (mean difference ≤ +0.005), since run time and maintenance count too. Added after the dev results in 7.1; decisions already made there are not revisited under it.

**Reporting.** Every results table shows per-origin WRMSSE, mean, sd, mean % better than sNaive, and the M5 winner reference (0.520 on the competition period, 39% better than sNaive there).

**Example (final windows, report only).** Best ensemble vs ETS + weekly LightGBM: −0.008, +0.021 and −0.129 → mean −0.039, standard error 0.046, t = −0.85. On 3 windows this would not pass the rule: its average advantage comes mostly from one window.

**2015 origins: new items.** Some items launched within a year of a 2015 origin. This is expected, not a data error:
- Their early lags are legitimately missing, so the lag checks in `05`/`08` cover only established items.
- Series with fewer than 14 observations get a mean forecast instead of AutoETS, which needs at least 8 points to fit.
- Forecast files cover the items on the shelf at the origin (e.g. 29,861 series at 2015-01-04), not all 30,490.

### 7.1 Dev results (run 2026-12-01 → 12-03)

12-level WRMSSE per dev origin (train end):

| Model | 01-04 | 03-01 | 04-26 | 06-21 | 08-16 | 11-08 | 12-06 | 16-01-31 | Mean | SD | % better than sNaive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sNaive | 0.969 | 0.810 | 0.779 | 1.157 | 0.821 | 1.040 | 1.411 | 1.021 | 1.001 | 0.212 | — |
| ETS + holidays | 0.676 | 0.647 | 0.570 | 0.739 | 0.684 | 0.661 | 0.908 | 0.724 | 0.701 | 0.098 | 29% |
| ETS + holidays + weekday lift | 0.640 | 0.638 | 0.574 | 0.779 | 0.670 | 0.660 | 0.957 | 0.712 | 0.704 | 0.118 | 29% |
| Recursive + holidays | 0.821 | 0.813 | 0.746 | 0.795 | 0.867 | 0.849 | 0.886 | 0.707 | 0.811 | 0.060 | 16% |
| Weekly LightGBM | 0.671 | 0.544 | 0.490 | 0.673 | 0.545 | 0.647 | 0.641 | 0.698 | 0.614 | 0.076 | 38% |
| Recursive ev + weekly | 0.605 | 0.632 | 0.549 | 0.662 | 0.610 | 0.635 | 0.658 | 0.624 | 0.622 | 0.036 | 36% |
| **Incumbent:** ETS ev + rec ev + weekly, middle-out | 0.606 | 0.629 | 0.548 | 0.660 | 0.610 | 0.635 | 0.659 | 0.621 | 0.621 | **0.036** | 36% |
| **Challenger:** ETS ev wd + weekly, middle-out | 0.669 | 0.538 | 0.488 | 0.671 | 0.541 | 0.646 | 0.639 | 0.694 | **0.611** | 0.077 | **38%** |
| M5 winner (competition period) | | | | | | | | | 0.520 | | 39% |

**Decision: keep the incumbent.**
- Paired differences (challenger − incumbent): +0.063, −0.091, −0.060, +0.011, −0.069, +0.011, −0.020, +0.072.
- Mean −0.010, standard error 0.021, t = −0.49; the challenger is better on 4 of 8 origins. The rule needs at least 6 of 8 and t ≤ −2, so neither condition holds.

**Reading:**
- **The lower mean is noise.** The challenger's 0.010 advantage is half a standard error. Picking by mean alone would have switched models for nothing.
- **Stability.** The incumbent's sd across origins is half the challenger's (0.036 vs 0.077). The recursive and weekly models tend to fail in different windows, and averaging them smooths those failures out. In planning, a model that is never badly wrong is worth more than a slightly better average.
- **ETS adds almost nothing to the incumbent** (0.621 vs 0.622 for recursive + weekly alone). The effect is consistent but tiny; see the ablation below.

**Ablation: does ETS earn its place?** Incumbent with ETS vs the same ensemble without it (`ens_recev_dir`), 8 dev origins:
- Per origin (with − without): +0.001, −0.003, −0.001, −0.002, −0.000, −0.001, +0.000, −0.003. Mean −0.0010, standard error 0.0005, t = −2.26; better with ETS on 6 of 8.
- By level, averaged over the origins:

  | Levels | With − without ETS |
  |---|---|
  | 1–9 (total → store × department) | 0.0000 (identical by construction) |
  | 10 item | −0.0078 |
  | 11 item × state | −0.0038 |
  | 12 item × store | −0.0012 |

- Middle-out reconciliation fixes every store × department total to the LightGBM average, so ETS can only change how that total is split across items. It splits it a little better, mostly visible in the item total across stores (level 10). Averaged over 12 levels, the gain is 0.001.
- The original rule (conditions 1–2) says keep ETS. The effect is real but about 0.2% of the score, while ETS costs about 1 hour per origin. This case prompted the minimum-effect amendment in section 7. ETS stays in the reported model; in a production pipeline the two-model ensemble would be the sensible choice (not worse by more than 0.005, and much cheaper).
- **The weekday lift (4.1h) does not hold up.** It helped on all three 2016 windows, but over the 8 dev origins it is level with plain ETS + holidays (0.704 vs 0.701). It is worst in the Christmas window (12-06: 0.957 vs 0.908), where the weekly pattern of the past year no longer applies. Its earlier gain was a selection effect from looking at too few windows.
- **Recursive LightGBM** is the weakest model alone (16%) but useful in the ensemble. Its upward bias is still the clearest thing to fix.
- **Every model beats sNaive at every origin.** sNaive is much worse in the holiday windows (06-21 with July 4, 11-08, 12-06), which inflates the "% better" figures there.

### 7.2 Final windows (report only, 2026-12-03)

The model kept in 7.1 is scored once on the frozen final windows. These scores were not used for the decision.

| Model | 02-28 | 03-27 | 04-24 (Kaggle) | Mean | SD | % better than sNaive |
|---|---|---|---|---|---|---|
| sNaive | 0.889 | 0.923 | 0.870 | 0.894 | 0.027 | — |
| ETS + holidays | 0.708 | 0.690 | 0.709 | 0.702 | 0.011 | 21% |
| ETS + holidays + weekday lift | 0.690 | 0.657 | 0.684 | 0.677 | 0.018 | 24% |
| Recursive + holidays | 0.781 | 0.682 | 0.553 | 0.672 | 0.114 | 25% |
| Weekly LightGBM | 0.640 | 0.525 | 0.665 | 0.610 | 0.075 | 32% |
| Challenger: ETS ev wd + weekly, middle-out | 0.636 | **0.525** | 0.661 | 0.607 | 0.072 | 32% |
| Recursive ev + weekly | 0.629 | 0.546 | 0.535 | 0.570 | 0.052 | 36% |
| **Kept:** ETS ev + rec ev + weekly, middle-out | **0.628** | 0.546 | **0.532** | **0.569** | 0.052 | **36%** |
| M5 winner (competition period) | | | 0.520 | | | 39% |

- **Headline:** 0.532 on the Kaggle validation window. The M5 winner's 0.520 was scored on the competition's final 28 days, a different window, so the comparison is indicative only. Averaged over the three final windows the ensemble is 36% better than sNaive, against the winner's 39% on its own window.
- **Agrees with the dev result.** The kept ensemble is ahead on 2 of 3 windows (t = 0.85 in its favour), and the two-model version without ETS scores almost the same (0.570 vs 0.569).
- **Caveat:** these windows were used for choices before the protocol existed (4.1d–4.1j), so they are not a fully clean holdout. They lean towards the 2016 picks; the weekday lift, for example, looks better here (24% vs 21%) than on the 8 dev origins. The dev result in 7.1 is the one to trust for decisions.

---

## References
- Kaggle, *M5 Forecasting – Accuracy*: Data tab and competition overview.
- Makridakis, Spiliotis & Assimakopoulos, *M5 Competitors' Guide* (2020).
- Makridakis, Spiliotis & Assimakopoulos (2022). "The M5 competition: Background, organization, and implementation." *International Journal of Forecasting*, 38(4), 1325–1336.
- Hewamalage, Montero-Manso, Bergmeir & Hyndman (2021). "A Look at the Evaluation Setup of the M5 Forecasting Competition." arXiv:2108.03588.
