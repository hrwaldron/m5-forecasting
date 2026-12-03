"""Backtest protocol: run models over a fixed set of origins and judge changes by a fixed rule.

Why: after many experiments on the same few windows, a change that wins on
them may only have been lucky there (overfitting the evaluation windows).
So the origins, and the rule for adopting a change, are fixed in advance
(docs/data_dictionary.md, section 7) and every experiment is judged the same way.

Origin sets (each origin: train through that Sunday, forecast the next 28 days):
    dev    8 origins in 2015 to 2016-01, non-overlapping windows that cover the
           year's main events (Super Bowl, Easter-season, Mother's Day, July 4,
           back to school / Labor Day, Thanksgiving, Christmas / New Year).
           All development decisions are made here.
    final  the three 2016 windows used before (2016-02-28, 03-27, 04-24).
           Report only, once at the end. Never used to choose between models.

Models: base forecasts (one pipeline script per model) and ensembles built
from them (06_ensemble.py), see MODELS and ENSEMBLES below. Forecast files
that already exist complete (30,490 series x 28 days) are not rerun, so an interrupted run (PC asleep or shut
down) can simply be started again.

Commands (run from the project root):
    uv run python pipeline/10_backtest.py run    --set dev --models snaive ets_ev lgbm_weekly
    uv run python pipeline/10_backtest.py score  --set dev
    uv run python pipeline/10_backtest.py report --set dev
    uv run python pipeline/10_backtest.py report --set dev --compare ens_best ens_new
    uv run python pipeline/10_backtest.py status --set dev --models <same as run>   # progress, time left

Output: data/metrics/backtest_scores.parquet  (setup, train_end, model, level, wrmsse)
"""

import argparse
from datetime import date, timedelta
import math
import os
from pathlib import Path
import subprocess
import sys

import duckdb
import pandas as pd

FC = Path("data/forecasts")
LONG = "data/processed/m5_long/*.parquet"
SCORES = Path("data/metrics/backtest_scores.parquet")
LEVEL_FILE = Path("data/metrics/level_metrics.parquet")
KAGGLE_END = date(2016, 4, 24)

ORIGIN_SETS = {
    "dev": [date(2015, 1, 4), date(2015, 3, 1), date(2015, 4, 26), date(2015, 6, 21),
            date(2015, 8, 16), date(2015, 11, 8), date(2015, 12, 6), date(2016, 1, 31)],
    "final": [date(2016, 2, 28), date(2016, 3, 27), date(2016, 4, 24)],
}

# Decision rule (fixed before any dev result was seen; see docs section 7).
# A challenger replaces the incumbent only if, over the dev origins, both hold:
MIN_WINS = 6      # lower WRMSSE on at least 6 of the 8 origins
MAX_T = -2.0      # mean paired difference (challenger - incumbent) <= -2 standard errors
MIN_GAIN = 0.005  # and that mean difference <= -0.005: real AND big enough to matter
                  # (added 2026-12-03, docs section 7). A simpler/cheaper challenger may
                  # instead pass as "not worse": mean difference <= +MIN_GAIN.

# model -> (pipeline command after "uv run python", output file stem without the setup suffix)
MODELS = {
    "snaive":            (["pipeline/02_seasonal_naive.py"], "seasonal_naive_7d"),
    "ets":               (["pipeline/04_ets.py"], "ets"),
    "ets_ev":            (["pipeline/04_ets.py", "--events"], "ets_ev"),
    "lgbm":              (["pipeline/05_lightgbm.py"], "lgbm"),
    "lgbm_weekly":       (["pipeline/05_lightgbm.py", "--weekly"], "lgbm_weekly"),
    "lgbm_weekly_ev":    (["pipeline/05_lightgbm.py", "--weekly", "--events"], "lgbm_weekly_ev"),
    "lgbm_weekly_x":     (["pipeline/05_lightgbm.py", "--weekly", "--extra"], "lgbm_weekly_x"),
    "lgbm_recursive":    (["pipeline/08_lightgbm_recursive.py"], "lgbm_recursive"),
    "lgbm_recursive_ev": (["pipeline/08_lightgbm_recursive.py", "--events"], "lgbm_recursive_ev"),
}
# Post-processing of another model's output: model -> (script, input model)
POST = {
    "ets_ev_wd": ("pipeline/09_weekday_lift.py", "ets_ev"),
}
# ensemble -> (input models, model whose store x dept x day totals to match or None)
# (names match the files already built for the final windows)
ENSEMBLES = {
    "ens_recev_dir":          (["lgbm_recursive_ev", "lgbm_weekly"], None),
    "ens_etsev_recev_dir_mo": (["ets_ev", "lgbm_recursive_ev", "lgbm_weekly"], "ens_recev_dir"),
    "ens_etsevwd_lgbmw_mo":   (["ets_ev_wd", "lgbm_weekly"], "lgbm_weekly"),
}
ALIASES = {"ens_best": "ens_etsev_recev_dir_mo"}


def setup_of(te: date) -> str:
    return "kaggle" if te == KAGGLE_END else f"te{te:%Y%m%d}"


def path(model: str, te: date) -> Path:
    stem = MODELS[model][1] if model in MODELS else model
    return FC / f"{stem}_{setup_of(te)}.parquet"


def complete(p: Path) -> bool:
    """The file exists and is a full forecast: readable (a run cut off mid-write leaves a
    file without a footer), all 28 target days, and every series that was on the shelf
    at the origin. At 2015 origins, items launched later have no rows, so the total row
    count is below 30,490 x 28 and differs between models."""
    if not p.exists():
        return False
    try:
        days, series, te = duckdb.execute(
            f"SELECT COUNT(DISTINCT target_date), COUNT(DISTINCT id), MAX(train_end) FROM '{p}'").fetchone()
        on_shelf = duckdb.execute(
            f"SELECT COUNT(DISTINCT id) FROM '{LONG}' WHERE date <= DATE '{te}'").fetchone()[0]
    except duckdb.Error:
        return False
    return days == 28 and series >= on_shelf


def sh(cmd: list[str]) -> None:
    print("  $", " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": "pipeline"}
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}")


def ensure(model: str, te: date) -> None:
    """Build the forecast file for (model, origin) and everything it needs, if missing."""
    model = ALIASES.get(model, model)
    if complete(path(model, te)):
        return
    if model in MODELS:
        sh(["uv", "run", "python", *MODELS[model][0], "--train-end", str(te)])
    elif model in POST:
        script, src = POST[model]
        ensure(src, te)
        sh(["uv", "run", "python", script, str(path(src, te))])
    elif model in ENSEMBLES:
        inputs, ref = ENSEMBLES[model]
        for m in inputs + ([ref] if ref else []):
            ensure(m, te)
        cmd = ["uv", "run", "python", "pipeline/06_ensemble.py",
               "--inputs", *[str(path(m, te)) for m in inputs], "--name", path(model, te).stem]
        if ref:
            cmd += ["--reconcile-to", str(path(ref, te))]
        sh(cmd)
    else:
        sys.exit(f"unknown model {model}")
    assert complete(path(model, te)), f"{path(model, te)} is missing or incomplete"


def load_scores() -> pd.DataFrame:
    if SCORES.exists():
        return pd.read_parquet(SCORES)
    return pd.DataFrame(columns=["setup", "train_end", "model", "level", "wrmsse", "file_mtime"])


def score(origins: list[date], models: list[str] | None) -> pd.DataFrame:
    """Score every forecast file of these origins not yet scored (or changed since)."""
    scores = load_scores()
    known = all_models()
    for te in origins:
        todo = []
        for m in dict.fromkeys(models or known):   # unique, order kept
            p = path(ALIASES.get(m, m), te)
            if not p.exists():
                continue
            done = scores[(scores.setup == setup_of(te)) & (scores.model == ALIASES.get(m, m))]
            if done.empty or done.file_mtime.iloc[0] != p.stat().st_mtime:
                todo.append((ALIASES.get(m, m), p))
        if not todo:
            continue
        print(f"scoring {setup_of(te)}: {', '.join(m for m, _ in todo)}", flush=True)
        r = subprocess.run(["uv", "run", "python", "pipeline/03_evaluate.py", *[str(p) for _, p in todo]],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
        lv = pd.read_parquet(LEVEL_FILE)
        for m, p in todo:
            part = lv[lv.model == p.stem][["level", "wrmsse"]].copy()
            assert len(part) == 12, f"{p.stem}: expected 12 levels"
            part["setup"], part["train_end"], part["model"] = setup_of(te), te, m
            part["file_mtime"] = p.stat().st_mtime
            scores = scores[~((scores.setup == setup_of(te)) & (scores.model == m))]
            scores = pd.concat([scores, part], ignore_index=True)
        SCORES.parent.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(SCORES)
    return scores


def all_models() -> list[str]:
    return list(MODELS) + list(POST) + list(ENSEMBLES)


def report(set_name: str, origins: list[date], compare: list[str] | None) -> None:
    s = load_scores()
    setups = [setup_of(te) for te in origins]
    s = s[s.setup.isin(setups)]
    w = (s.groupby(["model", "setup"]).wrmsse.mean().unstack("setup")    # mean of 12 levels
         .reindex(columns=setups))
    if "snaive" not in w.index:
        sys.exit("no sNaive scores for these origins: run the snaive model first")
    better = 100 * (1 - w / w.loc["snaive"])
    t = w.copy()
    t.columns = [c.replace("te", "") for c in t.columns]
    t["n"] = w.notna().sum(axis=1)
    t["mean"] = w.mean(axis=1)
    t["sd"] = w.std(axis=1)
    t["% vs sNaive"] = better.mean(axis=1)
    t = t.sort_values("mean")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(f"12-level WRMSSE per origin (train end), {len(origins)} origins\n")
        print(t.to_string())
    print(f"\nM5 winner: 0.520 on the competition period, 39% better than sNaive (0.847) there.")
    print("Models with n < origins are not comparable on mean / sd / % yet.")

    if compare:
        a, b = (ALIASES.get(m, m) for m in compare)
        both = w.loc[[a, b]].dropna(axis=1)
        d = both.loc[b] - both.loc[a]
        n, wins = len(d), int((d < 0).sum())
        se = d.std() / math.sqrt(n) if n > 1 else float("nan")
        tstat = d.mean() / se if se and se > 0 else float("nan")
        print(f"\nIncumbent {a} vs challenger {b}, {n} origins with both:")
        print("  per origin (challenger - incumbent): "
              + "  ".join(f"{c.replace('te', '')} {v:+.3f}" for c, v in d.items()))
        print(f"  mean {d.mean():+.4f}, standard error {se:.4f}, t = {tstat:.2f}; "
              f"challenger better on {wins} of {n}")
        if set_name != "dev":
            print(f"  '{set_name}' is report-only: decisions are made on the dev origins.")
        elif n < len(origins):
            print(f"  Not all {len(origins)} origins scored: no decision yet.")
        else:
            real = wins >= MIN_WINS and tstat <= MAX_T
            adopt = real and d.mean() <= -MIN_GAIN
            print(f"  Rule: better on >= {MIN_WINS} of {len(origins)} AND t <= {MAX_T} "
                  f"AND mean <= -{MIN_GAIN}  ->  {'ADOPT ' + b if adopt else 'KEEP ' + a}")
            if real and not adopt:
                print(f"  (real but below the minimum gain of {MIN_GAIN})")
            if d.mean() <= MIN_GAIN:
                print(f"  If {b} is simpler or cheaper: not worse by more than {MIN_GAIN}, "
                      f"so it may replace {a}.")


# Typical step durations in minutes (8 cores), used until measured ones exist.
DEFAULT_MIN = {"lgbm_weekly": 120, "lgbm_recursive_ev": 45, "lgbm_recursive": 45, "ets_ev": 60,
               "ets": 60, "lgbm": 40, "lgbm_weekly_ev": 120, "lgbm_weekly_x": 120}
LOG = Path("data/logs/dev_backtest.log")
# lines a model's script prints per finished unit, and how many units there are
PROGRESS = {"05_lightgbm.py --weekly": (r"^  [A-Z]{2}_\d +w\d ", 40), "05_lightgbm.py": (r"^  [A-Z]{2}_\d +all ", 10),
            "08_lightgbm_recursive.py": (r"^  [A-Z]{2}_\d: +\d+ trees", 10),
            "04_ets.py": (r"^  [A-Z]{2}_\d: [\d,]+ series", 10)}


def run_order(models: list[str]) -> list[str]:
    """Models in the order `run` builds them (dependencies first), as ensure() does."""
    order: list[str] = []

    def visit(m: str) -> None:
        m = ALIASES.get(m, m)
        if m in POST:
            visit(POST[m][1])
        elif m in ENSEMBLES:
            inputs, ref = ENSEMBLES[m]
            for x in inputs + ([ref] if ref else []):
                visit(x)
        if m not in order:
            order.append(m)
    for m in ["snaive"] + models:
        visit(m)
    return order


def status(origins: list[date], models: list[str]) -> None:
    import re
    import time
    order = run_order(models)
    now = time.time()
    mtime = {(te, m): path(m, te).stat().st_mtime for te in origins for m in order if complete(path(m, te))}

    # Measured step durations: gap between a file and the one built before it at the same origin.
    measured: dict[str, list[float]] = {m: [] for m in order}
    for te in origins:
        for prev, m in zip(order, order[1:]):
            if (te, prev) in mtime and (te, m) in mtime:
                measured[m].append((mtime[te, m] - mtime[te, prev]) / 60)

    def est(m: str) -> float:
        default = DEFAULT_MIN.get(m, 1)
        sane = sorted(d for d in measured[m] if 0 <= d <= 3 * default)   # drop gaps that include sleep
        return sane[len(sane) // 2] if sane else default

    print(f"{'origin':<12}" + "".join(f"{m[:14]:>16}" for m in order))
    todo_min, current = 0.0, None
    for te in origins:
        cells = []
        for m in order:
            if (te, m) in mtime:
                cells.append("done")
            else:
                cells.append("-")
                if current is None:
                    current = (te, m)
                else:
                    todo_min += est(m)
        print(f"{te!s:<12}" + "".join(f"{c:>16}" for c in cells))
    print("\nStep times used (minutes): " + ", ".join(f"{m} {est(m):.0f}" for m in order if est(m) >= 2))

    if current is None:
        print("\nAll origins done.")
        return
    te, m = current
    # Progress of the running step from the log: finished stores / models since its command line.
    cur_left, note = est(m), "no progress lines yet"
    if LOG.exists():
        lines = LOG.read_text(errors="replace").splitlines()
        starts = [i for i, l in enumerate(lines) if l.startswith("  $ ")]
        if starts:
            cmd, started = lines[starts[-1]], LOG.stat().st_mtime
            for key, (pat, total) in PROGRESS.items():
                if key in cmd and (key != "05_lightgbm.py" or "--weekly" not in cmd):
                    done = sum(1 for l in lines[starts[-1]:] if re.match(pat, l))
                    prev_files = [mtime[te, x] for x in order if (te, x) in mtime]
                    t0 = max(prev_files) if prev_files else None
                    if t0 and done:
                        elapsed = (now - t0) / 60
                        cur_left = elapsed / done * (total - done)
                        note = f"{done} of {total} units done in {elapsed:.0f} min"
                    else:
                        note = f"{done} of {total} units done"
                    break
    left = cur_left + todo_min
    finish = time.strftime("%a %H:%M", time.localtime(now + 60 * left))
    print(f"\nNow: {m} at origin {te} ({note})")
    print(f"Estimated time left: {left / 60:.1f} hours  ->  about {finish}, if the PC stays awake")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "score", "report", "status"])
    parser.add_argument("--set", choices=ORIGIN_SETS, default="dev")
    parser.add_argument("--models", nargs="+", default=None, help="for run/score (default: all known)")
    parser.add_argument("--compare", nargs=2, metavar=("INCUMBENT", "CHALLENGER"))
    args = parser.parse_args()
    origins = ORIGIN_SETS[args.set]

    if args.command == "run":
        assert args.models, "run needs --models"
        args.models = ["snaive"] + [m for m in args.models if m != "snaive"]   # needed for "% vs sNaive"
        for te in origins:            # origin by origin, so partial results are usable
            print(f"== origin {te} ({setup_of(te)}): forecast {te + timedelta(days=1)} .. "
                  f"{te + timedelta(days=28)}", flush=True)
            for m in args.models:
                ensure(m, te)
            score([te], args.models)
    elif args.command == "status":
        assert args.models, "status needs the same --models as run"
        status(origins, args.models)
    elif args.command == "score":
        score(origins, args.models)
    else:
        report(args.set, origins, args.compare)


if __name__ == "__main__":
    main()
