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
    """The file exists and is a full forecast (a run cut off mid-write can leave a partial file)."""
    if not p.exists():
        return False
    try:
        rows, series = duckdb.execute(f"SELECT COUNT(*), COUNT(DISTINCT id) FROM '{p}'").fetchone()
    except duckdb.Error:
        return False
    return rows == 30_490 * 28 and series == 30_490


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
        for m in (models or known):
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
            adopt = wins >= MIN_WINS and tstat <= MAX_T
            print(f"  Rule: better on >= {MIN_WINS} of {len(origins)} AND t <= {MAX_T}  ->  "
                  f"{'ADOPT ' + b if adopt else 'KEEP ' + a}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "score", "report"])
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
            score([te], args.models + ["snaive"])
    elif args.command == "score":
        score(origins, args.models)
    else:
        report(args.set, origins, args.compare)


if __name__ == "__main__":
    main()
