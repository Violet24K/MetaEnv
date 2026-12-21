"""The WebHarbor score of the paper: check pass rate, averaged within a site first, then equally over sites.

Per task: the fraction of the verifier's named checks that passed (results.load). Rows that never really ran are
left out (results.bad: crashes other than the per-task time limit, harness errors, spending-cap cut-offs); repeated
runs of a task are averaged within the task first. Per site: the mean over its tasks. Score: the mean over sites.
95% interval: percentile bootstrap over SITES, 10,000 resamples, seed 0 (metaenv.stats.bootstrap_mean).

Runs in any Python >= 3.10 with only the standard library and metaenv.stats; no benchmark environment is needed.

    # a directory of task-agent runs (<rows>/<prefix><site>[_r<k>]/<model>_<effort>_<adapter>/summary.json ...)
    python -m metaenv.benchmarks.webharbor.score --rows runs/webharbor/paper/runs --prefix metaenv_ --fold B
    # archived site-level numbers ({fold: {site: {condition: {"check": ...}}}})
    python -m metaenv.benchmarks.webharbor.score --per-site per_site.json --fold B --condition gbrief
"""

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from metaenv import stats  # noqa: E402

METRIC = "check pass rate (mean over sites)"


def _results():
    """results.py without importing paths.py (which needs the run environment)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wh_results", HERE / "results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def site_tasks(run_dirs):
    """{task id: mean check fraction over the repeats in which the task really ran}, and the number of dropped rows."""
    res = _results()
    acc, dropped = {}, 0
    for d in run_dirs:
        for tid, r in res.load(d).items():
            if res.bad(r):
                dropped += 1
                continue
            acc.setdefault(tid, []).append(r["check_frac"])
    return {t: sum(v) / len(v) for t, v in acc.items()}, dropped


def find_runs(rows, prefix, site):
    """Run directories of a site: <rows>/<prefix><site>/<x>/ and <rows>/<prefix><site>_r<k>/<x>/."""
    out = []
    for d in sorted(glob.glob(os.path.join(glob.escape(str(rows)), glob.escape(prefix + site) + "*"))):
        if not re.fullmatch(re.escape(prefix + site) + r"(_r\d+)?", os.path.basename(d)):
            continue
        out += sorted(p for p in glob.glob(os.path.join(glob.escape(d), "*/")) if os.path.exists(os.path.join(p, "summary.json")))
    return out


def from_runs(site_runs, exclude=()):
    """site_runs: {site: [run dir, ...]}. Returns the score record (metaenv.stats.report)."""
    per, missing, dropped = {}, [], 0
    for site, dirs in site_runs.items():
        tasks, d = site_tasks(dirs) if dirs else ({}, 0)
        dropped += d
        if not tasks:
            missing.append(site)
            continue
        fr = list(tasks.values())
        per[site] = {"tasks": len(fr), "check": sum(fr) / len(fr), "all_checks": sum(f >= 1 for f in fr) / len(fr)}
    return _report(per, exclude, {"sites_without_valid_rows": missing, "rows_dropped": dropped})


def _report(per, exclude, extra):
    used = {s: v for s, v in per.items() if s not in set(exclude)}
    if not used:
        raise SystemExit("no site with valid rows")
    point, lo, hi = stats.bootstrap_mean([v["check"] for v in used.values()])
    extra = dict(extra)
    extra["excluded_sites"] = sorted(s for s in per if s in set(exclude))
    extra["per_site"] = {s: {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()} for s, v in per.items()}
    if "all_checks" in next(iter(used.values())):
        extra["tasks_passing_all_checks"] = round(100 * stats.mean(v["all_checks"] for v in used.values()), 2)
    if extra["excluded_sites"]:
        p2, l2, h2 = stats.bootstrap_mean([v["check"] for v in per.values()])
        extra["all_sites"] = {"score": round(100 * p2, 2), "ci95": [round(100 * l2, 2), round(100 * h2, 2)], "n_units": len(per)}
    return stats.report("webharbor", METRIC, "site", point, lo, hi, len(used),
                        sum(v.get("tasks", 0) for v in used.values()), extra=extra)


def from_per_site(path, fold, condition, exclude=()):
    d = json.loads(Path(path).read_text())
    d = d[fold] if fold in d else d
    per = {}
    for s, v in d.items():
        c = v.get(condition) if isinstance(v.get(condition), dict) else (v if "check" in v else None)
        if c:
            per[s] = {"tasks": c.get("tasks", v.get("tasks", 0)), "check": c["check"],
                      **({"all_checks": c["all_checks"]} if "all_checks" in c else {})}
    return _report(per, exclude, {"source": f"{os.path.basename(str(path))}: fold {fold}, condition {condition}"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", help="directory that holds the run directories")
    ap.add_argument("--prefix", default="metaenv_", help="run directory name = <prefix><site>[_r<k>]")
    ap.add_argument("--per-site", help="archived site-level file instead of --rows")
    ap.add_argument("--condition", default="gbrief", help="condition name in the --per-site file")
    ap.add_argument("--fold", default="B")
    ap.add_argument("--folds", default=str(REPO / "splits" / "webharbor" / "folds.json"))
    ap.add_argument("--exclude", nargs="*", default=[], help="sites left out of the score")
    ap.add_argument("--out", help="write the score record here")
    args = ap.parse_args()
    if args.per_site:
        rec = from_per_site(args.per_site, args.fold, args.condition, args.exclude)
    elif args.rows:
        sites = json.loads(Path(args.folds).read_text())[args.fold]
        rec = from_runs({s: find_runs(args.rows, args.prefix, s) for s in sites}, args.exclude)
    else:
        ap.error("give --rows or --per-site")
    if args.out:
        stats.write_score(args.out, rec)
    else:
        print(stats.format_score(rec))
        print(json.dumps({k: v for k, v in rec.items() if k != "per_site"}, indent=1))


if __name__ == "__main__":
    main()
