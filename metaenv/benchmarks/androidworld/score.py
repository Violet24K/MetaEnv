"""AndroidWorld score: task success rate over the task templates, with a bootstrap 95% interval over templates.

    python -m metaenv.benchmarks.androidworld.score <run dir> [<run dir> ...] [--out score.json] [--rows rows.jsonl]

A run directory is what run_parallel.sh writes (ckpt_*/*.pkl.gz). Episodes that raised an exception (infrastructure
failures; run_parallel.sh moves them aside and reruns them) are not counted. Every other episode of a template,
over all folds, task seeds and reruns, enters the template's mean; the score is the mean over templates, and the
templates are the resampling unit. Needs only the standard library: classes of android_world inside the pickles
are replaced by stubs.
"""

import argparse
import collections
import glob
import gzip
import json
import os
import pickle

from metaenv import stats


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:  # pylint: disable=broad-exception-caught
            return _Stub


def rows(run_dirs):
    out = []
    for d in run_dirs:
        for f in sorted(glob.glob(os.path.join(d, "ckpt_*", "*.pkl.gz"))):
            for e in _Unpickler(gzip.open(f)).load():
                out.append({"run": os.path.basename(os.path.normpath(d)), "task": e["task_template"],
                            "instance_seed": e.get("seed"), "success": float(e["is_successful"] or 0),
                            "steps": e.get("episode_length"),
                            "error": None if e["exception_info"] is None else str(e["exception_info"])[:300]})
    return out


def score(all_rows, folds=None):
    ok = [r for r in all_rows if r["error"] is None]
    per = stats.per_task_mean(ok, lambda r: r["task"], lambda r: r["success"])
    point, lo, hi = stats.bootstrap_mean(list(per.values()))
    extra = {"n_episodes": len(ok), "n_error_episodes": len(all_rows) - len(ok),
             "episodes_per_task": dict(sorted(collections.Counter(
                 collections.Counter(r["task"] for r in ok).values()).items()))}
    if folds:
        for k, v in folds.items():
            got = [per[t] for t in v["tasks"] if t in per]
            if got:
                extra[f"fold_{k}"] = round(100 * stats.mean(got), 2)
        extra["missing_tasks"] = sorted(t for v in folds.values() for t in v["tasks"] if t not in per)
    return stats.report("androidworld", "task success rate", "task", point, lo, hi, len(per), len(per), extra=extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--folds", help="folds file: adds per-fold scores and the list of tasks without a result")
    ap.add_argument("--out")
    ap.add_argument("--rows")
    a = ap.parse_args()
    all_rows = rows(a.run_dirs)
    if a.rows:
        with open(a.rows, "w") as f:
            for r in all_rows:
                f.write(json.dumps(r) + "\n")
    rec = score(all_rows, json.load(open(a.folds)) if a.folds else None)
    if a.out:
        stats.write_score(a.out, rec)
    else:
        print(json.dumps(rec, indent=1))
        print(stats.format_score(rec))


if __name__ == "__main__":
    main()
