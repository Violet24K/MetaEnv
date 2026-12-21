"""EB-ALFRED score: task success rate, with a 95% confidence interval from a bootstrap over scenes.

    python -m metaenv.benchmarks.ebalfred.score <run directory or rows.jsonl> [<run directory or rows.jsonl> ...]

Each argument is one run of the test tasks (the directory a runner tag wrote, or its rows.jsonl). Standard library only.

Metric, as in the paper: every row counts with its `success` value (0 or 1); rows that ended with status "timeout",
"error" or "env_error" have success 0 and are kept as failures, nothing is filtered. The runs of a task (key: subset,
index) are averaged first, then the tasks are averaged. The interval resamples whole scenes (the six subsets reuse the
same scenes and ALFRED trials, so tasks of one scene are not independent): metaenv.stats.bootstrap_cluster, 10,000
resamples, seed 0.
"""
import collections
import json
import os
import sys

from metaenv import stats


def load_rows(path):
    if os.path.isdir(path):
        path = os.path.join(path, "rows.jsonl")
    return [json.loads(line) for line in open(path) if line.strip()]


def score(runs):
    """runs: a list of row lists, one per run. Returns the score record."""
    rows = [r for run in runs for r in run]
    task = lambda r: (r["subset"], r["index"])
    per_task = stats.per_task_mean(rows, task, lambda r: r["success"])
    scene_of = {}
    for r in rows:
        if "scene" in r:
            scene_of[task(r)] = r["scene"]
    missing = sorted(k for k in per_task if k not in scene_of)
    if missing:  # a row has no scene only if the simulator never started for that task in any run
        raise SystemExit(f"no scene recorded for {missing}: every run of these tasks ended with env_error")
    clusters = collections.defaultdict(list)
    for k, v in per_task.items():
        clusters[scene_of[k]].append(v)
    point, lo, hi = stats.bootstrap_cluster(clusters)
    n_runs = collections.Counter(collections.Counter(task(r) for r in rows).values())
    by_subset = collections.defaultdict(list)
    for k, v in per_task.items():
        by_subset[k[0]].append(v)
    extra = {"runs": len(runs),
             "runs_per_task": {str(k): v for k, v in sorted(n_runs.items())},
             "successes_per_run": [sum(r["success"] for r in run) for run in runs],
             "rows_per_run": [len(run) for run in runs],
             "status": dict(collections.Counter(r.get("status") for r in rows)),
             "by_subset": {s: round(100 * stats.mean(v), 2) for s, v in sorted(by_subset.items())}}
    return stats.report("ebalfred", "task success rate", "scene", point, lo, hi, len(clusters), len(per_task), extra=extra)


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    rec = score([load_rows(p) for p in argv])
    print(json.dumps(rec, indent=1))
    print(stats.format_score(rec))


if __name__ == "__main__":
    main(sys.argv[1:])
