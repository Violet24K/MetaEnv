"""OfficeBench score: pass rate over task instances with a bootstrap 95% interval.

A task instance is one (task, subtask) pair; there are 300. Every row of every evaluation run counts (an episode
that ended with an error is a failed instance run, as in the paper's computation). The runs of an instance are
averaged first; the score is the mean over instances; the interval resamples instances (10,000 draws, seed 0).
The outcome is `is_pass_fix` (checks.py); `--field is_pass` gives upstream's unchanged checks.

Offline, on any directory of row files (one JSON line per episode with task_id, subtask_id and the outcome):

    python -m metaenv.benchmarks.officebench.score --rows DIR --tags l12A_r1,l12A_r2,l12B_r1,l12B_r2 \
        [--pattern '{tag}.jsonl'] [--field is_pass_fix] [--out score.json]

Standard library and metaenv.stats only.
"""

import argparse
import glob
import json
import os

from metaenv import stats

EVAL_TAGS = ("l12A_r1", "l12A_r2", "l12B_r1", "l12B_r2")


def collect(episodes_dir, tag, rows_dir):
    """Gather <episodes>/<tag>/<task>/<subtask>/result.json into <rows>/<tag>.jsonl; returns the rows."""
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(episodes_dir, tag, "*", "*", "result.json"))]
    rows.sort(key=lambda r: tuple(map(int, r["task_id"].split("-"))) + (int(r["subtask_id"]),))
    os.makedirs(rows_dir, exist_ok=True)
    with open(os.path.join(rows_dir, f"{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def load(rows_dir, tags, pattern="{tag}.jsonl"):
    rows = []
    for tag in tags:
        for line in open(os.path.join(rows_dir, pattern.format(tag=tag))):
            if line.strip():
                rows.append(dict(json.loads(line), tag=tag))
    return rows


def score(rows, field="is_pass_fix", expected_runs=None, expected_instances=None):
    """The score record (metaenv.stats.report) for the rows of the evaluation runs."""
    key = lambda r: (r["task_id"], r["subtask_id"])  # noqa: E731
    per = stats.per_task_mean(rows, key, lambda r: bool(r[field]))
    point, lo, hi = stats.bootstrap_mean(list(per.values()))
    n_runs = {}
    for r in rows:
        n_runs[key(r)] = n_runs.get(key(r), 0) + 1
    extra = {"outcome_field": field, "n_rows": len(rows), "n_error_rows": sum(bool(r.get("error")) for r in rows),
             "by_number_of_apps": {}}
    for n in "123":
        v = [x for k, x in per.items() if k[0].startswith(n + "-")]
        if v:
            extra["by_number_of_apps"][n] = {"n": len(v), "score": round(100 * stats.mean(v), 2)}
    if field != "is_pass" and all("is_pass" in r for r in rows):
        extra["score_with_upstream_checks"] = round(
            100 * stats.mean(stats.per_task_mean(rows, key, lambda r: bool(r["is_pass"])).values()), 2)
    if expected_runs:
        extra["instances_with_fewer_runs"] = sorted("_".join(k) for k, c in n_runs.items() if c < expected_runs)
    if expected_instances is not None:
        extra["instances_without_any_run"] = expected_instances - len(per)
    return stats.report("officebench", "task pass rate", "task instance", point, lo, hi, len(per), len(per), extra=extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="directory with the row files")
    ap.add_argument("--tags", default=",".join(EVAL_TAGS), help="comma-separated evaluation run tags")
    ap.add_argument("--pattern", default="{tag}.jsonl", help="file name of a tag's rows")
    ap.add_argument("--field", default="is_pass_fix", choices=["is_pass_fix", "is_pass"])
    ap.add_argument("--out", help="write the score record here")
    args = ap.parse_args()
    rec = score(load(args.rows, args.tags.split(","), args.pattern), args.field)
    if args.out:
        stats.write_score(args.out, rec)
    else:
        print(stats.format_score(rec))
        print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
