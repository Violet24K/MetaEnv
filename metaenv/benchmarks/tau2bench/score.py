"""τ²-bench score and the layer-2 selection rule, from per-conversation rows (stdlib + metaenv.stats only).

A row is one line of a runner `rows.jsonl`: {"domain", "task", "reward", ...}. A conversation passes when its reward
is >= 1; a conversation without a reward (an infrastructure error) is not counted. A task's score is its mean over
the runs it was scored in; the benchmark score is the mean over the tasks of all domains. The 95% interval resamples
tasks, i.e. (domain, task) pairs.

Offline use, on any set of row files (each file is one run of one or more domains):

    python -m metaenv.benchmarks.tau2bench.score rows_run1.jsonl rows_run2.jsonl [--out score.json]
    python -m metaenv.benchmarks.tau2bench.score --select L1=l1_tr1.jsonl,l1_tr2.jsonl L12=l12_tr1.jsonl,l12_tr2.jsonl
"""
import argparse
import collections
import json
import sys

from metaenv import stats

DOMAINS = ("airline", "retail", "telecom")


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def per_task(rows):
    """{(domain, task): [0/1 per scored run]}, in the order the tasks first appear."""
    d = collections.OrderedDict()
    for r in rows:
        if r["reward"] is not None:
            d.setdefault((r["domain"], r["task"]), []).append(float(r["reward"] >= 1))
    return d


def score(rows):
    """The record written as score.json."""
    per = per_task(rows)
    values = [sum(v) / len(v) for v in per.values()]
    point, lo, hi = stats.bootstrap_mean(values)
    by_domain = {}
    for d in DOMAINS:
        v = [sum(x) / len(x) for k, x in per.items() if k[0] == d]
        if v:
            by_domain[d] = {"score": round(100 * sum(v) / len(v), 2), "n_tasks": len(v)}
    extra = {"per_domain": by_domain, "n_conversations": sum(len(v) for v in per.values()),
             "n_unscored_conversations": sum(r["reward"] is None for r in rows)}
    return stats.report("tau2bench", "task pass rate (%)", "task", point, lo, hi, len(values), len(values), extra=extra)


def select(rows_l1, rows_l12, domains=DOMAINS):
    """The selection rule: a domain's layer-2 module is kept only if the training-set pass rate with layer 1 + layer 2
    is higher than with layer 1 alone (a task's score is its mean over the runs; tasks scored in both conditions)."""
    a, b = per_task(rows_l1), per_task(rows_l12)
    out = {}
    for d in domains:
        common = [k for k in a if k[0] == d and k in b]
        if not common:
            out[d] = {"accepted": False, "n_tasks": 0, "note": "no layer-2 training runs"}
            continue
        l1 = sum(sum(a[k]) / len(a[k]) for k in common) / len(common)
        l12 = sum(sum(b[k]) / len(b[k]) for k in common) / len(common)
        out[d] = {"accepted": l12 > l1, "n_tasks": len(common), "layer1_pass_rate": round(100 * l1, 2),
                  "layer1_layer2_pass_rate": round(100 * l12, 2),
                  "layer1_passed": int(sum(sum(a[k]) for k in common)), "layer1_runs": int(sum(len(a[k]) for k in common)),
                  "layer1_layer2_passed": int(sum(sum(b[k]) for k in common)),
                  "layer1_layer2_runs": int(sum(len(b[k]) for k in common))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="row files; with --select: L1=<files> L12=<files> (comma-separated)")
    ap.add_argument("--select", action="store_true", help="apply the layer-2 selection rule instead of scoring")
    ap.add_argument("--out", help="write the score record here")
    args = ap.parse_args(argv)
    if args.select:
        named = dict(a.split("=", 1) for a in args.files)
        print(json.dumps(select(read_rows(named["L1"].split(",")), read_rows(named["L12"].split(","))), indent=1))
        return 0
    rec = score(read_rows(args.files))
    if args.out:
        stats.write_score(args.out, rec)
    else:
        print(stats.format_score(rec))
    print(json.dumps(rec["per_domain"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
