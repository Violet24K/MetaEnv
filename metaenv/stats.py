"""Scores with bootstrap confidence intervals, as reported in the paper.

Repeated runs of a task are averaged within the task first. The 95% interval is the percentile interval of
10,000 resamples (seed 0) of the *resampling unit*, which depends on the benchmark:

    WebHarbor      site            (score = mean over sites of the site's check pass rate)
    SimuHome       home            (score = mean over tasks; whole homes are resampled)
    EB-ALFRED      scene           (score = mean over tasks; whole scenes are resampled)
    StarCraft II   game environment (opponent race x map x difficulty)
    all others     task

Two estimators cover these cases:

- ``bootstrap_mean``: the units carry one value each and the score is their plain mean.
- ``bootstrap_cluster``: the units are groups of tasks and the score is the mean over tasks, so a resample draws
  whole groups and recomputes (sum of task scores) / (number of tasks).
"""

import json
import random

N_RESAMPLES = 10000
SEED = 0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def per_task_mean(rows, key, value):
    """rows -> {task: mean over its repeated runs}. `key` and `value` are functions of a row."""
    acc = {}
    for r in rows:
        acc.setdefault(key(r), []).append(float(value(r)))
    return {k: mean(v) for k, v in acc.items()}


def bootstrap_mean(values, n=N_RESAMPLES, seed=SEED):
    """(mean, lo, hi) for the mean of `values`, resampling the values."""
    v = list(values)
    rnd, k = random.Random(seed), len(v)
    m = sorted(sum(rnd.choice(v) for _ in range(k)) / k for _ in range(n))
    return sum(v) / k, m[int(.025 * n)], m[int(.975 * n)]


def bootstrap_cluster(clusters, n=N_RESAMPLES, seed=SEED):
    """(mean over tasks, lo, hi), resampling whole clusters. `clusters`: {unit: [task score, ...]}."""
    groups = [(sum(v), len(v)) for v in clusters.values()]
    rnd, k = random.Random(seed), len(groups)
    out = []
    for _ in range(n):
        s = c = 0
        for _ in range(k):
            a, b = rnd.choice(groups)
            s += a
            c += b
        out.append(s / c)
    out.sort()
    return sum(a for a, _ in groups) / sum(b for _, b in groups), out[int(.025 * n)], out[int(.975 * n)]


def report(benchmark, metric, unit, point, lo, hi, n_units, n_tasks, scale=100, extra=None):
    """The score record every pipeline writes as score.json and prints as its last line."""
    rec = {"benchmark": benchmark, "method": "MetaEnv", "metric": metric, "score": round(scale * point, 4),
           "ci95": [round(scale * lo, 4), round(scale * hi, 4)], "resampling_unit": unit, "n_units": n_units,
           "n_tasks": n_tasks, "n_resamples": N_RESAMPLES, "seed": SEED}
    rec.update(extra or {})
    return rec


def format_score(rec):
    return (f"{rec['benchmark']}: MetaEnv {rec['metric']} = {rec['score']:.1f}  "
            f"95% CI [{rec['ci95'][0]:.1f}, {rec['ci95'][1]:.1f}]  "
            f"({rec['n_tasks']} tasks; {rec['n_units']} {rec['resampling_unit']} units resampled {rec['n_resamples']} times)")


def write_score(path, rec):
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    return rec  # metaenv.run prints it as the last line
