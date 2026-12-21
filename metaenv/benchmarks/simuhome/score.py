"""SimuHome score: success rate over the test episodes, with a 95% bootstrap interval over homes.

    python -m metaenv.benchmarks.simuhome.score <run dir or rows.jsonl>[,<second run>...] [--split test.json] [--out score.json]

Every row of rows.jsonl counts: an episode that ended on an agent error, a timeout or an infrastructure error, or that
was not started because the budget was reached, is a failure (success 0). Repeated runs are averaged within an episode
first. The interval resamples whole homes (episodes that start from the same home), 10,000 times, seed 0
(`metaenv.stats.bootstrap_cluster`). Needs only the standard library, so it also runs on saved result rows.
"""
import argparse
import collections
import json
import os

from metaenv import stats


def load_rows(paths):
    rows = []
    for p in paths:
        p = os.path.join(p, "rows.jsonl") if os.path.isdir(p) else p
        rows += [json.loads(line) for line in open(p) if line.strip()]
    return rows


def score(paths, split=None):
    """-> the score record (metaenv.stats.report). `split`: path of the episode list the rows must cover exactly."""
    rows = load_rows(paths)
    per = stats.per_task_mean(rows, lambda r: r["file"], lambda r: r.get("success", 0))
    meta = {r["file"]: (r["group"], r["home"]) for r in rows}
    if split:
        want = {e["file"] for e in json.load(open(split))}
        if want != set(per):
            raise SystemExit(f"rows do not cover the split: {len(want - set(per))} episodes missing, "
                             f"{len(set(per) - want)} not in the split")
    homes = collections.defaultdict(list)
    for f, v in per.items():
        homes[meta[f][1]].append(v)
    point, lo, hi = stats.bootstrap_cluster(homes)
    by = collections.defaultdict(list)
    for f, v in per.items():
        g = meta[f][0]
        by[g].append(v)
        by[g.rsplit("_", 1)[1]].append(v)
    ends = collections.Counter(r.get("end") or r.get("status") for r in rows)
    extra = {"runs_per_task": round(len(rows) / max(1, len(per)), 3), "n_rows": len(rows), "ends": dict(ends),
             "by_group": {g: {"n": len(v), "success_rate": round(100 * stats.mean(v), 2)} for g, v in sorted(by.items())},
             "usd_per_task": round(sum(r.get("usd", 0) for r in rows) / max(1, len(rows)), 5),
             "steps_per_task": round(sum(r.get("steps", 0) for r in rows) / max(1, len(rows)), 2),
             "modules": sorted({",".join(r.get("modules") or []) for r in rows}),
             "model": sorted({str(r.get("model")) for r in rows}), "effort": sorted({str(r.get("effort")) for r in rows})}
    return stats.report("simuhome", "success rate (%)", "home", point, lo, hi, len(homes), len(per), extra=extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", help="comma-separated run directories or rows.jsonl files (repeated runs of one condition)")
    ap.add_argument("--split")
    ap.add_argument("--out")
    args = ap.parse_args()
    rec = score(args.rows.split(","), args.split)
    if args.out:
        stats.write_score(args.out, rec)
    else:
        print(stats.format_score(rec))
    for g, v in rec["by_group"].items():
        print(f"  {g:18s} {v['success_rate']:5.1f}%  n={v['n']}")


if __name__ == "__main__":
    main()
