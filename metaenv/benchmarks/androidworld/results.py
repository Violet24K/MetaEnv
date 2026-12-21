"""Read and summarize an AndroidWorld run directory written by run_parallel.sh.

    python results.py <run dir>                 # success rate overall, by difficulty and by tag
    python results.py <run dir> --infra-failed  # print tasks whose episode raised an exception (comma list)
                                                # and move their checkpoints to <run dir>/infra_failed/
    python results.py <run dir> --missing A,B,C # print the tasks of the comma list that have no result yet

An episode with exception_info did not run to the end: in practice the emulator died or adb lost it,
and run.py then skips every remaining task of that shard. Those are reruns, not agent failures.
Needs the android_world package on PYTHONPATH (the checkpoints are pickles of its classes); AW_SRC names the
upstream source directory for the task metadata.
"""

import argparse
import collections
import glob
import gzip
import json
import os
import pickle
import shutil
import sys


def load(run_dir):
    """`dir` or `dirA+dirB+...` (e.g. runs with different task seeds). Each row has the task and its instance seed."""
    rows = []
    for d in str(run_dir).split("+"):
        for f in sorted(glob.glob(os.path.join(d, "ckpt_*", "*.pkl.gz"))):
            for e in pickle.load(gzip.open(f)):
                rows.append({"task": e["task_template"], "seed": e.get("seed"), "success": float(e["is_successful"] or 0),
                             "steps": e["episode_length"], "exception": e["exception_info"], "file": f,
                             "episode": e})
    return rows


def task_meta():
    """task -> (difficulty, tags) from the upstream task metadata."""
    path = os.path.join(os.environ.get("AW_SRC", ""), "android_world", "task_metadata.json")
    if not os.path.exists(path):
        return {}
    return {m["task_name"]: (m.get("difficulty", "?"), m.get("tags", [])) for m in json.load(open(path))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--infra-failed", action="store_true")
    ap.add_argument("--missing", help="comma list of tasks: print those without a result in run_dir")
    args = ap.parse_args()
    rows = load(args.run_dir)
    if args.missing is not None:
        have = {r["task"] for r in rows if r["exception"] is None}
        print(",".join(t for t in args.missing.split(",") if t and t not in have))
        return
    if args.infra_failed:
        bad = [r for r in rows if r["exception"] is not None]
        dest = os.path.join(args.run_dir, "infra_failed")
        os.makedirs(dest, exist_ok=True)
        for r in bad:
            shutil.move(r["file"], os.path.join(dest, os.path.basename(os.path.dirname(r["file"])) + "_" +
                                                os.path.basename(r["file"])))
        print(",".join(sorted({r["task"] for r in bad})))
        return
    meta = task_meta()
    ok = [r for r in rows if r["exception"] is None]
    print(f"{len(rows)} episodes, {len(rows) - len(ok)} infra failures (excluded)")
    if not ok:
        return
    print(f"success {sum(r['success'] for r in ok) / len(ok):.3f} ({sum(r['success'] for r in ok):.0f}/{len(ok)}), "
          f"mean steps {sum(r['steps'] for r in ok) / len(ok):.1f}")
    groups = collections.defaultdict(list)
    for r in ok:
        d, tags = meta.get(r["task"], ("?", []))
        groups["difficulty=" + d].append(r)
        for t in tags:
            groups["tag=" + t].append(r)
    for k in sorted(groups):
        g = groups[k]
        print(f"  {k:32s} {sum(r['success'] for r in g) / len(g):.3f}  (n={len(g)})")


if __name__ == "__main__":
    sys.exit(main())
