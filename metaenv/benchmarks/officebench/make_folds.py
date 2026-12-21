"""Split OfficeBench task templates into two folds by workflow type.

A task template (tasks/<id>, with its subtask variants) is described by the kinds of artifacts its checks inspect:
answer (a returned answer), xlsx, docx, pdf, jpg, ics (calendar), email, txt. Templates with the same set form one
workflow family (e.g. "docx+email", "ics+xlsx"); a family is never divided. Families are assigned largest first to
the fold with fewer subtasks. Both folds use the same 9 apps: what is held out is the workflow family, not the app.

This is the only place where the task files' check definitions are read to prepare a run, and only the kinds of
artifact are taken from them. Deterministic (no random numbers); splits/officebench/folds.json is its output for
the pinned upstream commit.

    python make_folds.py --source SRC --out folds.json
"""

import argparse
import collections
import glob
import json
import os
import re

ALIAS = {"doc": "docx", "eml": "email", "png": "jpg"}


def family(configs):
    kinds = set()
    for c in configs:
        for e in c["evaluation"]:
            a = e["args"]
            f = str(a.get("file", ""))
            m = re.search(r"\.(\w+)$", f)
            if e["function"] == "evaluate_exact_match" or f.endswith("answer.txt"):
                kinds.add("answer")
            elif a.get("doc_type"):
                kinds.add(ALIAS.get(a["doc_type"], a["doc_type"]))
            elif m:
                kinds.add(ALIAS.get(m.group(1), m.group(1)))
    return "+".join(sorted(kinds)) or "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="the OfficeBench source tree (scripts/setup/officebench.sh)")
    ap.add_argument("--out", required=True, help="file to write")
    args = ap.parse_args()
    tasks = collections.defaultdict(dict)
    for p in glob.glob(os.path.join(os.path.realpath(args.source), "tasks", "*", "subtasks", "*.json")):
        tasks[p.split(os.sep)[-3]][os.path.basename(p)[:-5]] = json.load(open(p))
    fams = collections.defaultdict(list)
    for t, c in tasks.items():
        fams[family(c.values())].append(t)
    size = {f: sum(len(tasks[t]) for t in ts) for f, ts in fams.items()}
    folds = {"A": [], "B": []}
    for f in sorted(fams, key=lambda f: (-size[f], f)):
        k = min("AB", key=lambda x: (sum(size[g] for g in folds[x]), x))
        folds[k].append(f)
    key = lambda t: tuple(map(int, t.split("-")))  # noqa: E731
    out = {k: {"families": sorted(v), "tasks": sorted((t for f in v for t in fams[f]), key=key)} for k, v in folds.items()}
    json.dump(out, open(args.out, "w"), indent=1)
    for k, v in out.items():
        n = collections.Counter(t[0] for t in v["tasks"] for _ in tasks[t])
        print(k, len(v["tasks"]), "templates,", sum(n.values()), "subtasks; by number of apps", dict(sorted(n.items())),
              "| families:", ", ".join(f"{f}({size[f]})" for f in v["families"]))


if __name__ == "__main__":
    main()
