"""Per-kind acceptance of a layer-2 module (a fixed step of the method, after the optimizer).

A layer-2 module defines kind(task) -> str (its own grouping of the tasks; '' = no kind). The module is kept only
for the kinds where the runs WITH it scored higher than the runs WITHOUT it, on training and dev games; for the other
kinds its hooks return their input unchanged. Test games are never read here.

    SCI_OUT=<dir> python accept.py --module <l2.py> --base <layer-1 runs> --with <layer-1+2 runs> --out <l2_gated.py> [--min-gain 0]

The runs are tags under $SCI_OUT (training and dev games, the same games on both sides). The grouping function is the
module's kind(task), or _kind(task) if it has no kind (the paper's layer-2 module was learned before kind became a
requirement and happened to define _kind).
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

OUT = os.environ.get("SCI_OUT") or sys.exit("set SCI_OUT to the directory the games were written to")


def rows(run):
    return [json.loads(l) for l in open(os.path.join(OUT, run, "rows.jsonl"))]


def task_of(game, cache={}):
    """The task sentence of a game (the same in every run): read from any recorded trace."""
    if game not in cache:
        for d in sorted(os.listdir(OUT)):
            p = os.path.join(OUT, d, game.replace("/", "__"), "trace.jsonl")
            if os.path.exists(p):
                cache[game] = json.loads(open(p).readline())["obs"].split("\n\n")[0].replace("Your task: ", "")
                break
    return cache[game]


def table(kind, base, with_):
    a, b = collections.defaultdict(list), collections.defaultdict(list)
    for runs, d in ((base, a), (with_, b)):
        for run in runs:
            for r in rows(run):
                if not r.get("error"):
                    d[kind(task_of(r["game"]))].append(r["score"])
    return {k: (sum(a[k]) / len(a[k]), sum(b[k]) / len(b[k]), len(a[k]), len(b[k])) for k in sorted(a) if b.get(k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--with", dest="with_", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--json", default="", help="also write the table and the kept kinds to this file")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("l2", args.module)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    name = "kind" if hasattr(m, "kind") else "_kind"
    if not callable(getattr(m, name, None)):
        sys.exit("the module defines neither kind(task) nor _kind(task): per-kind acceptance needs the layer-2 module to group "
                 "the tasks (learn it with the optimizer's --kinds instructions)")
    T = table(getattr(m, name), args.base.split(","), args.with_.split(","))
    keep = [k for k, (x, y, _, _) in T.items() if y - x > args.min_gain]
    print("| kind | game-runs | without | with | difference | kept |\n|---|---|---|---|---|---|")
    for k, (x, y, n1, n2) in T.items():
        print(f"| {k or '(none)'} | {n1} / {n2} | {x:.1f} | {y:.1f} | {y - x:+.1f} | {'yes' if k in keep else 'no'} |")
    if args.json:
        json.dump({"kind_function": name, "min_gain": args.min_gain, "kept": keep, "kinds": {
            k: {"without": x, "with": y, "game_runs_without": n1, "game_runs_with": n2} for k, (x, y, n1, n2) in T.items()}},
            open(args.json, "w"), indent=1)
    if args.out:
        src = open(args.module).read()
        for h in ("system_prompt", "observation", "on_action"):
            src = src.replace(f"def {h}(", f"def _inner_{h}(")
        src += (f"\n\n# Per-kind acceptance (accept.py, not the optimizer): the module is applied only to the kinds of task where\n"
                f"# the runs with it scored higher than the runs without it on training and dev games.\nKEEP = {keep!r}\n"
                f"def _on(ctx):\n    return {name}(getattr(ctx, 'task', '')) in KEEP\n")
        for h, default in (("system_prompt", "text"), ("observation", "text"), ("on_action", "None")):
            if f"def _inner_{h}(" in src:
                arg = "action" if h == "on_action" else "text"
                src += f"def {h}({arg}, ctx):\n    return _inner_{h}({arg}, ctx) if _on(ctx) else {default if h == 'on_action' else arg}\n"
        open(args.out, "w").write(src)
        print(f"\nwrote {args.out}: kept {keep}")


if __name__ == "__main__":
    main()
