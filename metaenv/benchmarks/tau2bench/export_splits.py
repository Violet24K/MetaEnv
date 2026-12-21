"""Write (or check) the task-id lists in splits/tau2bench/ from upstream's own split files.

    python export_splits.py --src <upstream checkout> --splits splits/tau2bench            # write
    python export_splits.py --src <upstream checkout> --splits splits/tau2bench --check    # compare, exit 1 on a difference

<domain>_<split>.json is the `train` / `test` list of data/tau2/domains/<domain>/split_tasks.json, unchanged and in
upstream's order. smoke_<domain>_<split>.json (airline only) is the first two ids of that list.
"""
import argparse
import json
import os
import sys

DOMAINS = ("airline", "retail", "telecom")
SMOKE_DOMAIN, SMOKE_N = "airline", 2


def lists(src):
    out = {}
    for d in DOMAINS:
        up = json.load(open(os.path.join(src, "data", "tau2", "domains", d, "split_tasks.json")))
        for split in ("train", "test"):
            out[f"{d}_{split}.json"] = [str(x) for x in up[split]]
            if d == SMOKE_DOMAIN:
                out[f"smoke_{d}_{split}.json"] = [str(x) for x in up[split]][:SMOKE_N]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    bad = []
    for name, ids in lists(args.src).items():
        p = os.path.join(args.splits, name)
        if args.check:
            if not os.path.exists(p) or json.load(open(p)) != ids:
                bad.append(name)
        else:
            os.makedirs(args.splits, exist_ok=True)
            with open(p, "w") as f:
                json.dump(ids, f, indent=0, ensure_ascii=False)
                f.write("\n")
    if bad:
        print("splits differ from upstream:", ", ".join(bad))
        return 1
    print("splits", "match upstream" if args.check else "written", "(train/test: " + ", ".join(
        f"{d} {len(lists(args.src)[d + '_train.json'])}/{len(lists(args.src)[d + '_test.json'])}" for d in DOMAINS) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
