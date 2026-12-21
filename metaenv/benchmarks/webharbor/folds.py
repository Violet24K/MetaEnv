"""The two site folds: a domain-balanced split of the 56 usable WebHarbor sites.

    python -m metaenv.benchmarks.webharbor.folds             # print the split made from pool.txt and site_domains.json
    python -m metaenv.benchmarks.webharbor.folds --check     # compare it with the tracked splits/webharbor/folds.json

Rule (seed 0): sort the pool; group the sites by domain (site_domains.json); go through the domains in alphabetical
order, shuffle each domain's sites with one random.Random(0) shared by all domains, and deal the sites alternately
to folds A and B with a counter that runs on across domains. The folds are then sorted.

Needs only the standard library (no benchmark environment).
"""

import argparse
import json
import random
import sys
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[3] / "splits" / "webharbor"


def domain_of(site, domains):
    for key, d in domains.items():
        if not key.startswith("_") and isinstance(d, dict) and site in d.get("sites", []):
            return key
    return "other"


def split(pool, domains, seed=0):
    by = {}
    for s in sorted(pool):
        by.setdefault(domain_of(s, domains), []).append(s)
    rng, f, k = random.Random(seed), {"A": [], "B": []}, 0
    for d in sorted(by):
        ss = by[d][:]
        rng.shuffle(ss)
        for s in ss:
            f["AB"[k % 2]].append(s)
            k += 1
    return {k: sorted(v) for k, v in f.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(SPLITS / "pool.txt"))
    ap.add_argument("--domains", default=str(SPLITS / "site_domains.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="exit 1 unless the result equals splits/webharbor/folds.json")
    args = ap.parse_args()
    pool = [l.strip() for l in Path(args.pool).read_text().splitlines() if l.strip()]
    f = split(pool, json.loads(Path(args.domains).read_text()), args.seed)
    if args.check:
        same = f == json.loads((SPLITS / "folds.json").read_text())
        print("folds.json reproduced" if same else "DIFFERENT from folds.json", {k: len(v) for k, v in f.items()})
        sys.exit(0 if same else 1)
    print(json.dumps(f, indent=1))


if __name__ == "__main__":
    main()
