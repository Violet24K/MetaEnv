"""Collect the scores of finished runs into one table.

    python -m metaenv.summary [--name paper]

Reads $METAENV_RUNS/<benchmark>/<name>/score.json and prints the scores next to the numbers of the paper (Table 1).
"""

import argparse
import json
import os

from . import BENCHMARKS, config

PAPER = {"webharbor": 72.4, "androidworld": 51.3, "officebench": 56.5, "starcraft2": 33.3, "tau2bench": 74.5,
         "scienceworld": 76.3, "simuhome": 72.0, "ebalfred": 81.7}
TITLE = {"webharbor": "WebHarbor", "androidworld": "AndroidWorld", "officebench": "OfficeBench",
         "starcraft2": "StarCraft II", "tau2bench": "tau2-bench", "scienceworld": "ScienceWorld",
         "simuhome": "SimuHome", "ebalfred": "EB-ALFRED"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="paper", help="run name (paper, smoke, or the --name given to metaenv.run)")
    args = ap.parse_args(argv)
    print(f"| Benchmark | Metric | MetaEnv (this run: {args.name}) | 95% CI | Tasks | Paper |")
    print("|---|---|---|---|---|---|")
    for b in BENCHMARKS:
        base = os.path.join(config.runs_dir(), b, args.name)
        p = os.path.join(base, "score.json")
        if not os.path.exists(p):
            print(f"| {TITLE[b]} | | not run | | | {PAPER[b]:.1f} |")
            continue
        s = json.load(open(p))
        print(f"| {TITLE[b]} | {s['metric']} | {s['score']:.1f} | [{s['ci95'][0]:.1f}, {s['ci95'][1]:.1f}] | "
              f"{s['n_tasks']} | {PAPER[b]:.1f} |")
    if args.name == "smoke":
        print("\nSmoke runs use 1-2 tasks: their scores only show that the pipeline works.")


if __name__ == "__main__":
    main()
