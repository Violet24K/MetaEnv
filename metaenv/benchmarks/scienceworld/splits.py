"""The split files of splits/scienceworld: how they are made, and a check against the installed simulator.

A game is "<task>/<variation>". ScienceWorld ships, for each of its 30 tasks, a list of train, dev and test
variations (get_variations_train / _dev / _test, in ascending order). Our splits pick a few of each by position:

    trainA60.json   the first and the middle train variation of every task          (positions 0 and n // 2)
    dev60.json      the first and the last dev variation                            (positions 0 and n - 1)
    test90.json     the first, the middle and the last test variation               (positions 0, n // 2, n - 1)
    test_b.json     the same three positions among the test variations that are NOT in test90.json
                    (duplicates dropped; four tasks have only 1 or 2 variations left, hence 85 games, not 90)

    python splits.py --make <dir>      write the four files into <dir>
    python splits.py --check <dir>     compare <dir>'s files with what --make produces; start one game

Runs in the benchmark's environment (needs the scienceworld package and Java).
"""
import argparse
import json
import os
import sys


def picks(xs, positions):
    out = []
    for p in positions:
        if xs and xs[p] not in out:
            out.append(xs[p])
    return sorted(out)


def make():
    from scienceworld import ScienceWorldEnv
    env = ScienceWorldEnv("", envStepLimit=100)
    S = {"trainA60": [], "dev60": [], "test90": [], "test_b": []}
    try:
        for task in sorted(env.get_task_names()):
            env.load(task, 0, "easy")
            tr, dev, te = (sorted(f()) for f in (env.get_variations_train, env.get_variations_dev, env.get_variations_test))
            a = picks(te, (0, len(te) // 2, -1))
            rest = [v for v in te if v not in a]
            for name, vs in (("trainA60", picks(tr, (0, len(tr) // 2))), ("dev60", picks(dev, (0, -1))), ("test90", a),
                             ("test_b", picks(rest, (0, len(rest) // 2, -1)))):
                S[name] += [f"{task}/{v}" for v in vs]
        env.load("boil", 0, "easy")
        obs, info = env.reset()
        assert info["taskDesc"] and info["valid"], "the simulator did not start a game"
    finally:
        env.close()
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--make", metavar="DIR")
    ap.add_argument("--check", metavar="DIR")
    ap.add_argument("--version-file", help="with --check: record the installed scienceworld version here")
    args = ap.parse_args()
    S = make()
    if args.make:
        os.makedirs(args.make, exist_ok=True)
        for name, games in S.items():
            with open(os.path.join(args.make, name + ".json"), "w") as f:
                json.dump(games, f)
            print(f"{name}.json: {len(games)} games")
    if args.check:
        bad = 0
        for name, games in S.items():
            have = json.load(open(os.path.join(args.check, name + ".json")))
            same = sorted(have) == sorted(games)
            bad += not same
            print(f"{name}.json: {len(have)} games, {'as generated' if same else 'DIFFERS from what this simulator version generates'}")
        every = {g for games in S.values() for g in games}
        for f in sorted(os.listdir(args.check)):
            if f.startswith("smoke_") and f.endswith(".json"):
                part = "trainA60" if "train" in f else "dev60" if "dev" in f else "test_b" if "test_b" in f else "test90"
                ok = set(json.load(open(os.path.join(args.check, f)))) <= set(S[part])
                bad += not ok
                print(f"{f}: {'subset of ' + part if ok else 'NOT a subset of ' + part}")
        assert len(every) == sum(len(g) for g in S.values()), "the splits overlap"
        if bad:
            sys.exit("the split files do not match this version of ScienceWorld (expected scienceworld==1.2.3)")
        if args.version_file:
            from importlib.metadata import version
            with open(args.version_file, "w") as f:
                f.write(f"scienceworld=={version('scienceworld')} (PyPI)\n")
        print("simulator ok")


if __name__ == "__main__":
    main()
