"""Win rate on the evaluation games, with a 95% bootstrap interval over game environments.

    python -m metaenv.benchmarks.starcraft2.score <rows.jsonl | directory of <game>/result.json> [--out score.json]

Rows are the result.json records of runner.py (fields used: opp, map, difficulty, win, result, error).

Metric (as in the paper): games won / games played. A draw (Result.Tie) and a game stopped at the game-time limit
count as not won. Rows against the source opponent race and rows with an `error` (a game that was abandoned: LLM
errors, game budget) are left out, as in the research summary.

Interval: the unit is the game environment (opponent race x map x difficulty). Whole environments are resampled
10,000 times (seed 0) and the pooled rate wins / games is recomputed (metaenv.stats.bootstrap_cluster), so that the
estimate and its interval are the same statistic. Environments have 1 to 4 games each; the unweighted mean of the
per-environment win rates (metaenv.stats.bootstrap_mean) is therefore a different number and is reported next to it
as `mean_over_environments`.
"""
import argparse
import collections
import glob
import json
import os

from metaenv import stats


def load_rows(path):
    if os.path.isdir(path):
        return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(path, "*", "result.json")))]
    return [json.loads(line) for line in open(path) if line.strip()]


def compute(rows, source_opp="Zerg"):
    envs, kept, errors, by_diff = collections.defaultdict(list), [], [], collections.defaultdict(lambda: [0, 0])
    for x in rows:
        if x["opp"] == source_opp:
            continue
        if x.get("error"):
            errors.append(x.get("game") or f"{x['opp']}_{x['map']}_{x['difficulty']}")
            continue
        envs[(x["opp"], x["map"], x["difficulty"])].append(float(x["win"]))
        by_diff[x["difficulty"]][0] += bool(x["win"])
        by_diff[x["difficulty"]][1] += 1
        kept.append(x)
    if not kept:
        raise SystemExit("no evaluation rows to score")
    point, lo, hi = stats.bootstrap_cluster(envs)
    m, mlo, mhi = stats.bootstrap_mean([sum(v) / len(v) for v in envs.values()])
    extra = {
        "wins": sum(bool(x["win"]) for x in kept), "games": len(kept),
        "draws": sum(x.get("result") == "Result.Tie" for x in kept),
        "stopped_at_time_limit": sum(bool(x.get("timeout")) for x in kept),
        "by_difficulty": {d: f"{w}/{n}" for d, (w, n) in sorted(by_diff.items())},
        "error_rows_excluded": errors,
        "mean_over_environments": {"score": round(100 * m, 2), "ci95": [round(100 * mlo, 2), round(100 * mhi, 2)]},
    }
    return stats.report("starcraft2", "win rate (%)", "game environment", point, lo, hi, n_units=len(envs),
                        n_tasks=len(kept), extra=extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", help="a .jsonl file of result rows, or a directory with <game>/result.json")
    ap.add_argument("--source-opp", default="Zerg", help="opponent race of the source games (never scored)")
    ap.add_argument("--out", help="write the score record here")
    args = ap.parse_args()
    rec = compute(load_rows(args.rows), args.source_opp)
    if args.out:
        stats.write_score(args.out, rec)
    else:
        print(stats.format_score(rec))
    print(f"  wins {rec['wins']} / games {rec['games']} (draws {rec['draws']}, stopped at the time limit "
          f"{rec['stopped_at_time_limit']}); by difficulty {rec['by_difficulty']}")
    print(f"  unweighted mean over environments: {rec['mean_over_environments']['score']:.1f} "
          f"{rec['mean_over_environments']['ci95']}")
    if rec["error_rows_excluded"]:
        print(f"  excluded error rows: {rec['error_rows_excluded']}")


if __name__ == "__main__":
    main()
