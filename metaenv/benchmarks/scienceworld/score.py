"""The paper's ScienceWorld metric, the development acceptance rule, and the bootstrap interval.

Metric: the simulator's final score of a game, 0-100 with partial credit for sub-goals; a negative final score (the
simulator's mark for a task failed for good) counts 0 (the runner already stores it as 0). A game (task variation)
that was played several times scores the mean of its runs. The reported number is the mean over games; the 95%
interval resamples games (10,000 resamples, seed 0). Rows with an error (a game that could not be played) are left
out, as in the research summary; a finished pipeline run has none.

Offline use, on any rows.jsonl files written by runner.py (standard library only):

    python -m metaenv.benchmarks.scienceworld.score <rows.jsonl> [<rows.jsonl> ...] [--json score.json]
"""
import argparse
import json
import os

from metaenv import stats


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def per_game(rows):
    """{game: mean score over its runs, on the 0-100 scale}; error rows are left out."""
    return stats.per_task_mean([r for r in rows if not r.get("error")], lambda r: r["game"], lambda r: max(0, r["score"]))


def mean_score(rows):
    """Mean over games of the game's mean over runs (0-100)."""
    g = per_game(rows)
    return stats.mean(g.values())


def dev_rule(candidate_rows, base_rows):
    """A module goes to test only if it scores higher on the dev games than what it is added to."""
    cand, base = mean_score(candidate_rows), mean_score(base_rows)
    return {"candidate": round(cand, 2), "added_to": round(base, 2), "accepted": cand > base}


def score(rows, extra=None):
    ok = [r for r in rows if not r.get("error")]
    games = per_game(rows)
    point, lo, hi = stats.bootstrap_mean([v / 100 for v in games.values()])
    runs = {}
    for r in ok:
        runs[r["game"]] = runs.get(r["game"], 0) + 1
    n = max(1, len(ok))
    info = {"runs_per_game": sorted(set(runs.values())), "game_runs": len(ok), "error_rows": len(rows) - len(ok),
            "completed_pct": round(100 * sum(bool(r["completed"]) for r in ok) / n, 1),
            "usd_per_game": round(sum(r["usd"] for r in ok) / n, 5),
            "hook_errors": sum(r.get("n_hook_errors", 0) for r in ok),
            "modules": sorted({",".join(os.path.basename(m) for m in r.get("modules", "").split(",")) for r in ok})}
    info.update(extra or {})
    return stats.report("scienceworld", "mean score (0-100, partial credit)", "task variation", point, lo, hi,
                        n_units=len(games), n_tasks=len(games), extra=info)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", nargs="+", help="rows.jsonl files of the test runs to pool")
    ap.add_argument("--json", help="write the score record here")
    args = ap.parse_args()
    rec = score(read_rows(args.rows))
    if args.json:
        stats.write_score(args.json, rec)
    else:
        print(stats.format_score(rec))
    print(json.dumps({k: rec[k] for k in ("runs_per_game", "game_runs", "error_rows", "completed_pct", "usd_per_game",
                                          "hook_errors", "modules")}))


if __name__ == "__main__":
    main()
