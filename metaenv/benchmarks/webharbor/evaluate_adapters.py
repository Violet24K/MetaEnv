"""Run generated adapters on ALL tasks of their site and attach the result to each episode.json.

Used on SOURCE-fold sites only, where tasks and check results may be read: it gives the second set of source
trajectories (agent with the site's adapter) next to the unadapted run. The unadapted agent (adapter none) is run
with the same repeats per site unless its run directory already exists (the `collect` stage writes repeat 0).

    python evaluate_adapters.py --tags amtrak_noexp ryanair_noexp --repeats 1 --task-model gpt-6-luna
"""

import argparse
import json
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import EPISODES, OUT, RUNS, all_tasks  # noqa: E402
from results import avg_score, avg_steps, needs_rerun  # noqa: E402


def infra_failed(run_dir):
    """Task ids of a run that never really ran: harness errors, crashes before the first step, budget cut-offs."""
    f = Path(run_dir) / "summary.json"
    if not f.exists():
        return []
    # a task that hit the wall-clock limit is not infrastructure: an adapter action may hang
    return [r["task_id"] for r in json.loads(f.read_text())["results"]
            if needs_rerun(r) and "TimeoutError" not in str(r.get("termination"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="episode tags under <run>/episodes/")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--task-model", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--format-retries", type=int, default=2)
    ap.add_argument("--task-timeout", type=float, default=900)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--budget", type=float, default=1.0, help="USD cap per run")
    ap.add_argument("--replica-base", type=int, default=1,
                    help="first site replica used; give concurrent eval_all calls on the same site disjoint ranges")
    args = ap.parse_args()

    eps = {t: json.loads((EPISODES / t / "episode.json").read_text()) for t in args.tags}
    sites_needed = sorted({e["site"] for e in eps.values()})
    jobs = [(s, "none", f"base_{s}_r{k}") for s in sites_needed for k in range(args.repeats)]
    jobs += [(e["site"], f"auto.{t}", f"adapted_{t}_r{k}") for t, e in eps.items() if e.get("code")
             for k in range(args.repeats)]

    slots = queue.Queue()  # one replica range per worker: concurrent runs never share site replicas
    for k in range(args.parallel):
        slots.put(args.replica_base + args.shards * k)

    def run(job):
        site, module, tag = job
        d = RUNS / tag / f"{args.task_model}_{args.effort}_{module}"
        # a cached run with infrastructure failures is run again (once per call), not reused
        if not (d / "summary.json").exists() or infra_failed(d):
            off = slots.get()
            try:
                subprocess.run([sys.executable, str(HERE / "runner.py"), "--sites", site, "--task-ids", *all_tasks(site),
                                "--model", args.task_model, "--effort", args.effort, "--max-steps", str(args.max_steps),
                                "--format-retries", str(args.format_retries), "--task-timeout", str(args.task_timeout),
                                "--adapter", module, "--shards", str(args.shards),
                                "--replica-offset", str(off), "--budget", str(args.budget), "--tag", tag],
                               cwd=HERE, capture_output=True, text=True)
            finally:
                slots.put(off)
        return d

    with ThreadPoolExecutor(args.parallel) as ex:
        dirs = dict(zip(jobs, ex.map(run, jobs)))

    def summarize(site, runs):
        tasks = all_tasks(site)
        chk, per = avg_score(runs, tasks)
        errors = sum(len(infra_failed(r)) for r in runs)  # these tasks count as 0 in `check`
        return {"n_tasks": len(tasks), "check": round(chk, 4), "steps": round(avg_steps(runs, tasks), 2),
                "tasks": per, "runs": [str(r.relative_to(OUT)) for r in runs], "harness_errors": errors}

    base = {s: summarize(s, [d for (site, m, _), d in dirs.items() if site == s and m == "none"]) for s in sites_needed}
    for t, e in eps.items():
        b = base[e["site"]]
        if e.get("code"):
            r = summarize(e["site"], [d for (site, m, _), d in dirs.items() if m == f"auto.{t}"])
        else:
            r = dict(b, unchanged=True)
        r.update(base_check=b["check"], base_steps=b["steps"], base_runs=b["runs"])
        e["eval"] = r
        (EPISODES / t / "episode.json").write_text(json.dumps(e, indent=2))
        print(f"{t:36s} check {r['check']:.3f} (base {b['check']:.3f}, {r['check'] - b['check']:+.3f})  "
              f"steps {r['steps']:.1f} (base {b['steps']:.1f})  infra_failures {r['harness_errors']}"
              + ("  [no adapter]" if r.get("unchanged") else "")
              + ("  << NOT VALID: rerun" if r["harness_errors"] or b["harness_errors"] else ""), flush=True)


if __name__ == "__main__":
    main()
