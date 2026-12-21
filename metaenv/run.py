"""Run MetaEnv on one benchmark, from nothing to the score reported in the paper.

    python -m metaenv.run --benchmark scienceworld                 # all stages, paper settings
    python -m metaenv.run --benchmark scienceworld --smoke         # all stages on 1-2 tasks with the smallest budget
    python -m metaenv.run --benchmark scienceworld --list-stages
    python -m metaenv.run --benchmark scienceworld --stage evaluate,score      # rerun chosen stages
    python -m metaenv.run --benchmark scienceworld --from-stage layer2         # rerun from a stage to the end

The four steps of the method map to stages that every benchmark names the same way:

    collect      Step 1    run the unadapted agent on the source / development data, keep trajectories and feedback
    layer1       Steps 2-3 extract general experience from those runs; construct the general module and
                           revise it through local execution checks
    collect_l1   Step 1'   run the agent with the general module on the same data
    layer2       Steps 2-3 extract environment-specific experience from those runs; construct the specific module
    select       Step 3    the benchmark's selection rule (which never reads test outcomes)
    evaluate     Step 4    freeze the backbone, deploy the adapter, run the test set
    score                  the paper's metric with a bootstrap 95% confidence interval

A finished stage is recorded in <run directory>/state.json and skipped the next time, unless it is named with
--stage / --from-stage or --force is given. The run directory is $METAENV_RUNS/<benchmark>/<name> (name: "paper",
or "smoke" with --smoke, or --name).
"""

import argparse
import importlib
import json
import os
import shlex
import subprocess
import sys
import time

from . import BENCHMARKS, config


class Context:
    """What a stage function receives."""

    def __init__(self, benchmark, cfg, run_dir):
        self.benchmark, self.cfg, self.run_dir = benchmark, cfg, run_dir
        self.smoke = cfg["smoke"]
        self.repo = config.REPO
        self.data = os.path.join(config.data_dir(), benchmark)
        self.splits = os.path.join(config.REPO, "splits", benchmark)
        self.code = os.path.join(config.REPO, "metaenv", "benchmarks", benchmark)
        self.usage_log = os.path.join(run_dir, "usage.jsonl")

    def path(self, *parts, mkdir=False):
        p = os.path.join(self.run_dir, *parts)
        if mkdir:
            os.makedirs(p, exist_ok=True)
        return p

    def python(self):
        """Command prefix for the benchmark's own Python environment (configs/<benchmark>.yaml: env)."""
        env = self.cfg.get("env") or {}
        override = os.environ.get(f"METAENV_PYTHON_{self.benchmark.upper()}") or env.get("python")
        if override:
            return shlex.split(override)
        if env.get("conda"):
            return ["conda", "run", "--no-capture-output", "-n", env["conda"], "python"]
        return [sys.executable]

    def env(self, extra=None):
        e = dict(os.environ)
        e["PYTHONPATH"] = self.repo + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
        e["PYTHONNOUSERSITE"] = "1"
        e["METAENV_USAGE_LOG"] = self.usage_log
        e["METAENV_DATA"], e["METAENV_RUNS"] = config.data_dir(), config.runs_dir()
        e.update({k: str(v) for k, v in (extra or {}).items()})
        return e

    def run(self, argv, env=None, cwd=None, check=True, python=True, log=None):
        """Run a script in the benchmark's environment. `argv[0]` is a script path or `-m`."""
        cmd = (self.python() if python else []) + [str(a) for a in argv]
        print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        if log:
            with open(log, "a") as f:
                return subprocess.run(cmd, env=self.env(env), cwd=cwd or self.repo, check=check, stdout=f,
                                      stderr=subprocess.STDOUT)
        return subprocess.run(cmd, env=self.env(env), cwd=cwd or self.repo, check=check)

    def spent(self):
        total = calls = 0
        if os.path.exists(self.usage_log):
            for line in open(self.usage_log):
                try:
                    total += json.loads(line)["usd"]
                    calls += 1
                except (ValueError, KeyError):
                    pass
        return total, calls


def load_pipeline(benchmark):
    return importlib.import_module(f"metaenv.benchmarks.{benchmark}.pipeline")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m metaenv.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    ap.add_argument("--config", help="default: configs/<benchmark>.yaml")
    ap.add_argument("--smoke", action="store_true", help="1-2 tasks and the smallest adaptation budget")
    ap.add_argument("--stage", help="comma-separated stages to (re)run; default: all that are not done")
    ap.add_argument("--from-stage", help="(re)run this stage and every later one")
    ap.add_argument("--force", action="store_true", help="rerun stages even if recorded as done")
    ap.add_argument("--name", help="run directory name (default: paper, or smoke with --smoke)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config entry, e.g. evaluate.runs=1")
    ap.add_argument("--list-stages", action="store_true")
    args = ap.parse_args(argv)

    pipe = load_pipeline(args.benchmark)
    names = list(pipe.STAGES)
    if args.list_stages:
        for n in names:
            print(f"{n:12s} {(pipe.STAGES[n].__doc__ or '').strip().splitlines()[0] if pipe.STAGES[n].__doc__ else ''}")
        return 0

    config.load_dotenv()
    cfg = config.load(args.benchmark, args.config, args.smoke, args.set)
    run_dir = os.path.join(config.runs_dir(), args.benchmark, args.name or ("smoke" if args.smoke else "paper"))
    os.makedirs(run_dir, exist_ok=True)
    ctx = Context(args.benchmark, cfg, run_dir)
    with open(ctx.path("config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    state_path = ctx.path("state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    if args.stage:
        chosen = [s.strip() for s in args.stage.split(",")]
        forced = set(chosen)
    elif args.from_stage:
        if args.from_stage not in names:
            ap.error(f"unknown stage {args.from_stage!r}; stages: {', '.join(names)}")
        chosen = names[names.index(args.from_stage):]
        forced = set(chosen)
    else:
        chosen, forced = names, set(names) if args.force else set()
    unknown = [s for s in chosen if s not in names]
    if unknown:
        ap.error(f"unknown stage(s) {unknown}; stages: {', '.join(names)}")
    if not os.environ.get("OPENAI_API_KEY"):
        print("warning: OPENAI_API_KEY is not set (export it or put it in .env)", file=sys.stderr)

    t_all = time.time()
    for n in names:
        if n not in chosen:
            continue
        if state.get(n, {}).get("done") and n not in forced:
            print(f"== {args.benchmark}: stage {n} already done, skipping (use --stage {n} to rerun)", flush=True)
            continue
        print(f"== {args.benchmark}: stage {n}", flush=True)
        t0, before = time.time(), ctx.spent()[0]
        pipe.STAGES[n](ctx)
        state[n] = {"done": True, "seconds": round(time.time() - t0, 1), "usd": round(ctx.spent()[0] - before, 4),
                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(state_path, "w") as f:
            json.dump(state, f, indent=1)
    total, calls = ctx.spent()
    print(f"== {args.benchmark}: {time.time() - t_all:.0f}s this invocation; "
          f"estimated API spend of the run so far ${total:.2f} over {calls} calls ({run_dir})")
    score = ctx.path("score.json")
    if os.path.exists(score):
        from .stats import format_score
        print(format_score(json.load(open(score))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
