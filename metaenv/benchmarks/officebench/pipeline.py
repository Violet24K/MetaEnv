"""MetaEnv on OfficeBench: stages of `python -m metaenv.run --benchmark officebench`.

The 300 task instances are split into folds A and B by workflow family (splits/officebench/folds.json). The modules
deployed on a fold are built only from episodes of the other fold, in both directions; the score is over all 300.

Run directory:
    episodes/<tag>/<task>/<subtask>/   one episode: result.json, env_history.json, llm_history.json, trace.json,
                                       testbed/ (the container's files at the end)
    episodes/logs/                     worker and optimizer logs
    rows/<tag>.jsonl                   the result rows of a run, one line per episode
    mods/<fold>/l1.py, l2.py           the modules deployed on <fold> (.json: changes and cost; _transcript.json;
                                       episodes_l<k>.pkl: what the optimizer was given)
    adapter.json, score.json

Run tags (the names of the research runs): base, base2 = unadapted agent, all instances; l1<X>_tr = Layer 1 of fold
X on its source fold (the other one); l12<X>_r<i> = Layer 1 + Layer 2 of fold X on fold X, repeat i.

This file runs in the main environment (standard library, PyYAML, metaenv.*); the runner and the optimizer run in the
benchmark's environment through ctx.run.
"""

import concurrent.futures
import json
import os

from metaenv import stats

from . import score as ob_score

FOLDS = ("A", "B")
OTHER = {"A": "B", "B": "A"}


def _source(ctx):
    src = ctx.cfg.get("source") or os.path.join(ctx.data, "source")
    if not os.path.isdir(os.path.join(src, "tasks")):
        raise SystemExit(f"OfficeBench source not found at {src}: run scripts/setup/officebench.sh")
    return src


def _folds_file(ctx):
    return os.path.join(ctx.splits, ctx.cfg["split"]["folds"])


def _tasks(ctx, fold=None):
    """Task ids of the run restricted to `fold` (None: both folds), or None when nothing is restricted."""
    only = ctx.cfg["split"].get("tasks")
    if not only:
        return None
    return sorted(t for f in ([fold] if fold else FOLDS) for t in only.get(f, []))


def _instances(ctx, fold=None):
    """(task, subtask) pairs an agent run on `fold` (None: both) has to produce."""
    folds = json.load(open(_folds_file(ctx)))
    only = _tasks(ctx, fold)
    tasks = [t for f in ([fold] if fold else FOLDS) for t in folds[f]["tasks"] if only is None or t in only]
    src = _source(ctx)
    return [(t, p[:-5]) for t in tasks for p in sorted(os.listdir(os.path.join(src, "tasks", t, "subtasks")))
            if p.endswith(".json")]


def _missing(ctx, tag, fold=None):
    return [x for x in _instances(ctx, fold)
            if not os.path.exists(ctx.path("episodes", tag, x[0], x[1], "result.json"))]


def _agent_run(ctx, tag, fold=None, modules=()):
    """One agent run (resumable: episodes that have a result are kept), then its rows file."""
    cfg = ctx.cfg
    argv = [os.path.join(ctx.code, "runner.py"), "--source", _source(ctx), "--out", ctx.path("episodes"),
            "--folds", _folds_file(ctx), "--tag", tag, "--model", cfg["agent"]["model"],
            "--effort", cfg["agent"]["effort"], "--max-iter", cfg["agent"]["max_steps"], "--image", cfg["image"],
            "--container-prefix", f"metaenv-officebench-{os.path.basename(ctx.run_dir)}",
            "--workers", cfg["run"]["workers"], "--budget", cfg["run"]["budget_usd"]]
    if fold:
        argv += ["--fold", fold]
    if _tasks(ctx, fold) is not None:
        argv += ["--tasks", ",".join(_tasks(ctx, fold))]
    if modules:
        argv += ["--module", ",".join(modules)]
    for attempt in range(1 + int(cfg["run"].get("retry_missing", 0))):
        if attempt and not _missing(ctx, tag, fold):
            break
        ctx.run(argv, env={"PYTHONDONTWRITEBYTECODE": "1"})
    rows = ob_score.collect(ctx.path("episodes"), tag, ctx.path("rows", mkdir=True))
    left = _missing(ctx, tag, fold)
    if left:
        print(f"warning: run {tag}: {len(left)} episode(s) without a result (container failure or --budget): "
              + ", ".join("_".join(x) for x in left[:10]), flush=True)
    if not rows:
        raise SystemExit(f"run {tag} produced no episode; see {ctx.path('episodes', 'logs')}")
    return rows


def _module(ctx, fold, layer):
    return ctx.path("mods", fold, f"l{layer}.py")


def _optimize(ctx, layer, runs_of):
    """Build the layer's module for both folds; `runs_of(fold)` = run tags whose source-fold episodes are read."""
    cfg, opt = ctx.cfg, ctx.cfg["optimizer"]
    os.makedirs(ctx.path("episodes", "logs"), exist_ok=True)

    def one(fold):
        argv = [os.path.join(ctx.code, "optimizer.py"), "--source", _source(ctx), "--episodes", ctx.path("episodes"),
                "--folds", _folds_file(ctx), "--out", ctx.path("mods"), "--fold", fold, "--layer", layer,
                "--runs", ",".join(runs_of(fold)), "--model", opt["model"], "--effort", opt["effort"],
                "--max-tool-calls", opt["max_tool_calls"], "--min-tool-calls", opt["min_tool_calls"],
                "--outcome", opt["outcome"], "--max-steps", cfg["agent"]["max_steps"]]
        if layer == 2:
            argv += ["--layer1", _module(ctx, fold, 1)]
        ctx.run(argv, env={"PYTHONDONTWRITEBYTECODE": "1"})
        if not os.path.exists(_module(ctx, fold, layer)):
            raise SystemExit(f"no layer-{layer} module for fold {fold}")

    if opt.get("parallel_folds"):
        with concurrent.futures.ThreadPoolExecutor(len(FOLDS)) as pool:
            for f in [pool.submit(one, fold) for fold in FOLDS]:
                f.result()
    else:
        for fold in FOLDS:
            one(fold)


def collect(ctx):
    """Step 1: run the unadapted upstream agent on every task instance (two runs), keep episodes and outcomes."""
    for tag in ctx.cfg["collect"]["runs"]:
        _agent_run(ctx, tag)


def layer1(ctx):
    """Steps 2-3: per fold, build the general module (Layer 1) from the unadapted runs of the opposite fold."""
    _optimize(ctx, 1, lambda fold: ctx.cfg["collect"]["runs"])


def _l1_tags(ctx, fold):
    n = int(ctx.cfg["collect_l1"]["runs"])
    return [f"l1{fold}_tr" + (str(i) if i > 1 else "") for i in range(1, n + 1)]


def collect_l1(ctx):
    """Step 1': run each fold's Layer 1 module on the opposite (source) fold."""
    for fold in FOLDS:
        for tag in _l1_tags(ctx, fold):
            _agent_run(ctx, tag, fold=OTHER[fold], modules=[_module(ctx, fold, 1)])


def layer2(ctx):
    """Steps 2-3: per fold, build the application-specific module (Layer 2) from the source runs with Layer 1."""
    _optimize(ctx, 2, lambda fold: _l1_tags(ctx, fold))


def select(ctx):
    """Assemble each fold's adapter: its Layer 1 and Layer 2 module (one proposal per module, nothing to choose)."""
    adapter = {}
    for fold in FOLDS:
        adapter[fold] = {"test_fold": fold, "source_fold": OTHER[fold], "modules": [_module(ctx, fold, 1), _module(ctx, fold, 2)]}
        for m in adapter[fold]["modules"]:
            if not os.path.exists(m):
                raise SystemExit(f"missing module {m}: run the stages layer1 and layer2")
    with open(ctx.path("adapter.json"), "w") as f:
        json.dump(adapter, f, indent=1)


def _eval_tags(ctx, fold):
    return [f"l12{fold}_r{i}" for i in range(1, int(ctx.cfg["evaluate"]["runs"]) + 1)]


def evaluate(ctx):
    """Step 4: run every instance of each fold with that fold's two modules (built on the opposite fold), twice."""
    adapter = json.load(open(ctx.path("adapter.json")))
    for fold in FOLDS:
        for tag in _eval_tags(ctx, fold):
            _agent_run(ctx, tag, fold=fold, modules=adapter[fold]["modules"])


def score(ctx):
    """Pass rate over all test instances (runs averaged within an instance), bootstrap 95% CI over instances."""
    tags = [t for fold in FOLDS for t in _eval_tags(ctx, fold)]
    rows = ob_score.load(ctx.path("rows"), tags)
    rec = ob_score.score(rows, ctx.cfg["score"]["outcome"], expected_runs=int(ctx.cfg["evaluate"]["runs"]),
                         expected_instances=len(_instances(ctx)))
    rec["run_tags"] = tags
    if rec["instances_with_fewer_runs"] or rec["instances_without_any_run"]:
        print(f"warning: {len(rec['instances_with_fewer_runs'])} instance(s) with fewer runs than configured and "
              f"{rec['instances_without_any_run']} without any run; rerun --stage evaluate,score to fill them in")
    stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect": collect, "layer1": layer1, "collect_l1": collect_l1, "layer2": layer2, "select": select,
          "evaluate": evaluate, "score": score}
