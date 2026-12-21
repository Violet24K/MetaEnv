"""MetaEnv on EB-ALFRED (EmbodiedBench): the stages of `python -m metaenv.run --benchmark ebalfred`.

    collect      the unadapted agent (upstream's planner) on the 167 development tasks       -> out/base_dev/
    layer1       optimizer, layer 1: reads base_dev, trials on the 48 trial tasks            -> modules/l1.py
    collect_l1   the agent with the layer-1 module on the development tasks                  -> out/l1_dev/
    layer2       optimizer, layer 2: reads l1_dev and l1.py, trials with l1.py loaded        -> modules/l2.py
    select       which modules are deployed (the paper's rule: both)                         -> adapter.json
    evaluate     the agent with the deployed modules on the 133 test tasks, 3 runs           -> out/te_r1 .. te_r3/
    score        task success rate with a 95% interval from a bootstrap over the 35 scenes   -> score.json

Everything is written under the run directory. This file runs in the main environment; the runner and the optimizer
run in the benchmark's environment (configs/ebalfred.yaml: env) through ctx.run.
"""
import hashlib
import json
import os
import time

from metaenv import stats

from . import display, score as score_mod


def _source(ctx):
    src = os.path.join(ctx.data, "EmbodiedBench")
    if not os.path.isdir(os.path.join(src, "embodiedbench", "envs", "eb_alfred", "data", "json_2.1.0")):
        raise SystemExit(f"EB-ALFRED is not set up under {src}: run scripts/setup/ebalfred.sh first")
    return src


def _env(ctx, disp):
    p, d = ctx.cfg["protocol"], ctx.cfg["display"]
    env = {"EB_OUT": ctx.path("out", mkdir=True), "EB_DISPLAY": disp,
           "AI2THOR_HOME": ctx.cfg.get("simulator_home") or os.path.join(ctx.data, "ai2thor"),
           "EB_MAX_STEPS": p["max_steps"], "EB_MAX_INVALID": p["max_invalid"], "EB_RESOLUTION": p["resolution"],
           "EB_EPISODE_TIMEOUT": p["episode_timeout"], "EB_MAX_ERRORS": p["max_errors"], "EB_MAX_ENV_TRIES": p["max_env_tries"]}
    if d.get("lp_num_threads"):
        env["LP_NUM_THREADS"] = d["lp_num_threads"]
    return env


def _display(ctx):
    d = ctx.cfg["display"]
    return display.started(d.get("number", "auto"), d.get("xvfb"), ctx.data, d.get("screen", "1024x768x24"),
                           log=ctx.path("xvfb.log"))


def _split(ctx, name):
    return os.path.join(ctx.splits, ctx.cfg["split"][name])


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _agent_run(ctx, disp, tag, split, modules=()):
    """One run of the agent on a split. Resumes a run with the same settings; a run with other settings is set aside."""
    _source(ctx)
    episodes = json.load(open(split))
    a = ctx.cfg["agent"]
    root = ctx.path("out", tag)
    mark = {"episodes": episodes, "modules": [_md5(m) for m in modules], "model": a["model"], "effort": a["effort"],
            "protocol": ctx.cfg["protocol"]}
    mark_path = os.path.join(root, "run.json")
    if os.path.isdir(root) and (not os.path.exists(mark_path) or json.load(open(mark_path)) != mark):
        os.rename(root, f"{root}.old-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(root, exist_ok=True)
    json.dump(mark, open(mark_path, "w"))
    argv = [os.path.join(ctx.code, "runner.py"), tag, "--episodes", split, "--model", a["model"], "--effort", a["effort"],
            "--workers", ctx.cfg["run"]["workers"], "--budget", ctx.cfg["run"]["budget_usd"]]
    if modules:
        argv += ["--module", ",".join(modules)]
    ctx.run(argv, env=_env(ctx, disp))
    rows = os.path.join(root, "rows.jsonl")
    recs = [json.loads(line) for line in open(rows)] if os.path.exists(rows) else []
    if recs and all(r["status"] == "env_error" for r in recs):
        os.rename(root, f"{root}.failed-{time.strftime('%Y%m%d-%H%M%S')}")
        raise SystemExit(f"{tag}: the simulator did not start for any task ({recs[0].get('error', '')[:300]}). "
                         "See the troubleshooting section of docs/benchmarks/ebalfred.md.")
    done = {(r["subset"], r["index"]) for r in recs}
    missing = [e for e in episodes if tuple(e) not in done]
    if missing:
        raise SystemExit(f"{tag}: {len(missing)} of {len(episodes)} tasks have no row (run.budget_usd reached, or a worker "
                         f"died). Run the stage again to continue with the missing tasks.")
    return root


def _optimize(ctx, disp, layer, runs, out, layer1=None):
    _source(ctx)
    o, a = ctx.cfg["optimizer"], ctx.cfg["agent"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    argv = [os.path.join(ctx.code, "optimizer.py"), "--layer", layer, "--runs", runs, "--sample", _split(ctx, "trial"), "--out", out,
            "--model", o["model"], "--effort", o["effort"], "--max-tool-calls", o["max_tool_calls"],
            "--min-tool-calls", o["min_tool_calls"], "--trials", o["trials"], "--trial-budget", o["trial_budget_usd"],
            "--trial-workers", o["trial_workers"], "--exec-model", a["model"], "--exec-effort", a["effort"]]
    if layer1:
        argv += ["--layer1", layer1]
    ctx.run(argv, env=_env(ctx, disp))


def collect(ctx):
    """Step 1: run the unadapted agent on the development tasks and keep every planner call with its feedback."""
    with _display(ctx) as disp:
        _agent_run(ctx, disp, "base_dev", _split(ctx, "dev"))


def layer1(ctx):
    """Steps 2-3: the optimizer reads the unadapted runs, writes the general module and trials it on development tasks."""
    with _display(ctx) as disp:
        _optimize(ctx, disp, 1, "base_dev", ctx.path("modules", "l1"))


def collect_l1(ctx):
    """Step 1': run the agent with the general module on the same development tasks."""
    with _display(ctx) as disp:
        _agent_run(ctx, disp, "l1_dev", _split(ctx, "dev"), [ctx.path("modules", "l1.py")])


def layer2(ctx):
    """Steps 2-3: the optimizer reads the runs with the general module and writes the environment-specific module."""
    with _display(ctx) as disp:
        _optimize(ctx, disp, 2, "l1_dev", ctx.path("modules", "l2"), layer1=ctx.path("modules", "l1.py"))


def select(ctx):
    """Step 3: fix the deployed adapter (both modules; Layer 2 is kept despite a negative development trial)."""
    l1, l2 = ctx.path("modules", "l1.py"), ctx.path("modules", "l2.py")
    info = json.load(open(ctx.path("modules", "l2.json")))
    # the trial of the code that was written to l2.py (the optimizer only releases code it has trialed)
    trial = next((t for t in info["trials"] if t["hash"] == _md5(l2)), None)
    negative = bool(trial) and trial["score"] < trial["reference"]
    keep = ctx.cfg["select"]["keep_layer2_despite_negative_trial"]
    modules = [l1, l2] if (keep or not negative) else [l1]
    rec = {"modules": modules,
           "layer2_trial": trial and {k: trial[k] for k in ("score", "reference", "n", "hook_errors")},
           "layer2_trial_negative": negative, "keep_layer2_despite_negative_trial": keep}
    json.dump(rec, open(ctx.path("adapter.json"), "w"), indent=1)
    if trial:
        print(f"layer 2 trial: {100 * trial['score']:.1f}% against {100 * trial['reference']:.1f}% on the same {trial['n']} development tasks")
    print("deployed modules:", ", ".join(os.path.basename(m) for m in modules))


def _eval_tags(ctx):
    return [f"te_r{k}" for k in range(1, ctx.cfg["evaluate"]["runs"] + 1)]


def evaluate(ctx):
    """Step 4: run the agent with the deployed modules on the test tasks (scenes not used before), several times."""
    modules = json.load(open(ctx.path("adapter.json")))["modules"]
    with _display(ctx) as disp:
        for tag in _eval_tags(ctx):
            _agent_run(ctx, disp, tag, _split(ctx, "test"), modules)


def score(ctx):
    """Task success rate over the test tasks (runs averaged within a task), 95% interval from a bootstrap over scenes."""
    rec = score_mod.score([score_mod.load_rows(ctx.path("out", tag)) for tag in _eval_tags(ctx)])
    stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect": collect, "layer1": layer1, "collect_l1": collect_l1, "layer2": layer2, "select": select,
          "evaluate": evaluate, "score": score}
