"""MetaEnv on SimuHome: the stages of `python -m metaenv.run --benchmark simuhome`.

Everything is written under the run directory:

    runs/<tag>/rows.jsonl, runs/<tag>/episodes/*.json   one directory per played set of episodes (runner.py)
    runs/opt_l<k>_<session>_t<n>{,.py,.log}             the optimizer's live trials and their candidate modules
    modules/l1.py, l2.py (+ .json, _transcript.json)    what the optimizer submitted for each layer
    adapter/l1.py, l2.py, adapter.json                  the frozen adapter that is evaluated
    logs/*.log, score.json

The run tags (base_dev, l1_dev120, l12_te) are the ones of the runs behind the paper's number; the optimizer shows
them to the model as the names of the episode sets, so they are kept.
"""
import json
import os
import shutil
import time

from . import score as score_mod


def _src(ctx):
    src = os.path.join(ctx.data, ctx.cfg["upstream"]["dir"])
    if not os.path.isdir(os.path.join(src, "data", "benchmark")):
        raise SystemExit(f"SimuHome is not installed at {src}: run scripts/setup/simuhome.sh")
    return src


def _env(ctx):
    c = ctx.cfg
    return {"SH_SRC": _src(ctx), "SH_OUT": ctx.path("runs", mkdir=True),
            "PYTHONDONTWRITEBYTECODE": 1,  # upstream is imported from its clone: leave no __pycache__ in the data directory
            "SH_JUDGE": c["judge"]["model"], "SH_JUDGE_EFFORT": c["judge"]["effort"],
            "SH_MAX_STEPS": c["agent"]["max_steps"], "SH_MAX_TRIES": c["agent"]["max_tries"],
            "SH_EPISODE_TIMEOUT": c["agent"]["episode_timeout"],
            "SH_MAX_ADD": c["adapter"]["max_added_chars"]["total"],
            "SH_MAX_ADD_L1": c["adapter"]["max_added_chars"]["layer1"],
            "SH_MAX_ADD_L2": c["adapter"]["max_added_chars"]["layer2"],
            "SH_SIM_HOST": c["simulator"]["host"], "SH_SIM_PORT_BASE": c["simulator"]["port_base"]}


def _split(ctx, key):
    return os.path.join(ctx.splits, ctx.cfg["splits"][key])


def _set_aside(ctx, name):
    """The runner and the optimizer do not resume: an earlier (partial or complete) output is moved away."""
    p = ctx.path("runs", name)
    if os.path.exists(p):
        os.makedirs(ctx.path("superseded"), exist_ok=True)
        shutil.move(p, ctx.path("superseded", f"{name}-{time.strftime('%m%d%H%M%S')}"))


def _play(ctx, tag, split, budget, modules=()):
    """Play the episodes of `split` once; fail if an episode was not played."""
    _set_aside(ctx, tag)
    c = ctx.cfg
    argv = [os.path.join(ctx.code, "runner.py"), tag, "--episodes", split, "--workers", c["workers"],
            "--budget", budget, "--model", c["model"], "--effort", c["exec_effort"]]
    if modules:
        argv += ["--module", ",".join(modules)]
    os.makedirs(ctx.path("logs"), exist_ok=True)
    ctx.run(argv, env=_env(ctx), log=ctx.path("logs", tag + ".log"))
    rows = score_mod.load_rows([ctx.path("runs", tag)])
    want = {e["file"] for e in json.load(open(split))}
    skipped = [r["file"] for r in rows if r.get("status") != "run"]
    if skipped or {r["file"] for r in rows} != want:
        raise SystemExit(f"{tag}: {len(skipped)} episodes not started (budget of ${budget} reached; raise it in the "
                         f"config) and {len(want - {r['file'] for r in rows})} without a row; see logs/{tag}.log")
    ok = sum(r["success"] for r in rows)
    print(f"{tag}: {ok}/{len(rows)} = {100 * ok / len(rows):.1f}%", flush=True)
    return rows


def _optimize(ctx, layer, runs, layer1=None):
    c, o = ctx.cfg, ctx.cfg[f"layer{layer}"]
    out = ctx.path("modules", mkdir=True) + f"/l{layer}"
    for ext in (".py", ".json", "_transcript.json", "_episodes.pkl"):
        if os.path.exists(out + ext):
            os.remove(out + ext)
    argv = [os.path.join(ctx.code, "optimizer.py"), "--layer", layer, "--runs", ",".join(runs),
            "--sample", _split(ctx, "trial"), "--out", out, "--model", c["model"], "--effort", c["optimizer_effort"],
            "--max-tool-calls", o["max_tool_calls"], "--min-tool-calls", o["min_tool_calls"], "--trials", o["trials"],
            "--trial-budget", o["trial_budget_usd"], "--trial-workers", c["workers"],
            "--exec-model", c["model"], "--exec-effort", c["exec_effort"]]
    if layer1:
        argv += ["--layer1", layer1]
    os.makedirs(ctx.path("logs"), exist_ok=True)
    ctx.run(argv, env=_env(ctx), log=ctx.path("logs", f"opt_l{layer}.log"))
    info = json.load(open(out + ".json"))
    print(f"layer {layer}: {info['calls']} tool calls; trials "
          f"{[(t['tag'], round(t['score'], 3), round(t['reference'], 3)) for t in info['trials']]}; "
          f"submitted {info['submitted_trial']}", flush=True)
    return info


def collect(ctx):
    """Step 1: play the development episodes (dev180) with the unadapted official ReAct agent."""
    _play(ctx, "base_dev", _split(ctx, "collect"), ctx.cfg["collect"]["budget_usd"])


def layer1(ctx):
    """Steps 2-3: learn the general module from those episodes; revise it with offline replay and live trials (dev_trial)."""
    _optimize(ctx, 1, ["base_dev"])


def collect_l1(ctx):
    """Step 1': play the remaining development episodes (dev120) with the general module."""
    _play(ctx, "l1_dev120", _split(ctx, "collect_l1"), ctx.cfg["collect_l1"]["budget_usd"], [ctx.path("modules", "l1.py")])


def layer2(ctx):
    """Steps 2-3: learn the environment-specific module from the episodes played with the general module; revise it with live trials."""
    # the episodes with layer 1: the new ones plus the trial of the submitted layer-1 module on the trial tasks
    trial = json.load(open(ctx.path("modules", "l1.json")))["submitted_trial"]
    _optimize(ctx, 2, ["l1_dev120", trial], layer1=ctx.path("modules", "l1.py"))


def select(ctx):
    """Step 3: freeze the adapter: both submitted modules, with no further selection (only trialed code can be submitted)."""
    os.makedirs(ctx.path("adapter"), exist_ok=True)
    rec = {}
    for k in (1, 2):
        shutil.copyfile(ctx.path("modules", f"l{k}.py"), ctx.path("adapter", f"l{k}.py"))
        info = json.load(open(ctx.path("modules", f"l{k}.json")))
        rec[f"l{k}"] = {"submitted_trial": info["submitted_trial"], "trials": info["trials"], "calls": info["calls"]}
    with open(ctx.path("adapter", "adapter.json"), "w") as f:
        json.dump(rec, f, indent=1)


def _eval_tags(ctx):
    n = int(ctx.cfg["evaluate"]["runs"])
    return ["l12_te"] + [f"l12_te_r{i}" for i in range(2, n + 1)]


def evaluate(ctx):
    """Step 4: play the test episodes (other homes) with the frozen backbone and both modules."""
    mods = [ctx.path("adapter", "l1.py"), ctx.path("adapter", "l2.py")]
    for tag in _eval_tags(ctx):
        _play(ctx, tag, _split(ctx, "test"), ctx.cfg["evaluate"]["budget_usd"], mods)


def score(ctx):
    """Success rate over the test episodes with a 95% bootstrap interval over homes."""
    from metaenv import stats
    rec = score_mod.score([ctx.path("runs", t) for t in _eval_tags(ctx)], _split(ctx, "test"))
    stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect": collect, "layer1": layer1, "collect_l1": collect_l1, "layer2": layer2, "select": select,
          "evaluate": evaluate, "score": score}
