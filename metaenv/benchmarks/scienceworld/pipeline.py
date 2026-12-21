"""MetaEnv on ScienceWorld: the staged pipeline behind `python -m metaenv.run --benchmark scienceworld`.

Everything is written under the run directory:

    out/<tag>/<task>__<variation>/trace.jsonl, result.json, system.txt     one game
    out/<tag>/rows.jsonl                                                   one row per game of the run <tag>
    out/opt_<layer>_<session>_t<k>{.py,.log,/}                             the optimizer's live trials (training games)
    modules/l1.py, l2.py (+ .json, _transcript.json, _games.pkl)           what the optimizer returned
    modules/l2_gated.py, accept.json                                       per-kind acceptance (select.per_kind_gate)
    select.json                                                            the decisions and the adapter that is deployed
    score.json                                                             the test score with its interval

Run tags: base_train<i>, base_dev<i> (unadapted agent), l1_dev<i>, l12_dev<i>, test_<split>_r<i>. The games played
with a module on the training variations are the optimizer's own trial of the module it returned (as in the paper's
runs); its tag is the `trial_run` field of modules/l<k>.json.

This file needs only the standard library; the simulator, the agent and the optimizer run in the benchmark's conda
environment through `ctx.run`.
"""
import hashlib
import json
import os

from . import score as S


def _split(ctx, name):
    return os.path.join(ctx.splits, name)


def _out(ctx):
    return ctx.path("out", mkdir=True)


def _rows(ctx, tags):
    return S.read_rows([os.path.join(_out(ctx), t, "rows.jsonl") for t in tags])


def _json(path):
    with open(path) as f:
        return json.load(f)


def _stamp(ctx, split, modules):
    """What a run's games depend on: the settings, the games, and the code of the modules."""
    c = ctx.cfg
    md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    return {"model": c["model"], "effort": c["exec_effort"], "max_steps": c["max_steps"],
            "simplifications": c["simplifications"], "games": md5(_split(ctx, split)), "modules": [md5(m) for m in modules]}


def _play(ctx, tag, split, modules=()):
    """One run of the agent over the games of a split. Finished games are kept, so a stopped run resumes."""
    c = ctx.cfg
    d, stamp = os.path.join(_out(ctx), tag), _stamp(ctx, split, modules)
    sp = os.path.join(d, "stamp.json")
    if os.path.isdir(d) and (not os.path.exists(sp) or _json(sp) != stamp):
        # Games of an earlier attempt (another module after a rerun of an optimizer stage, or other settings) must
        # not be taken for games of this one: set them aside.
        k = 1
        while os.path.exists(f"{d}.old{k}"):
            k += 1
        os.rename(d, f"{d}.old{k}")
        print(f"{tag}: games of an earlier attempt moved to out/{tag}.old{k}", flush=True)
    os.makedirs(d, exist_ok=True)
    with open(sp, "w") as f:
        json.dump(stamp, f)
    ctx.run([os.path.join(ctx.code, "runner.py"), tag, "--games", _split(ctx, split), "--module", ",".join(modules),
             "--model", c["model"], "--effort", c["exec_effort"], "--max-steps", c["max_steps"],
             "--simplifications", c["simplifications"], "--workers", c["workers"]],
            env={"SCI_OUT": _out(ctx)}, cwd=_out(ctx))
    bad = [r["game"] for r in _rows(ctx, [tag]) if r.get("error")]
    if bad:
        raise SystemExit(f"{tag}: {len(bad)} game(s) could not be played ({', '.join(bad[:5])}); see the ERROR lines above. "
                         "Run the stage again: finished games are kept.")
    return tag


def _optimize(ctx, layer, runs, extra=()):
    c, o = ctx.cfg, ctx.cfg[f"layer{layer}"]
    out = os.path.join(ctx.path("modules", mkdir=True), f"l{layer}")
    ctx.run([os.path.join(ctx.code, "optimizer.py"), "--layer", layer, "--runs", ",".join(runs),
             "--sample", _split(ctx, c["splits"]["train"]), "--out", out, "--model", c["model"],
             "--effort", c["optimizer_effort"], "--max-tool-calls", o["max_tool_calls"],
             "--min-tool-calls", o["min_tool_calls"], "--trials", o["trials"], "--exec-model", c["model"],
             "--exec-effort", c["exec_effort"], "--max-steps", c["max_steps"], "--simplifications", c["simplifications"],
             "--workers", c["workers"], *extra], env={"SCI_OUT": _out(ctx)}, cwd=_out(ctx))
    return out + ".py"


def _tags(prefix, n):
    return [f"{prefix}{i}" for i in range(1, n + 1)]


def _module(ctx, layer):
    return ctx.path("modules", f"l{layer}.py")


def _trial_run(ctx, layer):
    """The tag of the optimizer's live trial of the module it returned: 60 training games played with that module."""
    return _json(ctx.path("modules", f"l{layer}.json"))["trial_run"]


def _kinds_prompt(ctx):
    k = ctx.cfg["layer2"].get("kinds_prompt")
    return bool(ctx.cfg["select"]["per_kind_gate"]) if k is None else bool(k)


def _layer1_rule(ctx):
    n = ctx.cfg["select"]["dev_runs"]
    return S.dev_rule(_rows(ctx, _tags("l1_dev", n)), _rows(ctx, _tags("base_dev", n)))


REJECTED_L1 = (
    "Layer 1 did not score higher than the unadapted agent on the development games ({candidate} vs {added_to}), so by "
    "the acceptance rule it does not go to test. The pipeline stops here: in the paper's procedure this is the point "
    "where a person looked at the rejected module and the general module was learned again. Learn it again with "
    "`--from-stage layer1` (the optimizer is not deterministic), or set select.enforce=false to deploy it anyway.")


def collect(ctx):
    """Step 1: play the training and development variations with the unadapted agent."""
    c = ctx.cfg
    for t in _tags("base_train", c["collect"]["train_runs"]):
        _play(ctx, t, c["splits"]["train"])
    for t in _tags("base_dev", c["select"]["dev_runs"]):     # scores for the acceptance rule only; the optimizer never reads them
        _play(ctx, t, c["splits"]["dev"])


def layer1(ctx):
    """Steps 2-3: the optimizer learns the general module from the unadapted training games, with live trials."""
    _optimize(ctx, 1, _tags("base_train", ctx.cfg["collect"]["train_runs"]))


def collect_l1(ctx):
    """Step 1': games with the general module (its trial on training games; new runs on development games)."""
    c = ctx.cfg
    tr = _trial_run(ctx, 1)
    print(f"training games with layer 1: the optimizer's trial of the returned module, out/{tr}", flush=True)
    for t in _tags("l1_dev", c["select"]["dev_runs"]):
        _play(ctx, t, c["splits"]["dev"], [_module(ctx, 1)])
    d = _layer1_rule(ctx)
    print(f"development rule, layer 1: {d['candidate']} vs unadapted {d['added_to']} -> "
          f"{'accepted' if d['accepted'] else 'REJECTED'}", flush=True)
    if not d["accepted"] and c["select"]["enforce"]:
        raise SystemExit(REJECTED_L1.format(**d))


def layer2(ctx):
    """Steps 2-3: the optimizer learns the environment-specific module from training games played with layer 1."""
    _optimize(ctx, 2, [_trial_run(ctx, 1)], ["--layer1", _module(ctx, 1)] + (["--kinds"] if _kinds_prompt(ctx) else []))


def select(ctx):
    """Step 3: development acceptance rule for both layers; optional per-kind switch of layer 2."""
    c = ctx.cfg
    sel, n = c["select"], c["select"]["dev_runs"]
    l1, l2 = _module(ctx, 1), _module(ctx, 2)
    for t in _tags("l12_dev", n):
        _play(ctx, t, c["splits"]["dev"], [l1, l2])
    d1 = _layer1_rule(ctx)
    d2 = S.dev_rule(_rows(ctx, _tags("l12_dev", n)), _rows(ctx, _tags("l1_dev", n)))
    rec = {"rule": "a module goes to test only if it scores higher on the development games than what it is added to",
           "dev_runs": n, "enforce": bool(sel["enforce"]), "per_kind_gate": bool(sel["per_kind_gate"]),
           "layer1": d1, "layer2": d2}
    print(f"development rule, layer 1: {d1['candidate']} vs unadapted {d1['added_to']} -> {'accepted' if d1['accepted'] else 'REJECTED'}")
    print(f"development rule, layer 2: {d2['candidate']} vs layer 1 {d2['added_to']} -> {'accepted' if d2['accepted'] else 'REJECTED'}", flush=True)
    if not d1["accepted"] and sel["enforce"]:
        raise SystemExit(REJECTED_L1.format(**d1))
    adapter = [l1]
    if d2["accepted"] or not sel["enforce"]:
        if sel["per_kind_gate"]:
            # Layer 2 is kept only for the kinds of task where it gained on training and development games: the
            # trial of each returned module on the training games plus the development runs, with and without it.
            gated = ctx.path("modules", "l2_gated.py")
            ctx.run([os.path.join(ctx.code, "accept.py"), "--module", l2,
                     "--base", ",".join([_trial_run(ctx, 1)] + _tags("l1_dev", n)),
                     "--with", ",".join([_trial_run(ctx, 2)] + _tags("l12_dev", n)),
                     "--min-gain", sel["min_gain"], "--out", gated, "--json", ctx.path("accept.json")],
                    env={"SCI_OUT": _out(ctx)}, cwd=_out(ctx))
            rec["kept_kinds"] = _json(ctx.path("accept.json"))["kept"]
            adapter.append(gated)
        else:
            adapter.append(l2)
    else:
        print("WARNING: layer 2 is not deployed (acceptance rule); the test score will be that of layer 1 alone, "
              "not of the two-layer configuration reported in the paper.", flush=True)
    rec["adapter"] = [os.path.relpath(p, ctx.run_dir) for p in adapter]
    rec["layers"] = len(adapter)
    with open(ctx.path("select.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("adapter: " + ", ".join(rec["adapter"]), flush=True)


def _test_tags(ctx):
    c = ctx.cfg
    return [f"test_{os.path.splitext(s)[0]}_r{i}" for s in c["splits"]["test"] for i in range(1, c["evaluate"]["runs"] + 1)]


def evaluate(ctx):
    """Step 4: frozen backbone + the selected adapter on the test variations, several runs each."""
    c = ctx.cfg
    adapter = [ctx.path(p) for p in _json(ctx.path("select.json"))["adapter"]]
    for s in c["splits"]["test"]:
        for i in range(1, c["evaluate"]["runs"] + 1):
            _play(ctx, f"test_{os.path.splitext(s)[0]}_r{i}", s, adapter)


def score(ctx):
    """Mean score over test variations (runs averaged within a variation), bootstrap 95% CI over variations."""
    c = ctx.cfg
    sel = _json(ctx.path("select.json"))
    per_split = {}
    for s in c["splits"]["test"]:
        name = os.path.splitext(s)[0]
        per_split[name] = round(S.mean_score(_rows(ctx, [f"test_{name}_r{i}" for i in range(1, c["evaluate"]["runs"] + 1)])), 2)
    rec = S.score(_rows(ctx, _test_tags(ctx)), extra={
        "per_split": per_split, "layers": sel["layers"], "adapter": sel["adapter"],
        "per_kind_gate": sel["per_kind_gate"], "dev_rule": {"layer1": sel["layer1"], "layer2": sel["layer2"]}})
    S.stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect": collect, "layer1": layer1, "collect_l1": collect_l1, "layer2": layer2, "select": select,
          "evaluate": evaluate, "score": score}
