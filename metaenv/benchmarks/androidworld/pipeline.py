"""MetaEnv on AndroidWorld: stages of `python -m metaenv.run --benchmark androidworld`.

The 116 task templates are split by app into two folds of 58 (splits/androidworld/folds.json). Modules learned on
one fold are deployed on the other, in both directions, and the score is over all 116 templates.

    collect_l1   T3A with the Layer-1 protocol module on both folds, every task seed   -> collect_l1/<fold>_s<seed>/
    layer2       per target fold, the optimizer reads the OTHER fold's collect_l1 runs
                 and the agent system's source and writes one OS-level module            -> layer2/<fold>/r1.py
    select       the single proposal of each fold is deployed as it is                   -> selection.json
    evaluate     T3A with Layer 1 + the module learned on the other fold                 -> evaluate/<fold>_s<seed>/
    score        task success rate over the 116 templates, bootstrap over templates      -> score.json, rows.jsonl

There is no `collect` / `layer1` stage: on this benchmark the general (Layer-1) module is not written by an
optimizer. It is the fixed protocol module in patches/androidworld/android_world.patch (re-ask on an unparsable
reply; an `answer` action ends the episode), see docs/benchmarks/androidworld.md.

Emulator runs happen in the benchmark's runtime: natively in the conda env when /dev/kvm is usable by the user,
otherwise in the docker container (container.sh). The container sees only the benchmark's data directory
(AW_ROOT), so for a docker run the code and the run outputs are staged in AW_ROOT/work/<run name>/ and the outputs
are copied back into the run directory when the job ends.
"""

import json
import os
import shutil
import threading

from metaenv import stats

from . import score as score_mod

FOLDS = ("A", "B")


def other(fold):
    return "A" if fold == "B" else "B"


def aw_root(ctx):
    return os.path.abspath(os.environ.get("METAENV_AW_ROOT") or ctx.data)


def runtime(ctx):
    r = os.environ.get("METAENV_AW_RUNTIME") or (ctx.cfg.get("env") or {}).get("runtime", "auto")
    if r == "auto":
        r = "native" if os.access("/dev/kvm", os.R_OK | os.W_OK) else "docker"
    if r not in ("native", "docker"):
        raise SystemExit(f"env.runtime must be docker, native or auto, not {r!r}")
    return r


def folds(ctx):
    return json.load(open(os.path.join(ctx.splits, ctx.cfg["split"]["folds"])))


def lane_names(ctx):
    return [(f, s) for f in FOLDS for s in ctx.cfg["task_seeds"]]


def lane_dir(ctx, stage, fold, seed):
    return ctx.path(stage, f"{fold}_s{seed}")


def check_setup(ctx):
    root = aw_root(ctx)
    for p in ("source/run.py", "sdk/emulator/emulator", "avd/.apps_installed"):
        if not os.path.exists(os.path.join(root, p)):
            raise SystemExit(f"{os.path.join(root, p)} is missing: run scripts/setup/androidworld.sh first "
                             "(with the same METAENV_DATA / METAENV_AW_ROOT)")
    return root


def agent_env(ctx):
    a, l1 = ctx.cfg["agent"], ctx.cfg["layer1"]
    return {"AGENT": a["name"], "AW_MODEL": ctx.cfg["model"], "AW_EFFORT": a["effort"],
            "AW_FORMAT_RETRIES": l1["format_retries"], "AW_ANSWER_ENDS": int(bool(l1["answer_ends_episode"])),
            "SHARD_TIMEOUT": ctx.cfg["emulators"]["shard_timeout_s"]}


def copy_tree(src, dst):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    if os.path.isdir(src):
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))


def run_lanes(ctx, stage, modules):
    """Run every (fold, task seed) lane of `stage`. `modules`: {fold: module path or None}."""
    root, rt, emu, fd = check_setup(ctx), runtime(ctx), ctx.cfg["emulators"], folds(ctx)
    lanes = [{"name": f"{f}_s{s}", "tasks": fd[f]["tasks"], "seed": s, "out": lane_dir(ctx, stage, f, s),
              "module": modules.get(f)} for f, s in lane_names(ctx)]
    spec = {"n": emu["per_run"], "cores": emu["cores"], "parallel": emu["parallel_runs"], "stagger": emu["stagger_s"],
            "attempts": emu["attempts"], "base": emu["first_slot"], "env": agent_env(ctx), "lanes": lanes}
    os.makedirs(ctx.path(stage), exist_ok=True)
    if rt == "native":
        spec_path = ctx.path(stage, "lanes.json")
        json.dump(spec, open(spec_path, "w"), indent=1)
        ctx.run([os.path.join(ctx.code, "lanes.py"), spec_path], env={"AW_ROOT": root})
        return
    # docker: stage code, modules and existing outputs under AW_ROOT, run there, copy the outputs back
    work = os.path.join(root, "work", os.path.basename(ctx.run_dir))
    code = os.path.join(work, "code")
    copy_tree(os.path.join(ctx.repo, "metaenv"), os.path.join(code, "metaenv"))
    out = os.path.join(work, stage)
    os.makedirs(out, exist_ok=True)
    for lane in lanes:
        host_dir, lane["out"] = lane["out"], os.path.join(out, lane["name"])
        if not os.path.isdir(lane["out"]) and os.path.isdir(host_dir):  # resume from the run directory's copy
            copy_tree(host_dir, lane["out"])
        if lane["module"]:
            staged = os.path.join(out, f"module_{lane['name'].split('_')[0]}.py")
            shutil.copyfile(lane["module"], staged)
            lane["module"] = staged
    spec_path, usage = os.path.join(out, "lanes.json"), os.path.join(work, "usage.jsonl")
    json.dump(spec, open(spec_path, "w"), indent=1)
    sh = os.path.join(ctx.code, "container.sh")
    image = (ctx.cfg.get("env") or {}).get("image")
    env = {"AW_ROOT": root, **({"METAENV_AW_IMAGE": image} if image and not os.environ.get("METAENV_AW_IMAGE") else {})}
    ctx.run(["bash", sh, "up"], env=env, python=False)
    try:
        inner = (f"export PYTHONPATH={code} PYTHONNOUSERSITE=1 METAENV_USAGE_LOG={usage} "
                 + (f"METAENV_PRICES={os.environ['METAENV_PRICES']} " if os.environ.get("METAENV_PRICES") else "")
                 + f"&& python {code}/metaenv/benchmarks/androidworld/lanes.py {spec_path}")
        r = ctx.run(["bash", sh, "exec", inner], env=env, python=False, check=False)
    finally:
        if os.path.exists(usage):  # the container's usage lines join the run's usage log
            with open(ctx.usage_log, "a") as f:
                f.write(open(usage).read())
            os.remove(usage)
        for lane in lanes:
            name = lane["name"]
            copy_tree(lane["out"], ctx.path(stage, name))
            if os.path.exists(lane["out"] + ".log"):
                shutil.copyfile(lane["out"] + ".log", ctx.path(stage, name + ".log"))
        if not (ctx.cfg.get("env") or {}).get("keep_container"):
            ctx.run(["bash", sh, "down"], env=env, python=False, check=False)
    if r.returncode != 0:
        raise SystemExit(f"stage {stage}: some lanes are incomplete; run the stage again to resume "
                         f"(logs: {ctx.path(stage)}/*.log)")


def collect_l1(ctx):
    """Run T3A with the Layer-1 protocol module on both folds and every task seed; keep the episodes."""
    run_lanes(ctx, "collect_l1", {})


def layer2(ctx):
    """Per target fold: the optimizer reads the other fold's Layer-1 episodes and writes one OS-level module."""
    o, root = ctx.cfg["optimizer"], check_setup(ctx)
    src = os.path.join(root, "source")
    errors = []

    def one(fold):
        out = ctx.path("layer2", fold, mkdir=True)
        runs = [lane_dir(ctx, "collect_l1", other(fold), s) for s in ctx.cfg["task_seeds"]]
        cache = os.path.join(out, f"episodes_{other(fold)}_base.pkl")  # the optimizer's copy of the episodes
        if os.path.exists(cache) and not os.path.exists(os.path.join(out, "r1.py")):
            os.remove(cache)
        r = ctx.run([os.path.join(ctx.code, "optimizer.py"), "--fold", fold,
                     "--folds", os.path.join(ctx.splits, ctx.cfg["split"]["folds"]), "--source", src,
                     "--runs", *runs, "--out", out, "--model", ctx.cfg["model"], "--effort", o["effort"],
                     "--max-tool-calls", o["max_tool_calls"], "--min-tool-calls", o["min_tool_calls"]],
                    env={"PYTHONPATH": os.pathsep.join([ctx.repo, src])}, check=False,
                    log=ctx.path("layer2", f"{fold}.log"))
        if r.returncode != 0 or not os.path.exists(os.path.join(out, "r1.py")):
            errors.append(fold)

    threads = [threading.Thread(target=one, args=(f,)) for f in FOLDS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit(f"layer2: no module for fold(s) {errors}; see {ctx.path('layer2')}/<fold>.log")
    for f in FOLDS:
        info = json.load(open(ctx.path("layer2", f, "r1.json")))
        print(f"module for fold {f} (learned on {other(f)}): {info['calls']} tool calls, {info['tools']}")


def select(ctx):
    """Deploy each fold's single proposal as it is (no validation runs, no use of target-fold outcomes)."""
    sel = {f: {"module": os.path.join("layer2", f, "r1.py"), "learned_on_fold": other(f),
               "rule": "the only proposal; not run on emulators before deployment"} for f in FOLDS}
    for f in FOLDS:
        if not os.path.exists(ctx.path(sel[f]["module"])):
            raise SystemExit(f"{ctx.path(sel[f]['module'])} is missing: run the layer2 stage")
    json.dump(sel, open(ctx.path("selection.json"), "w"), indent=1)


def evaluate(ctx):
    """Run T3A with Layer 1 and the module learned on the other fold, on both folds and every task seed."""
    sel = json.load(open(ctx.path("selection.json")))
    run_lanes(ctx, "evaluate", {f: ctx.path(sel[f]["module"]) for f in FOLDS})


def score(ctx):
    """Task success rate over the 116 templates (runs averaged within a template), bootstrap over templates."""
    rows = score_mod.rows([lane_dir(ctx, "evaluate", f, s) for f, s in lane_names(ctx)])
    with open(ctx.path("rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    rec = score_mod.score(rows, folds(ctx))
    if rec["missing_tasks"]:
        print(f"warning: {len(rec['missing_tasks'])} tasks have no result: {rec['missing_tasks'][:10]}")
    stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect_l1": collect_l1, "layer2": layer2, "select": select, "evaluate": evaluate, "score": score}
