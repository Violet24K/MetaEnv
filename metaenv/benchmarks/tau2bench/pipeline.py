"""MetaEnv on τ²-bench (text; airline, retail, telecom): stages of `python -m metaenv.run --benchmark tau2bench`.

Everything is learned on upstream's train split of each domain and reported on its test split.

    collect      unadapted agent (upstream LLMAgent) on the train split, `collect.seeds` runs       -> out/base_tr<i>/
    layer1       optimizer, layer 1: ONE general module from the conversations of all domains       -> modules/l1.py
    collect_l1   agent + layer 1 on the train split, `collect_l1.seeds` runs                        -> out/l1_tr<i>/
    layer2       optimizer, layer 2: one candidate module per domain                                -> modules/candidates/l2_<domain>.py
    select       agent + layer 1 + candidate on the train split, `select.seeds` runs; a candidate
                 is kept only if the pass rate is higher than with layer 1 alone                     -> out/l12_tr<i>/, selection.json
    evaluate     frozen agent + layer 1 (+ the domain's kept layer 2) on the test split             -> out/metaenv_te<i>/
    score        task pass rate, 95% bootstrap interval over tasks                                  -> score.json

This file runs in the main environment (stdlib + PyYAML + metaenv). The runner and the optimizer run in the benchmark
environment through `ctx.run`. Conversations already finished are not repeated (upstream resumes a run directory).
"""
import concurrent.futures
import json
import os
import shutil

from . import score as scoring

SRC_DIR = "tau2-bench"     # the upstream checkout inside <data>/tau2bench/ (scripts/setup/tau2bench.sh)


def _src(ctx):
    src = os.path.join(ctx.data, SRC_DIR)
    if not os.path.isdir(os.path.join(src, "src", "tau2")):
        raise SystemExit(f"upstream source not found at {src}: run scripts/setup/tau2bench.sh first")
    return src


def _env(ctx):
    src = _src(ctx)
    return {"TAU2_OUT": ctx.path("out", mkdir=True), "TAU2_SRC": src, "TAU2_DATA_DIR": os.path.join(src, "data")}


def _check_splits(ctx):
    """The id lists in splits/tau2bench/ must be upstream's own train / test split at the pinned commit."""
    for d in ctx.cfg["domains"]:
        up = json.load(open(os.path.join(_src(ctx), "data", "tau2", "domains", d, "split_tasks.json")))
        for split in ("train", "test"):
            ours = json.load(open(os.path.join(ctx.splits, f"{d}_{split}.json")))
            if [str(x) for x in up[split]] != ours:
                raise SystemExit(f"{d} {split}: upstream's split differs from splits/tau2bench/{d}_{split}.json "
                                 "(is the checkout at the pinned commit?)")


def _runner_args(ctx):
    """Agent / user-simulator / judge settings; the same for every run and for the optimizer's trials."""
    c = ctx.cfg
    return ["--model", c["model"], "--effort", c["agent"]["effort"],
            "--user-model", c["user"]["model"], "--user-effort", c["user"]["effort"],
            "--judge-model", c["judge"]["model"], "--judge-effort", c["judge"]["effort"],
            "--max-steps", c["max_steps"], "--max-errors", c["max_errors"]]


def _task_args(ctx, domain, split):
    """Full split by default; `subset: <name>` restricts a run to splits/tau2bench/<name>_<domain>_<split>.json."""
    sub = ctx.cfg.get("subset")
    return ["--tasks", "@" + os.path.join(ctx.splits, f"{sub}_{domain}_{split}.json")] if sub else []


def _run_many(ctx, jobs):
    """jobs: (tag, domain, split, seed, modules). `workers` runner processes at a time, each with `concurrency`
    conversations; a process writes its console output to out/<tag>_<domain>.log."""
    _check_splits(ctx)
    runner = os.path.join(ctx.code, "runner.py")

    def one(job):
        tag, domain, split, seed, modules = job
        argv = [runner, tag, domain, "--split", split, "--seed", seed, "--concurrency", ctx.cfg["concurrency"],
                *_task_args(ctx, domain, split), *_runner_args(ctx)]
        if modules:
            argv += ["--module", ",".join(modules)]
        log = os.path.join(ctx.path("out", mkdir=True), f"{tag}_{domain}.log")
        ctx.run(argv, env=_env(ctx), log=log)
        last = [line for line in open(log, errors="replace") if line.startswith("DONE ")]
        print("   " + (last[-1].strip() if last else f"{tag} {domain}: finished"), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(ctx.cfg["workers"])) as pool:
        for f in [pool.submit(one, j) for j in jobs]:
            f.result()


def _rows(ctx, tags, domains=None):
    rows = []
    for tag in tags:
        for d in domains or ctx.cfg["domains"]:
            p = ctx.path("out", tag, d, "rows.jsonl")
            if os.path.exists(p):
                rows += scoring.read_rows([p])
    return rows


def _tags(prefix, seeds):
    return [f"{prefix}{i + 1}" for i in range(len(seeds))]


def _optimize(ctx, layer, name, runs, domain=None):
    c = ctx.cfg[f"layer{layer}"]
    out = ctx.path("modules" if layer == 1 else os.path.join("modules", "candidates"), mkdir=True)
    target = os.path.join(out, name)
    if os.path.exists(target + ".py"):
        print(f"   {target}.py exists, not learned again (delete it to relearn)", flush=True)
        return
    argv = [os.path.join(ctx.code, "optimizer.py"), "--layer", layer, "--runs", ",".join(runs), "--out", target,
            "--model", ctx.cfg["model"], "--effort", c["effort"], "--max-tool-calls", c["max_tool_calls"],
            "--min-tool-calls", c["min_tool_calls"], "--trials", c["trials"], "--n-fail", c["n_fail"], "--n-ok", c["n_ok"],
            "--trial-concurrency", c["trial_concurrency"], "--trial-seed", c["trial_seed"],
            "--runner-args", json.dumps([str(a) for a in _runner_args(ctx)])]
    if layer == 2:
        argv += ["--domain", domain, "--layer1", ctx.path("modules", "l1.py")]
    else:
        argv += ["--domains", ",".join(ctx.cfg["domains"])]
    ctx.run(argv, env=_env(ctx))


def collect(ctx):
    """Step 1: run the unadapted agent on the train split of every domain (trajectories, outcomes)."""
    seeds = ctx.cfg["collect"]["seeds"]
    _run_many(ctx, [(t, d, "train", s, []) for t, s in zip(_tags("base_tr", seeds), seeds) for d in ctx.cfg["domains"]])


def layer1(ctx):
    """Steps 2-3: learn the general module (layer 1) from the unadapted runs of all domains, with live training trials."""
    _optimize(ctx, 1, "l1", _tags("base_tr", ctx.cfg["collect"]["seeds"]))


def collect_l1(ctx):
    """Step 1': run the agent with the general module on the train split of every domain."""
    seeds = ctx.cfg["collect_l1"]["seeds"]
    l1 = [ctx.path("modules", "l1.py")]
    _run_many(ctx, [(t, d, "train", s, l1) for t, s in zip(_tags("l1_tr", seeds), seeds) for d in ctx.cfg["domains"]])


def layer2(ctx):
    """Steps 2-3: learn one domain-specific candidate module (layer 2) per domain from the runs with layer 1."""
    runs = _tags("l1_tr", ctx.cfg["collect_l1"]["seeds"])[:int(ctx.cfg["layer2"]["runs"])]
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(ctx.cfg["workers"])) as pool:
        for f in [pool.submit(_optimize, ctx, 2, f"l2_{d}", runs, d) for d in ctx.cfg["domains"]]:
            f.result()


def select(ctx):
    """Step 3: keep a domain's layer-2 module only if it raises the training pass rate over layer 1 alone."""
    seeds = ctx.cfg["select"]["seeds"]
    l1 = ctx.path("modules", "l1.py")
    cand = {d: ctx.path("modules", "candidates", f"l2_{d}.py") for d in ctx.cfg["domains"]}
    _run_many(ctx, [(t, d, "train", s, [l1, cand[d]]) for t, s in zip(_tags("l12_tr", seeds), seeds)
                    for d in ctx.cfg["domains"]])
    sel = scoring.select(_rows(ctx, _tags("l1_tr", ctx.cfg["collect_l1"]["seeds"])), _rows(ctx, _tags("l12_tr", seeds)),
                         ctx.cfg["domains"])
    for d, s in sel.items():
        kept = ctx.path("modules", f"l2_{d}.py")
        if os.path.exists(kept):
            os.remove(kept)
        if s["accepted"]:
            shutil.copy(cand[d], kept)
        print(f"   {d}: layer 1 {s.get('layer1_pass_rate')}%  layer 1 + 2 {s.get('layer1_layer2_pass_rate')}% on "
              f"{s['n_tasks']} training tasks -> layer 2 {'kept' if s['accepted'] else 'rejected'}", flush=True)
    with open(ctx.path("selection.json"), "w") as f:
        json.dump(sel, f, indent=1)


def _deployed(ctx, domain):
    sel = json.load(open(ctx.path("selection.json")))
    mods = [ctx.path("modules", "l1.py")]
    if sel[domain]["accepted"]:
        mods.append(ctx.path("modules", f"l2_{domain}.py"))
    return mods


def evaluate(ctx):
    """Step 4: run the frozen agent with layer 1 and each domain's kept layer 2 on the test split."""
    seeds = ctx.cfg["evaluate"]["seeds"]
    _run_many(ctx, [(t, d, "test", s, _deployed(ctx, d)) for t, s in zip(_tags("metaenv_te", seeds), seeds)
                    for d in ctx.cfg["domains"]])


def score(ctx):
    """Task pass rate on the test split (runs averaged within a task) with a 95% bootstrap interval over tasks."""
    from metaenv import stats
    rows = _rows(ctx, _tags("metaenv_te", ctx.cfg["evaluate"]["seeds"]))
    with open(ctx.path("eval_rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    rec = scoring.score(rows)
    rec["layer2_kept"] = [d for d, s in json.load(open(ctx.path("selection.json"))).items() if s["accepted"]]
    stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect": collect, "layer1": layer1, "collect_l1": collect_l1, "layer2": layer2, "select": select,
          "evaluate": evaluate, "score": score}
