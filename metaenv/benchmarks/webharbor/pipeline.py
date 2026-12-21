"""WebHarbor: the staged MetaEnv pipeline (source site fold -> target site fold).

    collect    unadapted agent on every task of every SOURCE site
    explore    task-free exploration of every site (both folds) by the optimizer, which writes a no-experience
               adapter; on SOURCE sites that adapter is then run on the site's tasks
    layer1     source experience -> one record per source site -> agent-level guidance (general principles)
    layer2     per TARGET site: brief from related source records -> optimizer explores the target and writes its
               site adapter, checked by local execution (no target task, no target score)
    select     which adapter each target site deploys (never reads a target score)
    evaluate   frozen agent + guidance + site adapter on every task of every TARGET site
    score      check pass rate, mean over sites, bootstrap over sites

There is no `collect_l1` stage on this benchmark: the second set of source trajectories is the run with each source
site's own no-experience adapter, and it is made in `explore`, before Layer 1 is written (docs/benchmarks/webharbor.md).

This file runs in the main environment (standard library + PyYAML). Everything that needs a browser or a site runs
as a subprocess in the benchmark environment through ctx.run.
"""

import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

from . import score as scoring

_print_lock = threading.Lock()


def say(msg):
    with _print_lock:
        print(msg, flush=True)


# ---------------------------------------------------------------- configuration and paths

def source_dir(ctx):
    return os.path.join(ctx.data, "source")


def sites_of(ctx):
    """(source sites, target sites): the folds of splits/webharbor, or the explicit lists of the config (smoke)."""
    cfg = ctx.cfg
    folds = json.load(open(os.path.join(ctx.splits, cfg["folds"]["file"])))
    lists = cfg.get("sites") or {}
    if isinstance(lists.get("file"), str):  # smoke: splits/webharbor/smoke.json
        lists = json.load(open(os.path.join(ctx.splits, lists["file"])))
    src = lists.get("source") or folds[cfg["folds"]["source"]]
    tgt = lists.get("target") or folds[cfg["folds"]["target"]]
    missing = [s for s in src + tgt if not _prepared(ctx, s)]
    if missing:
        raise SystemExit("sites not prepared: " + " ".join(missing) + "\nrun: bash scripts/setup/webharbor.sh "
                         + ("--smoke" if ctx.smoke else " ".join(missing)))
    return list(src), list(tgt)


def _prepared(ctx, site):
    d = os.path.join(source_dir(ctx), "sites", site, "instance_seed")
    return os.path.isdir(d) and any(f.endswith(".db") for f in os.listdir(d))


def task_ids(ctx, site):
    """Task ids of a site that have a verifier, in file order (first `tasks_per_site` of them if that is set)."""
    rows = [json.loads(l) for l in open(os.path.join(source_dir(ctx), "sites", site, "tasks.jsonl")) if l.strip()]
    ids = [r["id"] for r in rows if r.get("verifier_path")]
    n = int(ctx.cfg.get("tasks_per_site") or 0)
    return ids[:n] if n else ids


def tasks_file(ctx):
    """With `tasks_per_site` set (smoke), the file that restricts every script to the chosen tasks; else None."""
    if not int(ctx.cfg.get("tasks_per_site") or 0):
        return None
    path = ctx.path("tasks.json")
    if not os.path.exists(path):
        src, tgt = sites_of(ctx)
        with open(path, "w") as f:
            json.dump({s: task_ids(ctx, s) for s in src + tgt}, f, indent=1)
    return path


def n_registered_sites(ctx):
    text = open(os.path.join(source_dir(ctx), "websyn_start.sh")).read()
    return len(text.split("SITES=(", 1)[1].split(")", 1)[0].split())


def child_env(ctx, extra=None):
    cfg = ctx.cfg
    e = {"METAENV_WH_OUT": ctx.run_dir, "METAENV_WH_SOURCE": source_dir(ctx), "METAENV_WH_SPLITS": ctx.splits,
         "METAENV_WH_PORT_BASE": cfg["ports"]["base"], "METAENV_WH_REPLICA_PORT_BASE": cfg["ports"]["replica_base"],
         "PYTHONDONTWRITEBYTECODE": "1"}  # verifiers are imported from the checkout: leave no __pycache__ there
    e["METAENV_WH_SCRATCH"] = scratch_dir(ctx)
    tf = tasks_file(ctx)
    if tf:
        e["METAENV_WH_TASKS_FILE"] = tf
    e.update(extra or {})
    return e


NETWORK_FS = ("nfs", "nfs4", "lustre", "gpfs", "cifs", "smb3", "smbfs", "ceph", "beegfs", "glusterfs", "afs", "9p")
_scratch = {}


def fs_type(path):
    """File system type of the mount that holds `path` (Linux; "" if it cannot be told)."""
    best, kind = "", ""
    try:
        for line in open("/proc/mounts"):
            parts = line.split()
            mnt = parts[1].replace("\\040", " ")
            if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
                best, kind = mnt, parts[2]
    except OSError:
        pass
    return kind.split(".")[-1] if kind.startswith("fuse.") else kind


def scratch_dir(ctx):
    """Where site replicas (copies of a site's code and database), their server logs and discarded databases go.

    $METAENV_WH_SCRATCH or `scratch_dir` of the config if set; else <run directory>/scratch. If that default is on a network
    file system, a directory below the system's temporary directory is used instead and announced: SQLite locking and
    the removal of files that a server still holds open are unreliable there. Nothing in it is a result of the run.
    """
    if ctx.run_dir not in _scratch:
        given = os.environ.get("METAENV_WH_SCRATCH") or ctx.cfg.get("scratch_dir")
        d = os.path.abspath(os.path.expanduser(str(given))) if given else ctx.path("scratch")
        if not given and fs_type(os.path.realpath(ctx.run_dir)) in NETWORK_FS:
            import hashlib
            import tempfile
            d = os.path.join(tempfile.gettempdir(), f"metaenv-webharbor-{os.getuid()}",
                             hashlib.sha1(os.path.realpath(ctx.run_dir).encode()).hexdigest()[:12])
            say(f"   the run directory is on a network file system: site replicas go to {d} "
                "(set scratch_dir or METAENV_WH_SCRATCH to choose another local directory)")
        os.makedirs(d, exist_ok=True)
        _scratch[ctx.run_dir] = d
    return _scratch[ctx.run_dir]


def script(ctx, name):
    return os.path.join(ctx.code, name)


def run_dir_of(ctx, tag, adapter):
    a = ctx.cfg["agent"]
    return ctx.path("runs", tag, f"{ctx.cfg['model']}_{a['effort']}_{adapter}")


def episode_file(ctx, tag):
    return ctx.path("episodes", tag, "episode.json")


def episode(ctx, tag):
    p = episode_file(ctx, tag)
    return json.load(open(p)) if os.path.exists(p) else None


def infra_failed(run_dir):
    """Task ids of a run that never really ran (same rule as evaluate_adapters.infra_failed)."""
    f = os.path.join(run_dir, "summary.json")
    if not os.path.exists(f):
        return []
    res = scoring._results()
    return [r["task_id"] for r in json.load(open(f))["results"]
            if res.needs_rerun(r) and "TimeoutError" not in str(r.get("termination"))]


def complete(run_dir):
    return os.path.exists(os.path.join(run_dir, "summary.json")) and not infra_failed(run_dir)


# ---------------------------------------------------------------- parallel site jobs on disjoint replica ranges

def parallel(ctx, stage, items, job):
    """Run job(item, first_replica, log_path) for every item, `workers` at a time.

    Each worker owns `agent.shards` consecutive site replicas (and with them a port range), so concurrent jobs never
    share a site copy. Returns {item: result}; an exception in a job is reported and re-raised at the end.
    """
    cfg = ctx.cfg
    workers, shards = max(1, int(cfg["workers"])), int(cfg["agent"]["shards"])
    n, top = n_registered_sites(ctx), workers * shards
    last_port = int(cfg["ports"]["replica_base"]) + (top - 1) * n + n - 1
    if last_port > 65535:
        raise SystemExit(f"workers ({workers}) x agent.shards ({shards}) = {top} site replicas need ports up to {last_port}: "
                         "lower `workers` or `ports.replica_base` (each replica takes one port per registered site)")
    slots = queue.Queue()
    for k in range(workers):
        slots.put(1 + shards * k)
    os.makedirs(ctx.path("logs", stage), exist_ok=True)
    out, errors = {}, []

    def one(item):
        rep = slots.get()
        try:
            out[item] = job(item, rep, ctx.path("logs", stage, f"{item}.log"))
            say(f"   [{stage}] {item}: {out[item]}")
        except Exception as e:  # pylint: disable=broad-exception-caught
            errors.append((item, e))
            say(f"   [{stage}] {item}: ERROR {type(e).__name__}: {e}")
        finally:
            slots.put(rep)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, items))
    if errors:
        raise SystemExit(f"stage {stage}: {len(errors)} site job(s) raised: " + ", ".join(i for i, _ in errors))
    return out


def agent_args(ctx):
    a = ctx.cfg["agent"]
    return ["--model", ctx.cfg["model"], "--effort", a["effort"], "--max-steps", a["max_steps"],
            "--format-retries", a["format_retries"], "--task-timeout", a["task_timeout"]]


def run_agent(ctx, site, adapter, tag, replica, budget, log, env=None):
    """One task-agent run over the site's tasks (all of them unless `tasks_per_site` is set)."""
    sel = ["--task-ids", *task_ids(ctx, site)] if tasks_file(ctx) else ["--per-site", "0"]
    ctx.run([script(ctx, "runner.py"), "--sites", site, *sel, *agent_args(ctx), "--adapter", adapter,
             "--shards", ctx.cfg["agent"]["shards"], "--replica-offset", replica, "--budget", budget, "--tag", tag],
            env=child_env(ctx, env), check=False, log=log)
    return run_dir_of(ctx, tag, adapter)


def run_explorer(ctx, site, tag, opt, replica, log, experience_text=None):
    """The site optimizer; returns the episode (None if it left no episode file after `retries` extra attempts)."""
    cmd = [script(ctx, "explorer.py"), "--site", site, "--tag", tag, "--seed", opt["seed"], "--model", ctx.cfg["model"],
           "--effort", opt["effort"], "--max-tool-calls", opt["max_tool_calls"], "--max-tries", opt["max_tries"],
           "--min-explore", opt["min_explore"], "--max-rejects", opt["max_rejects"], "--budget", opt["budget_usd"],
           "--try-replica", replica]
    if opt.get("guidance"):
        cmd.append("--guidance")
    if experience_text:
        cmd += ["--experience-text", experience_text]
    for _ in range(1 + int(opt.get("retries", 0))):
        if episode(ctx, tag) is not None:
            break
        ctx.run(cmd, env=child_env(ctx), check=False, log=log)
    return episode(ctx, tag)


def describe(ep):
    if ep is None:
        return "optimizer left no episode"
    if not ep.get("code"):
        return f"no adapter submitted ({ep.get('error')})"
    g = (ep.get("gate") or [{}])[-1]
    kept = [a for a in g.get("actions", []) if a not in g.get("failing", [])]
    return f"adapter with actions {kept}, {ep.get('tool_calls')} tool calls, ${ep.get('optimizer_usd', 0):.3f}"


# ---------------------------------------------------------------- stages

def collect(ctx):
    """Step 1: run the unadapted agent on every task of every source-fold site (trajectories + check results)."""
    src, _ = sites_of(ctx)

    def job(site, rep, log):
        d = run_dir_of(ctx, f"base_{site}_r0", "none")
        if not complete(d):
            run_agent(ctx, site, "none", f"base_{site}_r0", rep, ctx.cfg["collect"]["budget_usd"], log)
        if not os.path.exists(os.path.join(d, "summary.json")):
            raise RuntimeError(f"no summary.json; see {log}")
        s = json.load(open(os.path.join(d, "summary.json")))["summary"]
        return f"{s['n_tasks']} tasks, {s['terminations']}, infrastructure failures {len(infra_failed(d))}"

    parallel(ctx, "collect", src, job)


def explore(ctx):
    """Step 1': task-free exploration of every site -> no-experience adapter; run it on the tasks of source sites only."""
    src, tgt = sites_of(ctx)
    opt, ev = ctx.cfg["explore"]["optimizer"], ctx.cfg["explore"]["source_eval"]

    def job(site, rep, log):
        tag = f"{site}_noexp"
        ep = run_explorer(ctx, site, tag, opt, rep, log)
        msg = describe(ep)
        if ep is None or site not in src:
            return msg + ("" if site in src else "  [target site: exploration only, no task is run]")
        if "eval" not in ep or ep["eval"].get("harness_errors"):
            ctx.run([script(ctx, "evaluate_adapters.py"), "--tags", tag, "--repeats", ev["repeats"], "--parallel", "1",
                     "--shards", ctx.cfg["agent"]["shards"], "--replica-base", rep, "--budget", ev["budget_usd"],
                     "--task-model", ctx.cfg["model"], *agent_args(ctx)[2:]],
                    env=child_env(ctx), check=False, log=log)
            ep = episode(ctx, tag)
        e = ep.get("eval")
        return msg + (f"; source tasks: check {e['check']:.3f} vs unadapted {e['base_check']:.3f}, infrastructure failures "
                      f"{e.get('harness_errors')}" if e else "; EVALUATION FAILED")

    parallel(ctx, "explore", src + [t for t in tgt if t not in src], job)
    usable = [s for s in src if (episode(ctx, f"{s}_noexp") or {}).get("eval")]
    profiled = [t for t in tgt if episode(ctx, f"{t}_noexp") is not None]
    with open(ctx.path("explore.json"), "w") as f:
        json.dump({"source_sites_with_experience": usable, "source_sites_dropped": [s for s in src if s not in usable],
                   "target_sites_with_profile": profiled, "target_sites_without_profile": [t for t in tgt if t not in profiled]},
                  f, indent=1)
    if not usable:
        raise SystemExit("explore: no source site has an evaluated episode; see " + ctx.path("logs", "explore"))


def _explored(ctx):
    p = ctx.path("explore.json")
    if not os.path.exists(p):
        raise SystemExit("run the explore stage first")
    return json.load(open(p))


def layer1(ctx):
    """Steps 2-3, general layer: one experience record per source site, then <= 12 lines of site-independent guidance."""
    train = _explored(ctx)["source_sites_with_experience"]
    c, rec = ctx.cfg["layer1"], ctx.path("experience", "records", mkdir=True)
    ctx.run([script(ctx, "distill.py"), "--sites", *train, "--out", rec, "--model", ctx.cfg["model"],
             "--effort", c["effort"], "--parallel", c["parallel"]], env=child_env(ctx))
    have = [s for s in train if os.path.exists(os.path.join(rec, f"{s}.json"))]
    if not have:
        raise SystemExit("layer1: no experience record was written")
    if len(have) < len(train):
        say(f"   [layer1] no record for: {[s for s in train if s not in have]}")
    g = ctx.path("experience", "guidance.txt")
    if not (os.path.exists(g) and open(g).read().strip()):
        ctx.run([script(ctx, "guidance.py"), "--train", *have, "--records", rec, "--out", ctx.path("experience"),
                 "--model", ctx.cfg["model"], "--effort", c["effort"]], env=child_env(ctx),
                log=os.path.join(ctx.path("logs", mkdir=True), "guidance.log"))
    if not open(g).read().strip():
        raise SystemExit("layer1: the guidance is empty; see " + ctx.path("experience", "guidance_input.txt"))
    say(f"   [layer1] {len(have)} records; guidance:\n" + open(g).read().rstrip())


def layer2(ctx):
    """Steps 2-3, site layer: brief from related source records, then the optimizer builds each target site's adapter."""
    _, tgt = sites_of(ctx)
    ex, c = _explored(ctx), ctx.cfg["layer2"]
    rec, briefs = ctx.path("experience", "records"), ctx.path("experience", "briefs", mkdir=True)
    train = [s for s in ex["source_sites_with_experience"] if os.path.exists(os.path.join(rec, f"{s}.json"))]
    profiled = [t for t in tgt if t in ex["target_sites_with_profile"]]
    if profiled:
        ctx.run([script(ctx, "brief.py"), "--targets", *profiled, "--train", *train, "--records", rec, "--out", briefs,
                 "--model", ctx.cfg["model"], "--effort", c["brief"]["effort"], "--parallel", c["brief"]["parallel"]],
                env=child_env(ctx))

    def job(site, rep, log):
        text = os.path.join(briefs, f"{site}.txt")
        if not os.path.exists(text):
            return "no brief (no task-free profile of this site, or the brief call failed): no site adapter"
        return describe(run_explorer(ctx, site, f"{site}_metaenv", c["optimizer"], rep, log, experience_text=text))

    parallel(ctx, "layer2", tgt, job)


def select(ctx):
    """Step 3: fix what each target site deploys: its locally validated adapter, else the shell; guidance on all."""
    _, tgt = sites_of(ctx)
    guide = ctx.path("experience", "guidance.txt")
    if not os.path.exists(guide):
        raise SystemExit("run the layer1 stage first")
    deploy = {"guidance_file": guide, "sites": {}}
    for s in tgt:
        ep = episode(ctx, f"{s}_metaenv")
        if ep and ep.get("code"):
            g = (ep.get("gate") or [{}])[-1]
            deploy["sites"][s] = {"adapter": f"auto.{s}_metaenv", "fallback": False,
                                  "actions": [a for a in g.get("actions", []) if a not in g.get("failing", [])],
                                  "actions_removed_by_gate": g.get("failing", [])}
        else:
            deploy["sites"][s] = {"adapter": "generic", "fallback": True,
                                  "reason": describe(ep) if ep else "no optimizer episode"}
    with open(ctx.path("deploy.json"), "w") as f:
        json.dump(deploy, f, indent=1)
    fb = [s for s, v in deploy["sites"].items() if v["fallback"]]
    say(f"   [select] {len(tgt) - len(fb)} site adapters" + (f"; adapter shell only on: {fb}" if fb else ""))


def _deploy(ctx):
    p = ctx.path("deploy.json")
    if not os.path.exists(p):
        raise SystemExit("run the select stage first")
    return json.load(open(p))


def evaluate(ctx):
    """Step 4: frozen agent with guidance and site adapter on every task of every target-fold site."""
    dep, c = _deploy(ctx), ctx.cfg["evaluate"]

    def job(site, rep, log):
        adapter, out = dep["sites"][site]["adapter"], []
        for k in range(int(c["repeats"])):
            d = run_dir_of(ctx, f"metaenv_{site}_r{k}", adapter)
            if not complete(d):
                run_agent(ctx, site, adapter, f"metaenv_{site}_r{k}", rep, c["budget_usd"], log,
                          env={"METAENV_GUIDE_FILE": dep["guidance_file"]})
            if not os.path.exists(os.path.join(d, "summary.json")):
                raise RuntimeError(f"no summary.json; see {log}")
            s = json.load(open(os.path.join(d, "summary.json")))["summary"]
            out.append(f"{s['n_tasks']} tasks, {s['terminations']}, infrastructure failures {len(infra_failed(d))}")
        return f"{adapter}: " + " | ".join(out)

    parallel(ctx, "evaluate", list(dep["sites"]), job)


def score(ctx):
    """Check pass rate: mean within a site, then over sites; 95% CI by bootstrap over sites (10,000 resamples)."""
    from metaenv import stats
    dep, c = _deploy(ctx), ctx.cfg["evaluate"]
    runs = {s: [d for d in (run_dir_of(ctx, f"metaenv_{s}_r{k}", v["adapter"]) for k in range(int(c["repeats"])))
                if os.path.exists(os.path.join(d, "summary.json"))] for s, v in dep["sites"].items()}
    rec = scoring.from_runs(runs, exclude=ctx.cfg["score"].get("exclude_sites") or [])
    rec["sites_with_adapter_shell_only"] = [s for s, v in dep["sites"].items() if v["fallback"]]
    rec["model"], rec["agent"] = ctx.cfg["model"], ctx.cfg["agent"]
    stats.write_score(ctx.path("score.json"), rec)


STAGES = {"collect": collect, "explore": explore, "layer1": layer1, "layer2": layer2, "select": select,
          "evaluate": evaluate, "score": score}
