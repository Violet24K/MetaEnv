"""MetaEnv on StarCraft II (TextStarCraft II): stages from source games to the win rate on held-out opponents.

Everything is written below the run directory:

    games/<tag>/<game>/     result.json, trace.jsonl (every decision), system.txt, log.txt, log/ (replay)
    logs/<tag>_<game>.log   console output of a game process (attempt by attempt)
    results/<tag>.jsonl     one row per finished game of a batch
    modules/l1.py, l2.py    the general and the game-specific module (+ .json, _transcript.json, _games.pkl)
    score.json

This file runs in the main environment. Games (runner.py) and the module optimizer (optimizer.py) run as
subprocesses in the `metaenv-starcraft2` environment.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time

from metaenv import stats

from . import score as scoring

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner.py")
OPTIMIZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optimizer.py")


def sc2_env(ctx):
    """Environment variables of the game runner and the optimizer."""
    game, src = os.path.join(ctx.data, "StarCraftII"), os.path.join(ctx.data, "source")
    if not (os.path.isdir(os.path.join(game, "Versions")) and os.path.isdir(os.path.join(src, "sc2_rl_agent"))):
        raise SystemExit(f"StarCraft II or the TextStarCraft II source is missing under {ctx.data}: "
                         "run scripts/setup/starcraft2.sh --accept-eula first")
    return {"SC2PATH": game, "TEXTSC2_SRC": src, "TEXTSC2_OUT": ctx.path("games", mkdir=True),
            "PYTHONDONTWRITEBYTECODE": "1"}


def read_split(ctx, name):
    """A split file -> [(opponent, map, difficulty, repetition)]."""
    games = []
    for line in open(os.path.join(ctx.splits, name)):
        if line.strip() and not line.startswith("#"):
            opp, map_name, difficulty, rep = line.split()
            games.append((opp, map_name, difficulty, int(rep)))
    return games


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # the game process, its bot process and StarCraft II itself
    except (ProcessLookupError, PermissionError):
        pass


def play(ctx, tag, split, max_game_min, modules=()):
    """Play every game of a split file that has no result yet, `agent.workers` at a time; return the result rows."""
    a = ctx.cfg["agent"]
    env = ctx.env(sc2_env(ctx))
    root = ctx.path("games", tag)
    # Games are only reused if they were played with the same modules: after a module is rebuilt, the games of the
    # batch are moved aside and played again.
    sig = hashlib.sha256("\0".join(open(m).read() for m in modules).encode()).hexdigest()
    sig_file = os.path.join(root, "modules.sha256")
    if os.path.isdir(root) and (open(sig_file).read().strip() if os.path.exists(sig_file) else sig) != sig:
        aside = f"{root}.replaced-{time.strftime('%Y%m%d-%H%M%S')}"
        print(f"[{tag}] the modules changed since these games were played; moving them to {aside}", flush=True)
        os.rename(root, aside)
    os.makedirs(root, exist_ok=True)
    with open(sig_file, "w") as f:
        f.write(sig + "\n")
    ctx.path("logs", mkdir=True)
    games = [f"{o}_{m}_{d}_{r}" for o, m, d, r in read_split(ctx, split)]
    spec = dict(zip(games, read_split(ctx, split)))

    def result(g):
        return os.path.join(root, g, "result.json")

    todo = [g for g in games if not os.path.exists(result(g))]
    print(f"[{tag}] {len(games)} games, {len(games) - len(todo)} already finished; modules: "
          f"{', '.join(os.path.basename(m) for m in modules) or 'none'}; limit {max_game_min} game minutes", flush=True)
    attempts, running, failed, last_launch = {g: 0 for g in todo}, {}, [], 0.0

    def launch(g):
        opp, map_name, difficulty, _ = spec[g]
        shutil.rmtree(os.path.join(root, g), ignore_errors=True)  # an unfinished attempt would be appended to
        attempts[g] += 1
        cmd = ctx.python() + [RUNNER, "--tag", tag, "--game", g, "--opp", opp, "--map", map_name,
                              "--difficulty", difficulty, "--ai-build", a["ai_build"], "--model", ctx.cfg["model"],
                              "--effort", str(a["effort"]), "--module", ",".join(modules),
                              "--max-game-min", str(max_game_min), "--game-budget", str(a["game_budget_usd"])]
        log = open(ctx.path("logs", f"{tag}_{g}.log"), "a")
        proc = subprocess.Popen(cmd, env=env, cwd=ctx.repo, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        log.close()
        running[g] = (proc, time.time())
        print(f"[{tag}] started {g} (attempt {attempts[g]})", flush=True)

    try:
        while todo or running:
            if todo and len(running) < int(a["workers"]) and time.time() - last_launch >= float(a["launch_stagger_s"]):
                launch(todo.pop(0))
                last_launch = time.time()
            for g, (proc, t0) in list(running.items()):
                age = (time.time() - t0) / 60
                trace = os.path.join(root, g, "trace.jsonl")
                started = os.path.exists(trace) and os.path.getsize(trace) > 0
                why = None
                if proc.poll() is None:
                    if age > float(a["wall_timeout_min"]):
                        why = f"still running after {age:.0f} min"
                    elif not started and age > float(a["start_timeout_min"]):
                        why = f"no decision after {age:.0f} min (StarCraft II did not start?)"
                    else:
                        continue
                kill_group(proc)
                proc.wait()
                del running[g]
                if os.path.exists(result(g)):
                    r = json.load(open(result(g)))
                    print(f"[{tag}] finished {g}: {r['result']}{' (time limit)' if r['timeout'] else ''}"
                          f"{' ERROR ' + str(r['error'])[:120] if r['error'] else ''}; game time "
                          f"{(r.get('game_seconds') or 0) / 60:.1f} min, {r['decisions']} decisions, ${r['usd']:.2f}, "
                          f"{r['wall_seconds'] / 60:.0f} min", flush=True)
                elif attempts[g] < int(a["attempts"]):
                    print(f"[{tag}] {g}: {why or 'the process ended without a result'}; starting it again", flush=True)
                    todo.append(g)
                else:
                    print(f"[{tag}] {g}: {why or 'the process ended without a result'}; giving up", flush=True)
                    failed.append(g)
            time.sleep(1)
    finally:
        for proc, _ in running.values():
            kill_group(proc)
    if failed:
        raise SystemExit(f"[{tag}] {len(failed)} game(s) left no result after {a['attempts']} attempts: {failed}. "
                         f"See {ctx.path('logs')} and rerun the stage; finished games are kept.")
    rows = [json.load(open(result(g))) for g in games]
    with open(ctx.path("results", mkdir=True) + f"/{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    errors = [r["game"] for r in rows if r["error"]]
    print(f"[{tag}] {len(rows)} games: {sum(r['win'] for r in rows)} won, "
          f"{sum(r['result'] == 'Result.Tie' for r in rows)} drawn, {sum(r['timeout'] for r in rows)} stopped at the "
          f"time limit, {len(errors)} with an error{' ' + str(errors) if errors else ''}", flush=True)
    return rows


def module(ctx, layer):
    return ctx.path("modules", mkdir=True) + f"/l{layer}"


def optimize(ctx, layer):
    c = ctx.cfg[f"layer{layer}"]
    out = module(ctx, layer)
    # metaenv.run skips a finished stage, so a module that exists here is being rebuilt on request
    for ext in (".py", ".json", "_transcript.json", "_games.pkl"):
        if os.path.exists(out + ext):
            os.remove(out + ext)
    argv = [OPTIMIZER, "--layer", layer, "--runs", ",".join(c["runs"]), "--train-opp", c["train_opp"], "--out", out,
            "--model", ctx.cfg["model"], "--effort", c["effort"], "--agent-effort", ctx.cfg["agent"]["effort"],
            "--max-game-min", c["max_game_min"], "--max-tool-calls", c["max_tool_calls"],
            "--min-tool-calls", c["min_tool_calls"]]
    if layer == 2:
        argv += ["--layer1", module(ctx, 1) + ".py"]
    env = sc2_env(ctx)
    env["TMPDIR"] = ctx.path("tmp", mkdir=True)  # scratch files of the optimizer's `python` tool
    ctx.run(argv, env=env)
    if not os.path.exists(out + ".py"):
        raise SystemExit(f"the layer-{layer} optimizer produced no module")


def collect(ctx):
    """Step 1: the unadapted agent plays the source games (opponent Zerg)."""
    for b in ctx.cfg["collect"]["batches"]:
        play(ctx, b["tag"], b["split"], b["max_game_min"])


def layer1(ctx):
    """Steps 2-3: construct the general module (layer 1) from those games and the interaction source code."""
    optimize(ctx, 1)


def collect_l1(ctx):
    """Step 1': the agent with the general module plays the source games."""
    for b in ctx.cfg["collect_l1"]["batches"]:
        play(ctx, b["tag"], b["split"], b["max_game_min"], [module(ctx, 1) + ".py"])


def layer2(ctx):
    """Steps 2-3: construct the game-specific module (layer 2) from the games played with the general module."""
    optimize(ctx, 2)


def evaluate(ctx):
    """Step 4: the agent with both modules plays the evaluation games (opponents Terran and Protoss)."""
    c = ctx.cfg["evaluate"]
    play(ctx, c["tag"], c["split"], c["max_game_min"], [module(ctx, 1) + ".py", module(ctx, 2) + ".py"])


def score(ctx):
    """Win rate (wins / games, draws not won) with a 95% bootstrap interval over game environments."""
    c = ctx.cfg["evaluate"]
    rows = scoring.load_rows(ctx.path("results", f"{c['tag']}.jsonl"))
    rec = scoring.compute(rows, ctx.cfg["score"]["source_opp"])
    stats.write_score(ctx.path("score.json"), rec)
    print(f"  wins {rec['wins']} / games {rec['games']} (draws {rec['draws']}); unweighted mean over environments "
          f"{rec['mean_over_environments']['score']:.1f} {rec['mean_over_environments']['ci95']}")
    if rec["error_rows_excluded"]:
        print(f"  WARNING: {len(rec['error_rows_excluded'])} game(s) ended with an error and are not scored: "
              f"{rec['error_rows_excluded']}")


STAGES = {"collect": collect, "layer1": layer1, "collect_l1": collect_l1, "layer2": layer2, "evaluate": evaluate,
          "score": score}
