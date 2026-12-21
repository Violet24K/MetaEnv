"""TextStarCraft II game runner with the MetaEnv module hooks. One game per process.

Uses upstream's environment (sc2_rl_agent.starcraftenv_test: Protoss bot, action set, L1 summary, V4 prompt)
unchanged. This script replaces upstream's agent class (ChatGPTAgent: old openai SDK, Chroma vector database):
the decision loop is the same (every `action_interval` environment steps the model reads the last `last_k`
state summaries and replies with decisions; decisions are mapped to action ids and spread over the next window).

Differences from upstream:
  - model calls go through metaenv.llm (reasoning model, no temperature);
  - a decision that is not an exact action name is mapped with difflib (upstream: nearest embedding in Chroma);
  - the game is stopped at --max-game-min of game time (upstream: no limit) and counted as not won;
  - maps are the ones in Blizzard's Linux 4.10 package (upstream's 2023 ladder maps do not load in 4.10);
  - replays are saved under the game's output directory (upstream: inside its own source tree).

Environment variables (set by pipeline.py): SC2PATH (the unpacked StarCraftII directory), TEXTSC2_SRC (upstream
source checkout), TEXTSC2_OUT (output root), OPENAI_API_KEY.

    python runner.py --tag base --game Zerg_AutomatonLE_Medium_0 --opp Zerg --difficulty Medium --map AutomatonLE \\
        --effort none --max-game-min 20

Output: $TEXTSC2_OUT/<tag>/<game>/ with result.json, trace.jsonl (every decision), system.txt, log.txt, log/ (replay).

Module hooks (every one optional; --module a.py,b.py, applied in order):
    SETTINGS = {"action_interval": 10, "last_k": 5, "n_decisions": 5, "action_window": 10, "action_mix_rate": 0.5}
    system_prompt(text, ctx) -> str
    user_prompt(text, ctx) -> str                     # the per-decision message (state summaries)
    on_reply(reply, ctx) -> None | str | {"retry": text}   # at most 2 retries per decision
    on_actions(actions, ctx) -> list[str]             # action names after extraction, before they are queued
ctx: game_time ("mm:ss"), info (latest raw state dict), summaries (list of str), executed / failed (lists since
     the last decision), actions (id -> name), history (past decisions), opp_race, map, memory (dict).
"""
import argparse
import difflib
import json
import os
import re
import sys
import time
import traceback
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("TEXTSC2_SRC", "")  # upstream source checkout
OUT = os.environ.get("TEXTSC2_OUT", "")  # output root
PRICES = {"gpt-6-luna": (0.10, 0.50)}  # USD per 1M input / output tokens (an estimate)
DEFAULTS = {"action_interval": 10, "last_k": 5, "n_decisions": 5, "action_window": 10, "action_mix_rate": 0.5}
HOOKS = ("system_prompt", "user_prompt", "on_reply", "on_actions")


def load_modules(paths):
    mods = []
    for p in [x for x in (paths or "").split(",") if x]:
        ns = {"__name__": "sc2_module"}
        exec(compile(open(p).read(), p, "exec"), ns)  # pylint: disable=exec-used
        mods.append(ns)
    return mods


class Ctx:
    def __init__(self, actions, opp_race, map_name):
        self.actions, self.opp_race, self.map = actions, opp_race, map_name
        self.memory, self.history = {}, []
        self.game_time, self.info, self.summaries, self.executed, self.failed = "00:00", {}, [], [], []


def extract_decisions(text):
    """Upstream utils/action_extractor.extract_actions_from_text."""
    m = re.search(r"(?<=Decisions:)[\s\S]*", text or "")
    return re.findall(r"\d+: <?([^>\n]+)>?", m.group()) if m else []


def patch_bot(max_game_min, out):
    """Report the game score each step and stop the game at the time limit. Runs in the parent before the game
    process is forked, so the child sees the patched class."""
    from sc2_rl_agent.starcraftenv_test.env.bot import Protoss_bot as pb
    # Upstream saves the replay to <directory of Protoss_bot.py>/../../log/<agent>_log/, i.e. inside its source
    # tree. It derives that directory from the module's __file__ when the game starts; pointing __file__ below the
    # output directory makes the replay land in <out>/log/ and leaves the source tree untouched.
    pb.__file__ = os.path.join(out, "env", "bot", "Protoss_bot.py")
    orig = pb.Protoss_Bot.on_step

    async def on_step(self, iteration):
        await orig(self, iteration)
        try:
            s = self.state.score
            with self.lock:
                self.transaction["score"] = {
                    "time": self.time, "score": s.score, "collected_minerals": s.collected_minerals,
                    "collected_vespene": s.collected_vespene, "spent_minerals": s.spent_minerals,
                    "spent_vespene": s.spent_vespene, "killed_value_units": s.killed_value_units,
                    "killed_value_structures": s.killed_value_structures, "total_value_units": s.total_value_units,
                    "total_value_structures": s.total_value_structures, "supply_used": self.supply_used,
                    "supply_army": self.supply_army, "workers": self.workers.amount,
                    "bases": self.townhalls.amount, "minerals": self.minerals, "vespene": self.vespene}
        except Exception:  # pylint: disable=broad-exception-caught
            pass
        if self.time >= max_game_min * 60:
            with self.lock:
                self.transaction["timeout"] = True
            await self.client.leave()

    pb.Protoss_Bot.on_step = on_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--game", required=True, help="name of this game (output directory)")
    ap.add_argument("--opp", default="Zerg")
    ap.add_argument("--difficulty", default="Medium")
    ap.add_argument("--ai-build", default="randombuild")
    ap.add_argument("--map", default="AutomatonLE")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--module", default="")
    ap.add_argument("--max-game-min", type=float, default=30.0)
    ap.add_argument("--game-budget", type=float, default=2.0, help="USD; the game is abandoned beyond this")
    args = ap.parse_args()

    if not (SRC and OUT):
        ap.error("set TEXTSC2_SRC (upstream source checkout) and TEXTSC2_OUT (output root)")
    out = os.path.abspath(os.path.join(OUT, args.tag, args.game))
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "result.json")):
        print("already done:", out)
        return
    log = open(os.path.join(out, "log.txt"), "a")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.path.insert(0, SRC)
    os.chdir(out)
    from metaenv.llm import make_client
    from sc2_rl_agent.starcraftenv_test.env.starcraft_env import StarCraftEnvSelector
    from sc2_rl_agent.starcraftenv_test.prompt.prompt import StarCraftIIPrompt_V4
    from sc2_rl_agent.starcraftenv_test.summarize.L1_summarize import generate_summarize_L1
    from sc2_rl_agent.starcraftenv_test.utils.action_info import ActionDescriptions

    mods = load_modules(args.module)
    cfg = dict(DEFAULTS)
    for m in mods:
        cfg.update({k: v for k, v in (m.get("SETTINGS") or {}).items() if k in DEFAULTS})
    patch_bot(args.max_game_min, out)
    env_args = argparse.Namespace(
        num_agents="single", env_type="text", map_pool=[args.map], map_idx=0, player_race="Protoss",
        opposite_race=args.opp, opposite_type="build_in", opposite_bot="", difficulty=args.difficulty,
        ai_build=args.ai_build, process_id=f"{args.tag}_{args.game}", current_time=time.strftime("%Y%m%d_%H%M%S"),
        agent_type="chatgpt", real_time=False)
    env = StarCraftEnvSelector(env_args).create_env()
    desc = ActionDescriptions("Protoss")
    names = dict(desc.flattened_actions)  # id -> name
    by_name = {v.upper(): k for k, v in names.items()}
    empty = len(names) - 1  # 'EMPTY ACTION' (upstream ChatGPTAgent.get_empty_action_idx)
    no_decision = desc.empty_action_id  # upstream passes this id when no decision is extracted; it is 3, TRAIN STALKER
    p = StarCraftIIPrompt_V4(race="Protoss", K=str(cfg["n_decisions"]), action_dict=desc.action_descriptions)
    system, ex_in, ex_out = p.generate_prompts()
    ex_in = ex_in.format(K_1=cfg["n_decisions"] - 1)
    ctx = Ctx(names, args.opp, args.map)
    open(os.path.join(out, "system.txt"), "w").write(system)

    hook_errors = []

    def hook(name, value, *extra):
        for m in mods:
            f = m.get(name)
            if not f:
                continue
            try:
                r = f(value, *extra)
                if r is not None:
                    value = r
            except Exception:  # pylint: disable=broad-exception-caught
                hook_errors.append(f"{name}: {traceback.format_exc()[-400:]}")
        return value

    client = make_client(timeout=300, max_retries=3, tag="textsc2")
    usage = {"calls": 0, "in": 0, "out": 0}
    pin, pout = PRICES.get(args.model, (1, 5))

    def usd():
        return usage["in"] / 1e6 * pin + usage["out"] / 1e6 * pout

    def ask(sys_text, user_text):
        r = client.chat.completions.create(
            model=args.model, reasoning_effort=args.effort,
            messages=[{"role": "system", "content": sys_text}, {"role": "user", "content": ex_in},
                      {"role": "assistant", "content": ex_out}, {"role": "user", "content": user_text}])
        usage["calls"] += 1
        usage["in"] += r.usage.prompt_tokens
        usage["out"] += r.usage.completion_tokens
        return r.choices[0].message.content or ""

    trace = open(os.path.join(out, "trace.jsonl"), "a")
    queue, summaries, executed, failed = deque(), deque(), [], []
    step, t0, error, n_retries, n_unmapped, n_decided = 0, time.time(), None, 0, 0, 0
    llm_errors = 0
    obs, _ = env.reset()
    done, result = False, None
    try:
        while not done:
            info = obs["information"]
            if obs.get("action_executed"):
                executed.append(obs["action_executed"])
            for f in obs.get("action_failures") or []:
                failed.append(f)
            command, flag = None, False
            if isinstance(info, dict):
                summaries.append(generate_summarize_L1(info))
                if step % cfg["action_interval"] == 0:
                    ctx.info, ctx.summaries = info, list(summaries)[-cfg["last_k"]:]
                    ctx.game_time = str((info.get("resource") or {}).get("game_time", ""))
                    ctx.executed = [a for a in executed if a != "EMPTY ACTION"]
                    ctx.failed = list(failed)
                    user = "\n".join(f"chunk{i}: {s}" for i, s in enumerate(ctx.summaries))
                    sys_text = hook("system_prompt", system, ctx)
                    user = hook("user_prompt", user, ctx)
                    reply, retries = "", 0
                    try:
                        reply = ask(sys_text, user)
                        while retries < 2:
                            r = None
                            for m in mods:
                                if m.get("on_reply"):
                                    try:
                                        r = m["on_reply"](reply, ctx)
                                    except Exception:  # pylint: disable=broad-exception-caught
                                        hook_errors.append(f"on_reply: {traceback.format_exc()[-400:]}")
                                    if r is not None:
                                        break
                            if isinstance(r, dict) and r.get("retry"):
                                retries += 1
                                reply = ask(sys_text, user + "\n\n" + str(r["retry"]))
                                continue
                            if isinstance(r, str):
                                reply = r
                            break
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        reply = ""
                        print("LLM error:", repr(e)[:300])
                        llm_errors += 1
                        if llm_errors >= 5:
                            error = "LLM errors: " + repr(e)[:300]
                            break
                    n_retries += retries
                    decisions = [d.strip() for d in extract_decisions(reply)]
                    acts, unmapped = [], []
                    for d in decisions:
                        u = d.upper()
                        if u not in by_name:
                            near = difflib.get_close_matches(u, list(by_name), n=1, cutoff=0.6)
                            if not near:
                                unmapped.append(d)
                                continue
                            u = near[0]
                        acts.append(names[by_name[u]])
                    acts = [a for a in hook("on_actions", acts, ctx) if str(a).upper() in by_name]
                    ids = [by_name[str(a).upper()] for a in acts]
                    if not decisions and not mods:
                        ids = [no_decision]  # upstream behaviour, kept for the unadapted agent only
                    n_unmapped += len(unmapped)
                    n_decided += 1
                    # upstream mix_actions: spread up to window*rate actions over the window, the rest are dropped
                    n_real = min(int(cfg["action_window"] * cfg["action_mix_rate"]), len(ids))
                    W = cfg["action_window"]
                    slots = {int(i * (W - 1) / (n_real - 1)) for i in range(n_real)} if n_real > 1 else ({0} if n_real else set())
                    it = iter(ids)
                    mixed = [next(it) if i in slots else empty for i in range(cfg["action_window"])]
                    queue.extend(mixed)
                    rec = {"step": step, "game_time": ctx.game_time, "summary": ctx.summaries[-1], "user": user, "info": info, "reply": reply,
                           "decisions": decisions, "unmapped": unmapped, "actions": acts, "dropped": len(ids) - n_real,
                           "executed": ctx.executed, "failed": ctx.failed, "retries": retries,
                           "score": dict(env.transaction.get("score") or {}), "usd": round(usd(), 4)}
                    trace.write(json.dumps(rec) + "\n")
                    trace.flush()
                    ctx.history.append({k: rec[k] for k in ("game_time", "actions", "executed", "failed")})
                    command, flag = reply, True
                    summaries.clear()
                    executed, failed = [], []
                    if usd() > args.game_budget:
                        error = "game budget exceeded"
                        break
                step += 1
                action = (queue.popleft() if queue else empty, command, flag)
            else:
                action = queue.popleft() if queue else empty
            obs, _, done, result, _ = env.step(action)
    except Exception:  # pylint: disable=broad-exception-caught
        error = traceback.format_exc()[-800:]
    score = dict(env.transaction.get("score") or {})
    timeout = bool(env.transaction.get("timeout"))
    res = {"tag": args.tag, "game": args.game, "opp": args.opp, "difficulty": args.difficulty, "map": args.map,
           "ai_build": args.ai_build, "result": str(result), "win": str(result) == "Result.Victory" and not timeout,
           "timeout": timeout, "error": error, "game_seconds": score.get("time"), "score": score,
           "decisions": n_decided, "retries": n_retries, "unmapped": n_unmapped, "usage": usage,
           "usd": round(usd(), 4), "wall_seconds": round(time.time() - t0, 1), "model": args.model,
           "effort": args.effort, "modules": args.module, "settings": cfg, "n_hook_errors": len(hook_errors),
           "hook_errors": hook_errors[:10]}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    try:
        if env.p is not None and env.p.is_alive():
            env.p.terminate()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
