"""Construct the modules of the TextStarCraft II agent from SOURCE games (opponent race Zerg), to be evaluated on
held-out opponents and maps.

Two layers, each one Python module with hooks into the decision loop (runner.py --module):
  layer 1  general capabilities and constraints of the agent in this world (how the fixed LLM behaves as an agent
           whatever the game situation: reply protocol, limits of the loop, feedback). Nothing game-specific.
  layer 2  what is specific to the environment (the game: preconditions of actions, economy, production), learned
           from the agent's games WITH layer 1 applied.

    python optimizer.py --layer 1 --runs base --train-opp Zerg --out <dir>/l1
    python optimizer.py --layer 2 --runs l1,l1_30 --train-opp Zerg --layer1 <dir>/l1.py --max-game-min 30.0 --out <dir>/l2
`--runs` are run tags below $TEXTSC2_OUT; TEXTSC2_SRC is the upstream source checkout.
Output: <out>.py, .json (changes, cost), _transcript.json, _games.pkl
"""
import argparse
import collections
import glob
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("TEXTSC2_SRC", "")  # upstream source checkout
PKG = os.path.join(SRC, "sc2_rl_agent", "starcraftenv_test")
OUT = os.environ.get("TEXTSC2_OUT", "")  # output root of runner.py
PRICES = {"gpt-6-luna": (0.10, 0.50)}
MAX_ADDED = 1500  # characters one module may add to the system prompt plus the per-decision message
# The prompts call the game runner "run.py"; the file the optimizer reads under that name is runner.py.
READABLE = {"run.py": os.path.join(HERE, "runner.py"), "env/bot/Protoss_bot.py": None, "utils/action_info.py": None,
            "prompt/prompt.py": None, "summarize/L1_summarize.py": None, "env/single_agent.py": None}
GAME_WORDS = (r"\b(pylon|gateway|nexus|probe|zealot|stalker|assimilator|cybernetics\w*|forge|stargate|robotics\w*|"
              r"zerg|terran|protoss|warpgate|chrono\w*|mineral|vespene|templar|immortal|colossus)\b")

COMMON = """You improve a fixed AI agent system that plays full games of StarCraft II (as Protoss, against the game's
built-in AI), by writing ONE Python module that hooks into the system's decision loop. The LLM inside the agent is
fixed, and so are the game, the opponent and the bot that carries out actions. What you can change is the layer
between the LLM and the game: what the LLM is told at each decision, how its reply becomes actions, which actions
are queued, and the settings of the loop.

The loop (run.py; the bot is env/bot/Protoss_bot.py). The game advances in environment steps (about 0.18 s of game
time each); the bot executes ONE action id per step (a no-op "EMPTY ACTION" when nothing is queued) and also does
some things by itself (worker distribution, defence, a scripted attack). Every `action_interval` steps the system
builds a message from the last `last_k` state summaries (summarize/L1_summarize.py over the bot's information
dict), sends system prompt + one worked example + this message to the LLM, extracts decisions from the reply with
a regular expression, maps each to an action name (utils/action_info.py), and spreads at most
action_window*action_mix_rate of them over the next action_window steps; the rest are dropped. The bot reports
for each executed action whether it failed and why (ctx.failed). A game ends by victory or defeat, or is stopped
at {max_min} minutes of game time and then counts as not won.

You are given the agent's games in TRAINING environments (every decision: message, raw reply, extracted decisions,
queued actions, what was executed and what failed since the previous decision, game score; the outcome) and the
source code. The module will be used against OTHER opponent races and on other maps, so nothing in it may depend
on a particular opponent, map or game.

Module format: a Python file defining any of these (all optional; standard library only):

    SETTINGS = {{"action_interval": 10, "last_k": 5, "n_decisions": 5, "action_window": 10, "action_mix_rate": 0.5}}
        Loop settings (these are the defaults; give only the ones you change). n_decisions is the K in the system
        prompt ("make K decisions"). More frequent decisions cost more LLM calls: keep action_interval >= 5.
    def system_prompt(text: str, ctx) -> str
    def user_prompt(text: str, ctx) -> str
        Rewrite the system prompt / the per-decision message (the state summaries).
    def on_reply(reply: str, ctx) -> None | str | dict
        Called with the LLM's raw reply before decisions are extracted. None leaves it, a str is used instead,
        {{"retry": text}} asks the LLM again with `text` appended to the same message (at most 2 times).
    def on_actions(actions: list, ctx) -> list
        Called with the action names mapped from the reply, before they are queued. Return the list to queue
        (names from ctx.actions). The LLM stays the decision maker: you may drop or reorder its actions, and add
        an action only as a precondition or repair of one it asked for (e.g. the building its unit needs).
        A module that queues its own plan regardless of the LLM's choices is rejected: at least 70% of what
        on_actions returns must be actions the LLM chose in that decision.

ctx: ctx.game_time ("mm:ss"), ctx.info (the bot's latest information dict: resource, building, unit, planning,
research, enemy), ctx.summaries (the state summaries in the message), ctx.executed / ctx.failed (action names
executed, and failure messages, since the previous decision), ctx.actions (dict id -> action name),
ctx.history (list of earlier decisions: game_time, actions, executed, failed), ctx.opp_race, ctx.map,
ctx.memory (dict for the game). A hook that raises is skipped for that call.

Tools: read_source / grep_source (run.py and the upstream environment), games (table of training games),
show_game, python (analysis code over all training games: measure how often something happens before you build
for it), test_module (replays the recorded decisions through your hooks offline and reports what they would have
done), probe_module (live check with the agent's LLM), submit. You have {budget} tool calls; use at least {min_calls} before submitting.

{layer}

Rules. Measure first, over ALL training games, with the python tool; then read a few games and the source at that
point; build only for what the numbers show. Build mechanisms and state facts; general advice to the agent ("be
careful", "plan ahead") has been tried and does not help. A module may add at most {max_added} characters to the
prompts. The reply of the LLM costs time and money in proportion to its length; a module may ask for a shorter
reply if the analysis is not needed for the decisions. In submit, list each change with the measurement that
supports it."""

LAYER1 = """YOUR LAYER: the general capabilities and constraints of this agent. Find how this LLM behaves as an agent in this
system irrespective of the game situation, and what the loop enforces or assumes that the agent does not know or
does not comply with. Audit over all training games:
  1. Reply: how often does the LLM's reply not become the actions it intended (nothing extracted, names not
     mapped), and in which forms? What does the system do then?
  2. Limits: what does the loop enforce that the agent is not told (how many decisions are kept, how they are
     spaced, how often it is asked), and what happens to the rest?
  3. Feedback: what does the agent learn about what happened to its earlier decisions (executed, failed and why)?
     Compare what the system knows (ctx.executed, ctx.failed, ctx.history) with what the message contains.
  4. Outcome: how do the games end, and what in the loop leads there?
This layer must not contain knowledge of the game (no unit, building or race names, no build orders): it has to
hold for any game played through such a loop. Game knowledge belongs to a second layer that is built later. Use
ctx.actions when the module needs action names."""

LAYER2 = """YOUR LAYER: what is specific to this environment, i.e. the game as this bot exposes it. A first module with the
general layer (reply protocol, loop limits, feedback) is ALREADY applied; its code is given below and the training
games were recorded with it. Do not repeat or undo it. Modules are applied in order (general layer first): its on_reply already returns the
normalized reply, so an on_reply of yours is not called; work through the prompts and on_actions. Audit over all
training games, and tie every finding to the OUTCOME (who won; the score, army supply and value killed over time):
  1. What separates better from worse: compare the stronger and the weaker training games, and the stretches
     within a game where the army grows with those where it collapses or stalls. Which decisions of the agent
     precede a collapse (e.g. sending the army out, what it spent on, what it stopped producing)?
  2. Failures: which actions fail and why (ctx.failed; the handlers in Protoss_bot.py show the exact preconditions
     and also what a failure message really means: read the handler before trusting the message)? A failed
     action costs one step slot and nothing else, and repeating an action until it becomes possible can be
     useful, so MEASURE whether removing a kind of failure would have changed production before you filter it.
  3. Idle capacity: when do resources pile up, supply block, production buildings stand idle?
  4. Information: what does the message omit that the bot knows or that the source shows (what the scripted
     parts do by themselves and when, e.g. the scripted attack and defence)?
An earlier module of this layer that only removed failing actions made the agent produce LESS and did not win
more. Prefer changes whose effect on the outcome you can argue from the training games.
Here game-specific content is wanted (preconditions checked or repaired in on_actions, facts in the prompt), as
long as it does not depend on a particular opponent race or map."""

TOOLS = [
    {"name": "read_source", "description": "Lines of a file: run.py (the runner with the hooks), env/bot/Protoss_bot.py, "
     "utils/action_info.py, prompt/prompt.py, summarize/L1_summarize.py, env/single_agent.py.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "grep_source", "description": "Regex search over those files.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "games", "description": "Table of training games: id, opponent, map, difficulty, outcome, game time, score.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "show_game", "description": "Decisions first..last of one training game: game time, reply (shortened), "
     "decisions, queued actions, executed, failed. With message_of=k also the full message and reply of decision k.",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "first": {"type": "integer"},
                                                     "last": {"type": "integer"}, "message_of": {"type": "integer"}},
                    "required": ["id"]}},
    {"name": "python", "description": "Run Python code. GAMES is the list of training games: dicts with id, opp, map, "
     "difficulty, win, result, timeout, game_seconds, score (final: score, killed_value_units, total_value_units, "
     "supply_army, workers, bases, minerals, ...), settings, system (the system prompt), and decisions = list of "
     "dicts with step, game_time, user (the message), summary, info (the bot's information dict), reply, "
     "decisions (extracted strings), unmapped, actions (queued names), dropped (count beyond the window), executed, "
     "failed, retries, score (dict at that time). Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "test_module", "description": "Load the module and replay recorded decisions through its hooks: reports "
     "exceptions, prompt growth, for which recorded replies on_reply asks for a retry or substitutes, and how "
     "on_actions changes the queued actions.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "probe_module", "description": "LIVE check (costs a little; at most 6 uses): builds the prompts of 8 "
     "recorded decision points with your module, asks the agent's LLM for real, and passes the real replies through "
     "your on_reply, the extraction and your on_actions. Use it whenever the module changes a prompt: the LLM's "
     "reply format changes with the prompt, and code written against the recorded replies may not match the new ones.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {
             "audit": {"type": "integer"}, "change": {"type": "string"}, "evidence": {"type": "string"}}}}},
         "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def load_games(runs, opps):
    games = []
    for run in runs:
        for d in sorted(glob.glob(os.path.join(OUT, run, "*"))):
            tr = os.path.join(d, "trace.jsonl")
            if not os.path.exists(tr):
                continue
            rows = [json.loads(l) for l in open(tr) if l.strip()]
            r = json.load(open(os.path.join(d, "result.json"))) if os.path.exists(os.path.join(d, "result.json")) else {}
            name = os.path.basename(d)
            opp = r.get("opp") or name.split("_")[0]
            if opp not in opps:
                continue
            for x in rows:
                x.setdefault("user", "chunk0: " + x.get("summary", ""))
                x.setdefault("info", {})
            sysp = os.path.join(d, "system.txt")
            games.append({"id": len(games), "run": run, "name": name, "opp": opp, "map": r.get("map") or name.split("_")[1],
                          "difficulty": r.get("difficulty") or name.split("_")[2], "win": bool(r.get("win")),
                          "result": r.get("result", "unfinished"), "timeout": r.get("timeout"),
                          "game_seconds": r.get("game_seconds"), "score": r.get("score") or (rows[-1].get("score") if rows else {}),
                          "settings": r.get("settings"), "system": open(sysp).read() if os.path.exists(sysp) else "",
                          "decisions": rows})
    return games


def t_read_source(a):
    path = a.get("path", "").lstrip("./")
    if path not in READABLE:
        return "not available (readable: " + ", ".join(READABLE) + ")"
    p = READABLE[path] or os.path.join(PKG, path)
    lines = open(p, errors="replace").read().splitlines()
    s = max(1, int(a.get("start") or 1))
    e = min(len(lines), int(a.get("end") or s + 199), s + 399)
    return f"{path} lines {s}-{e} of {len(lines)}\n" + "\n".join(f"{i}: {lines[i - 1][:400]}" for i in range(s, e + 1))


def t_grep_source(a):
    try:
        pat = re.compile(a.get("pattern", ""))
    except re.error as e:
        return f"bad regex: {e}"
    hits = []
    for name, p in READABLE.items():
        for i, l in enumerate(open(p or os.path.join(PKG, name), errors="replace").read().splitlines(), 1):
            if pat.search(l):
                hits.append(f"{name}:{i}: {l.rstrip()[:200]}")
    return "\n".join(hits[:80]) + (f"\n... {len(hits) - 80} more" if len(hits) > 80 else "") or "no match"


def fmt_t(s):
    return "?" if s is None else f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def t_games(games):
    L = [f"{len(games)} games; won {sum(g['win'] for g in games)}"]
    for g in games:
        sc = g["score"] or {}
        L.append(f"{g['id']:3d} {g['run']:8s} vs {g['opp']:8s} {g['map']:18s} {g['difficulty']:11s} {g['result']:16s}"
                 f"{' (time limit)' if g['timeout'] else ''} ended {fmt_t(g['game_seconds'])} decisions {len(g['decisions']):4d} "
                 f"score {sc.get('score')} army_supply {sc.get('supply_army')} workers {sc.get('workers')} bases {sc.get('bases')} "
                 f"killed {sc.get('killed_value_units')}")
    return "\n".join(L)


def t_show_game(a, games):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(games):
        return "no such game id"
    g = games[a["id"]]
    n = len(g["decisions"])
    first, last = max(1, int(a.get("first") or 1)), min(n, int(a.get("last") or min(n, 30)))
    L = [f"Game {g['id']} vs {g['opp']} on {g['map']} ({g['difficulty']}): {g['result']}; {n} decisions. Showing {first}-{last}."]
    k = a.get("message_of")
    if isinstance(k, int) and 1 <= k <= n:
        d = g["decisions"][k - 1]
        L.append(f"--- message of decision {k}\n{d['user'][:6000]}\n--- reply\n{d['reply'][:6000]}\n---")
    for i in range(first - 1, last):
        d = g["decisions"][i]
        L.append(f"{i + 1} [{d['game_time']}] reply {len(d['reply'])} chars, ends {d['reply'][-160:]!r}\n   decisions {d['decisions']} "
                 f"unmapped {d['unmapped']} queued {d['actions']} dropped {d['dropped']}\n   executed {d['executed']}\n   failed {d['failed']}")
    return "\n".join(L)[:16000]


def t_python(a, pkl):
    pre = f"import pickle, collections, re, json, ast\nGAMES = pickle.load(open({pkl!r}, 'rb'))\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(pre + a.get("code", ""))
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=180, cwd=tempfile.gettempdir())
        out = (r.stdout + ("\nSTDERR:\n" + r.stderr[-2000:] if r.stderr.strip() else "")).strip()
    except subprocess.TimeoutExpired:
        out = "timed out after 180 s"
    finally:
        os.unlink(f.name)
    return out[:8000] or "(no output; print what you need)"


class FakeCtx:
    def __init__(self, g, i, actions, memory):
        d = g["decisions"][i]
        self.actions, self.opp_race, self.map, self.memory = actions, g["opp"], g["map"], memory
        self.game_time, self.info = d["game_time"], d.get("info") or {}
        self.summaries = [s for s in re.split(r"(?:^|\n)chunk\d+: ", d["user"]) if s.strip()] or [d.get("summary", "")]
        self.executed, self.failed = list(d["executed"]), list(d["failed"])
        self.history = [{k: x[k] for k in ("game_time", "actions", "executed", "failed")} for x in g["decisions"][:i]]


def action_names():
    sys.path.insert(0, SRC)
    src = open(os.path.join(PKG, "utils", "action_info.py")).read()
    ns = {}
    exec(src, ns)  # pylint: disable=exec-used
    return dict(ns["ActionDescriptions"]("Protoss").flattened_actions)


def t_test_module(code, games, layer, system):
    try:
        compile(code, "module", "exec")
        bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M) if m.split(".")[0] not in sys.stdlib_module_names]
        if bad:
            return False, f"only the standard library may be imported; found {bad}"
        if layer == 1 and (hit := re.findall(GAME_WORDS, code, re.I)):
            return False, f"layer 1 must not contain game knowledge; the code mentions {sorted(set(h.lower() for h in hit))}"
        mod = {"__name__": "sc2_module"}
        exec(code, mod)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-1500:]
    hooks = [h for h in ("system_prompt", "user_prompt", "on_reply", "on_actions") if callable(mod.get(h))]
    st = mod.get("SETTINGS") or {}
    errs = []
    if not hooks and not st:
        return False, "the module defines no hook and no SETTINGS"
    if st and (not isinstance(st, dict) or any(k not in ("action_interval", "last_k", "n_decisions", "action_window", "action_mix_rate") for k in st)):
        errs.append("SETTINGS has unknown keys")
    if isinstance(st, dict) and st.get("action_interval", 10) < 5:
        errs.append("action_interval must be >= 5")
    names = action_names()
    valid = {v.upper() for v in names.values()}
    c, ex, grow, n, t0 = collections.Counter(), collections.defaultdict(list), 0, 0, time.time()
    for g in games:
        mem = {}
        for i, d in enumerate(g["decisions"]):
            ctx = FakeCtx(g, i, names, mem)
            n += 1
            try:
                add = 0
                if "system_prompt" in hooks:
                    s2 = mod["system_prompt"](system, ctx)
                    if not isinstance(s2, str) or not s2.strip():
                        errs.append("system_prompt must return a non-empty str")
                    else:
                        add += len(s2) - len(system)
                        c["system_changed"] += s2 != system
                        if s2 != system and not ex["system"]:
                            import difflib  # pylint: disable=import-outside-toplevel
                            ex["system"].append("\n".join(l for l in difflib.unified_diff(system.splitlines(), s2.splitlines(), lineterm="", n=0)
                                                          if not l.startswith(("---", "+++", "@@")))[:1500])
                if "user_prompt" in hooks:
                    u2 = mod["user_prompt"](d["user"], ctx)
                    if not isinstance(u2, str) or not u2.strip():
                        errs.append("user_prompt must return a non-empty str")
                    else:
                        add += len(u2) - len(d["user"])
                        c["user_changed"] += u2 != d["user"]
                        if u2 != d["user"] and len(ex["user"]) < 1 and i >= 5:
                            ex["user"].append(u2[-900:])
                grow = max(grow, add)
                if "on_reply" in hooks:
                    v = mod["on_reply"](d["reply"], ctx)
                    kind = "retry" if isinstance(v, dict) and v.get("retry") else "substitute" if isinstance(v, str) else "pass"
                    c[f"reply_{kind}_{'with' if d['actions'] else 'without'}"] += 1
                    if kind != "pass" and len(ex[kind]) < 2:
                        ex[kind].append(f"reply ending {d['reply'][-100:]!r} -> {str(v)[:240]!r}")
                if "on_actions" in hooks:
                    r = mod["on_actions"](list(d["actions"]), ctx)
                    if not isinstance(r, list):
                        errs.append("on_actions must return a list")
                    else:
                        inv = [x for x in r if str(x).upper() not in valid]
                        c["actions_invalid_names"] += len(inv)
                        c["out_total"] += len(r)
                        c["out_own"] += sum(1 for x in r if x not in d["actions"])
                        if r != d["actions"]:
                            c["actions_changed"] += 1
                            if len(ex["actions"]) < 4 and i % 7 == 3:
                                ex["actions"].append(f"[{d['game_time']}] {d['actions']} -> {r}")
            except Exception:  # pylint: disable=broad-exception-caught
                errs.append(f"game {g['id']} decision {i + 1}: " + traceback.format_exc()[-500:])
    if grow > MAX_ADDED:
        errs.append(f"the prompts grow by up to {grow} characters; the limit is {MAX_ADDED}.")
    if c["out_total"] and c["out_own"] > 0.3 * c["out_total"]:
        errs.append(f"on_actions returned {c['out_total']} actions over the replay, of which {c['out_own']} were not among the "
                    "LLM's choices in that decision; at most 30% may be added by the module.")
    if c["actions_invalid_names"]:
        errs.append(f"on_actions returned {c['actions_invalid_names']} names that are not in ctx.actions (they would be dropped)")
    rep = [f"hooks: {hooks}; SETTINGS: {st}; replayed {n} recorded decisions in {time.time() - t0:.1f}s",
           f"prompts: system changed {c['system_changed']}, message changed {c['user_changed']}, largest growth {grow} chars",
           f"on_reply on replies that yielded NO action: retry {c['reply_retry_without']}, substitute {c['reply_substitute_without']}, "
           f"left alone {c['reply_pass_without']}; on replies that yielded actions: retry {c['reply_retry_with']}, "
           f"substitute {c['reply_substitute_with']}, left alone {c['reply_pass_with']}",
           f"on_actions changed the queue in {c['actions_changed']} of {n} decisions",
           f"on_actions returned {c['out_total']} actions, {c['out_own']} of them not chosen by the LLM in that decision",
           "Note: the replay uses the recorded replies; with a changed prompt the real replies will differ."]
    for k, v in ex.items():
        rep += [f"  example ({k}): {x}" for x in v]
    if errs:
        rep.append(f"{len(errs)} ERRORS, first ones:\n" + "\n".join(errs[:4]))
    return not errs, "\n".join(rep)


def t_probe(code, games, system, args, n=8):
    """Live check: build the prompts of n recorded decision points with the module, ask the AGENT's LLM, and pass
    the real replies through on_reply / extraction / on_actions, exactly as runner.py does."""
    import difflib  # pylint: disable=import-outside-toplevel
    from metaenv.llm import make_client  # pylint: disable=import-outside-toplevel
    sys.path.insert(0, SRC)
    from sc2_rl_agent.starcraftenv_test.prompt.prompt import StarCraftIIPrompt_V4  # pylint: disable=import-outside-toplevel
    from sc2_rl_agent.starcraftenv_test.utils.action_info import ActionDescriptions  # pylint: disable=import-outside-toplevel
    mod = {"__name__": "sc2_module"}
    exec(code, mod)  # pylint: disable=exec-used
    l1 = {}
    if getattr(args, "layer1", ""):
        # as in runner.py: the layer-1 module is applied first. The recorded messages already contain its additions.
        exec(open(args.layer1).read(), l1)  # pylint: disable=exec-used
        own = dict(mod)
        mod = dict(own)
        mod["SETTINGS"] = {**(l1.get("SETTINGS") or {}), **(own.get("SETTINGS") or {})}
        if callable(l1.get("system_prompt")):
            mod["system_prompt"] = lambda t, c: (own["system_prompt"](l1["system_prompt"](t, c), c) if callable(own.get("system_prompt")) else l1["system_prompt"](t, c))
        if callable(l1.get("on_reply")):
            def _reply(r, c):
                v = l1["on_reply"](r, c)
                return v if v is not None or not callable(own.get("on_reply")) else own["on_reply"](r, c)
            mod["on_reply"] = _reply
        if callable(l1.get("on_actions")):
            mod["on_actions"] = lambda a, c: (own["on_actions"](l1["on_actions"](a, c), c) if callable(own.get("on_actions")) else l1["on_actions"](a, c))
    names = action_names()
    by_name = {v.upper(): k for k, v in names.items()}
    k = (mod.get("SETTINGS") or {}).get("n_decisions", 5)
    d = ActionDescriptions("Protoss")
    base_system, ex_in, ex_out = StarCraftIIPrompt_V4(race="Protoss", K=str(k), action_dict=d.action_descriptions).generate_prompts()
    ex_in = ex_in.format(K_1=k - 1)
    client = make_client(timeout=120, max_retries=2, tag="sc2-probe")
    pts = [(g, i) for g in games for i in range(len(g["decisions"]))]
    pts = [pts[int(j * (len(pts) - 1) / (n - 1))] for j in range(n)]
    L, ok, usd = [], 0, 0.0

    def ask(sy, us):
        nonlocal usd
        r = client.chat.completions.create(model=args.model, reasoning_effort=args.agent_effort, messages=[
            {"role": "system", "content": sy}, {"role": "user", "content": ex_in}, {"role": "assistant", "content": ex_out},
            {"role": "user", "content": us}])
        usd += r.usage.prompt_tokens / 1e6 * 0.10 + r.usage.completion_tokens / 1e6 * 0.50
        return r.choices[0].message.content or "", r.usage.completion_tokens

    for g, i in pts:
        dd = g["decisions"][i]
        ctx = FakeCtx(g, i, names, {})
        try:
            sy = mod["system_prompt"](base_system, ctx) if callable(mod.get("system_prompt")) else base_system
            us = mod["user_prompt"](dd["user"], ctx) if callable(mod.get("user_prompt")) else dd["user"]
            raw, toks = ask(sy, us)
            reply, retries = raw, 0
            while callable(mod.get("on_reply")) and retries <= 2:
                v = mod["on_reply"](reply, ctx)
                if isinstance(v, dict) and v.get("retry") and retries < 2:
                    retries += 1
                    reply, _ = ask(sy, us + "\n\n" + str(v["retry"]))
                    raw = reply
                    continue
                if isinstance(v, str):
                    reply = v
                break
            m = re.search(r"(?<=Decisions:)[\s\S]*", reply or "")
            decs = re.findall(r"\d+: <?([^>\n]+)>?", m.group()) if m else []
            acts = []
            for x in decs:
                u = x.strip().upper()
                if u not in by_name:
                    near = difflib.get_close_matches(u, list(by_name), n=1, cutoff=0.6)
                    if not near:
                        continue
                    u = near[0]
                acts.append(names[by_name[u]])
            if callable(mod.get("on_actions")):
                acts = [x for x in mod["on_actions"](acts, ctx) if str(x).upper() in by_name]
            ok += bool(acts)
            L.append(f"game {g['id']} [{dd['game_time']}]: LLM reply {toks} tokens, retries {retries}; raw reply ends "
                     f"{raw[-220:]!r}\n   after on_reply: {reply[-160:]!r}\n   QUEUED: {acts}")
        except Exception:  # pylint: disable=broad-exception-caught
            L.append(f"game {g['id']} decision {i + 1}: EXCEPTION " + traceback.format_exc()[-500:])
    head = (f"LIVE PROBE with the agent's LLM on {n} recorded decision points: {ok} of {n} produced at least one queued "
            f"action (without any module: {sum(bool(g['decisions'][i]['actions']) for g, i in pts)} of {n}).")
    return ok, n, usd, head + "\n" + "\n".join(L)


def propose(args):
    from metaenv.llm import make_client  # pylint: disable=import-outside-toplevel
    dest = args.out + ".py"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print("exists:", dest)
        return
    games = load_games(args.runs.split(","), args.train_opp.split(","))
    assert games, "no training games found"
    system_text = next((g["system"] for g in games if g["system"]), "")
    pkl = args.out + "_games.pkl"
    pickle.dump(games, open(pkl, "wb"))
    system = COMMON.format(max_min=args.max_game_min, budget=args.max_tool_calls, min_calls=args.min_tool_calls,
                           max_added=MAX_ADDED, layer=LAYER1 if args.layer == 1 else LAYER2)
    user = (f"{len(games)} training games (won {sum(g['win'] for g in games)}), opponent race(s): {args.train_opp}; runs: {args.runs}.\n")
    if args.layer == 2:
        user += "\nGENERAL-LAYER MODULE ALREADY APPLIED (do not repeat):\n```python\n" + open(args.layer1).read() + "\n```\n"
    user += "\nAnalyse, then write, test and submit the module."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = make_client(timeout=600, max_retries=3, tag="sc2-opt")
    sub, calls, usd, counts, forced_turns = None, 0, 0.0, collections.Counter(), 0
    probes = 0
    while sub is None and forced_turns < 4:
        forced = calls >= args.max_tool_calls - 1
        forced_turns += forced
        resp = client.chat.completions.create(
            model=args.model, reasoning_effort=args.effort, messages=msgs, tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "submit"}} if forced else "required")
        pin, pout = PRICES.get(args.model, (1, 5))
        usd += resp.usage.prompt_tokens / 1e6 * pin + resp.usage.completion_tokens / 1e6 * pout
        m = resp.choices[0].message
        msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [tc.model_dump() for tc in m.tool_calls or []]})
        for tc in m.tool_calls or []:
            calls += 1
            fn = tc.function.name
            counts[fn] += 1
            try:
                a = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                a, fn = {}, "bad_arguments"
            try:
                if fn == "read_source":
                    result = t_read_source(a)
                elif fn == "grep_source":
                    result = t_grep_source(a)
                elif fn == "games":
                    result = t_games(games)
                elif fn == "show_game":
                    result = t_show_game(a, games)
                elif fn == "python":
                    result = t_python(a, pkl)
                elif fn == "test_module":
                    result = t_test_module(a.get("code", ""), games, args.layer, system_text)[1]
                elif fn == "probe_module":
                    if probes >= 6:
                        result = "probe_module has been used 6 times; submit now."
                    else:
                        ok_t, rep_t = t_test_module(a.get("code", ""), games, args.layer, system_text)
                        if not ok_t:
                            result = "fix the offline replay first:\n" + rep_t
                        else:
                            probes += 1
                            _, _, cost, result = t_probe(a.get("code", ""), games, system_text, args)
                            usd += cost
                elif fn == "submit" and calls < args.min_tool_calls and not forced:
                    result = (f"NOT ACCEPTED YET: only {calls} tool calls used; use at least {args.min_tool_calls}. Measure with the "
                              "python tool how often each problem you fix occurs, and read the source at that point.")
                elif fn == "submit":
                    ok, rep = t_test_module(a.get("code", ""), games, args.layer, system_text)
                    if ok:
                        okp, np_, cost, prep = t_probe(a.get("code", ""), games, system_text, args)
                        usd += cost
                        if okp * 2 >= np_ or forced_turns >= 3:
                            sub, result = a, "accepted"
                            sub["probe"] = prep
                        else:
                            result = "REJECTED by the live probe: fewer than half of the decision points produced queued actions.\n" + prep
                    else:
                        result = "REJECTED by the offline replay:\n" + rep
                else:
                    result = "the arguments were not valid JSON" if fn == "bad_arguments" else f"unknown tool {fn}"
            except Exception:  # pylint: disable=broad-exception-caught
                result = "TOOL ERROR:\n" + traceback.format_exc()[-1200:]
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
        print(f"  [l{args.layer}] calls {calls} {dict(counts)} ${usd:.2f}", flush=True)
    json.dump(msgs, open(args.out + "_transcript.json", "w"), indent=1)
    if sub is None:
        raise SystemExit("optimizer did not produce a module")
    open(dest, "w").write(sub["code"])
    json.dump({"code": sub["code"], "changes": sub.get("changes"), "calls": calls, "tools": dict(counts), "usd": usd,
               "model": args.model, "effort": args.effort, "runs": args.runs, "layer": args.layer,
               "train_opp": args.train_opp, "probe": sub.get("probe")}, open(args.out + ".json", "w"), indent=1)
    print(f"wrote {dest}: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}")
    for ch in sub.get("changes") or []:
        print("  -", ch.get("change"), "|", str(ch.get("evidence"))[:240])


def minutes(text):
    """The limit is printed into the prompt as it is written here: "20" stays 20, "30.0" stays 30.0."""
    return int(text) if text.isdigit() else float(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True, choices=[1, 2])
    ap.add_argument("--runs", required=True, help="comma-separated run tags")
    ap.add_argument("--train-opp", default="Zerg", help="comma-separated opponent races whose games are shown")
    ap.add_argument("--layer1", default="")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--agent-effort", default="none", help="reasoning effort of the agent in the games (live probe)")
    ap.add_argument("--max-game-min", type=minutes, default=20,
                    help="game-time limit of the source games, as stated in the optimizer's prompt")
    ap.add_argument("--max-tool-calls", type=int, default=60)
    ap.add_argument("--min-tool-calls", type=int, default=25)
    args = ap.parse_args()
    if not (SRC and OUT):
        ap.error("set TEXTSC2_SRC (upstream source checkout) and TEXTSC2_OUT (output root of runner.py)")
    propose(args)


if __name__ == "__main__":
    main()
