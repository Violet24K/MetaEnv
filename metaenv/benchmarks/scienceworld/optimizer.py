"""Learn modules for the ScienceWorld agent loop from TRAINING variations of the 30 tasks; tested on test variations.

  layer 1  general: how the fixed LLM behaves as an agent in a text-command loop, whatever the world. No knowledge of
           this simulation (no object, place or command words): what it needs it takes from the interface at run time.
  layer 2  the environment: what is specific to ScienceWorld (its commands, its kinds of task, what the simulator
           counts), learned from games played WITH layer 1. Facts and state, not instructions for the next command.

    SCI_OUT=<dir> python optimizer.py --layer 1 --runs base_train1,base_train2 --sample trainA60.json --out mods/l1
    SCI_OUT=<dir> python optimizer.py --layer 2 --runs <layer-1 run> --sample trainA60.json --layer1 mods/l1.py --out mods/l2
Output: <out>.py, <out>.json (changes, trials, cost, the run tag of the trial whose module was taken),
<out>_transcript.json, <out>_games.pkl (the games the optimizer's python tool reads; a few hundred MB).

What the optimizer can read: the recorded TRAINING games named by --runs, the games of its own live trials on the
--sample training games, and the source of the agent loop (runner.py, shown to it under the name run.py). It is
given no development or test game and no score of one.

Two texts exist for the layer-2 instructions. LAYER2 is the text the paper's layer-2 module was learned with.
LAYER2_KINDS (--kinds) adds a fifth audit item and the requirement that the module defines kind(task), for use with
the per-kind acceptance of accept.py.
"""
import argparse
import collections
import difflib
import hashlib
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
OUT = os.environ.get("SCI_OUT") or sys.exit("set SCI_OUT to the directory the games are written to")
PRICES = tuple(float(x) for x in os.environ.get("METAENV_PRICES", "0.10,0.50").split(","))
SESSION = time.strftime("%m%d%H%M%S")
MAX_SYS = {1: 1500, 2: 3000}
MAX_OBS = 1200
READABLE = {"run.py": os.path.join(HERE, "runner.py")}     # the agent loop, under the name the instructions use
MAX_STEPS = 60          # set from --max-steps
REQUIRE_KIND = False    # set by --kinds
RUNNER_ARGS = []        # how trial games are played: set from the command line
READABLE_L2 = {}
WORLD_WORDS = (r"\b(thermometer|stove|fridge|freezer|beaker|kitchen|greenhouse|workshop|bathroom|bedroom|hallway|foundry|"
               r"flower ?pot|seed|plant|animal|water|paint|wire|battery|inclined|conductiv\w*|melt\w*|boil\w*|freez\w*|temperature|"
               r"focus|teleport|pour|pick up|put down|dunk|activate|deactivate|look around|science)\b")

COMMON = """You improve a fixed AI agent that acts in a text simulation, by writing ONE Python module that hooks into its
loop. The LLM inside the agent is fixed; the simulation, the tasks and the scoring are not modified.

The system (run.py): the agent gets a short system prompt and a first message (its task and a description of where
it is). Each turn the LLM replies with one line, which is sent to the simulation as a command; the simulation's
reply is the next message. One LLM reply = one command = one step. A game ends when the simulation ends it (task
completed, or failed for good) or after {max_steps} commands. The outcome is a SCORE from 0 to 100: the simulation
gives partial credit for sub-goals reached and 100 for a completed task; a task failed for good counts 0. The
simulation also reports at every step which commands it would accept now (ctx.valid, often several hundred), the
command forms that exist (ctx.templates), a description of the current location (ctx.look) and what the agent
carries (ctx.inventory). The agent is shown none of this unless a module shows it. The score is not available to
the agent or to a module during a game.

You are given the agent's games on TRAINING variations of the tasks (every command, whether the simulation knew it,
its reply, the score after each step, the commands that were valid at that moment; the final score). The module
will be used on OTHER variations (other objects, substances, starting rooms), so nothing in it may depend on a
particular variation.

Module format: a Python file defining any of these functions (all optional; standard library only):

    def system_prompt(text: str, ctx) -> str
        The system prompt. May add at most {max_sys} characters.
    def observation(text: str, ctx) -> str
        What the agent reads: the first message, then the simulation's reply to each command. Must contain the
        original text; may add at most {max_obs} characters. Everything added stays in the conversation and is paid
        again at every later step: add only what is needed at that moment.
    def on_action(action: str, ctx) -> None | str | {{"retry": note}}
        Called with the command the LLM wants to send. A str replaces it, but only if that str is in ctx.valid and
        close to the LLM's command (difflib ratio >= 0.6): a module may repair the FORM of a command, it may not
        choose the command. {{"retry": note}} asks the LLM once more with the note (one retry per step; costs one
        more LLM call). The module can never play by itself.

ctx: ctx.task (str), ctx.step (1-based number of the command being chosen; in `observation` the number of commands
sent so far), ctx.max_steps, ctx.valid (list of commands accepted now), ctx.templates (list of command forms such
as 'VERB OBJ in OBJ'), ctx.look, ctx.inventory, ctx.first_obs, ctx.history (list of dicts: action = what the LLM
wrote, sent = what was sent, obs = the simulation's reply), ctx.memory (dict for this game). A hook that raises is
skipped.

Tools you have: games (table), show_game, python (analysis over all training games), read_source, test_module
(offline replay of the recorded games through your hooks), trial (plays the training sample live WITH your module
and compares with the reference games), submit. You have {budget} tool calls and {trials} trials; use at least
{min_calls} calls before submitting.

{layer}

Rules.
- Measure first with the python tool over ALL training games; compare low-scoring with high-scoring games, and tie
  every finding to the score. Then read several low-scoring games in full: where does the score stop rising, and
  what did the agent do from there to the end?
- Build mechanisms and state facts. General advice ("be careful", "plan ahead", "explore systematically") does not
  help. Prefer information computed at the moment it is needed (from ctx.valid, ctx.templates, ctx.history) over
  long text in the system prompt.
- The offline replay cannot tell you how the LLM reacts to what your module shows it: only `trial` does. Use your
  trials on different mechanisms or on a module with and without one hook, so that you know what each hook does.
  Read games of the trial (they are added to the table under the trial's run name): what does the agent still
  get wrong WITH your module? Scores of single games vary between runs: look at the mean and at several games.
- The trial reports cost per game. A module that makes games several times more expensive needs a clear gain.
- submit is accepted only for the exact code of one of your trials (without hook errors): keep your last trial for
  the code you intend to submit. If you run out of tool calls, the trialed module with the best result is taken."""

LAYER1 = """YOUR LAYER: the GENERAL capabilities and constraints of this LLM as an agent in a command loop, whatever the world.
Audit over all training games:
  1. Protocol: how often is the LLM's line not a command the simulation knows? What does the simulation answer
     then, and what does the agent do next? Does the agent know which command forms exist? Are there replies of
     the simulation that ask the agent something (a choice, a number) and how does the agent handle them?
  2. Feedback: what does the agent learn from a reply about why a command did nothing? What does the system know
     at that moment (ctx.valid, ctx.templates, ctx.look, ctx.inventory) that the agent is not told?
  3. Progress: repetition (the same command or cycle again), commands left, how games that do not complete end
     (the simulation ended them, or the commands ran out, and doing what?).
  4. Memory: what the agent saw earlier in the game and does not use later.
  5. Irreversible outcomes: in the games the simulation ended as FAILED, what was the last command? Did the
     simulation carry out what the agent wrote (compare the agent's wording with the command echoed in the reply
     and with ctx.valid at that moment: an interface may match a loosely worded command to something else, or
     answer a question with a default)? Could the system have known, before sending, that the command was not
     exactly one of the valid ones, or that it was of a kind after which games end? A check before such a command
     is sent (on_action with a retry note computed from ctx.valid and ctx.history) costs one LLM call; a game ended
     as failed costs the whole game. Which kinds of command end games is something a module can learn at run
     time only if the interface says so; if it cannot be known without knowledge of this world, say so in
     `changes` and leave it to the second layer.
This layer must hold for ANY world played through such a loop, so the module must not contain knowledge of this
simulation: no object or place names, no command words of this simulation, no task procedures (a word list is
checked). It may use whatever the interface gives at run time (ctx.valid, ctx.templates, ctx.look, ctx.inventory,
ctx.history, the text of the replies). World knowledge belongs to a second layer that is built later (note such
findings in `changes` as out of scope)."""

LAYER2 = """YOUR LAYER: what is specific to THIS environment (the ScienceWorld simulation and its kinds of task). A general
module (layer 1) is ALREADY applied; its code is below and the training games were recorded with it. Do not repeat
or undo it, and do NOT copy its hooks: both modules are loaded together (its hooks run first). Here knowledge of the
world is wanted, as long as it does not depend on a particular variation (the test games are other variations of
the same kinds of task: other substances, objects, animals, starting places). Audit the training games:
  1. Kinds of task: group the games by the kind of task (the field `type`; the task sentence follows a pattern per
     kind). For each kind: which steps raised the score, and in which order? Where does the score stop in the
     games that did not complete, and what would the next credited step have been (compare with completed games
     of the same or a similar kind)? Which commands END a game with failure (a wrong choice that cannot be undone)?
  2. Commands of this simulation: which does the agent misuse or not know (exact form, what they need, what
     they do, e.g. commands that move between rooms, that select the object of the task, that wait)?
  3. The simulation's replies: which are misleading or omit what the agent needs (state of devices, time passing,
     where things are)?
  4. Steps: which kinds of task run out of commands, and on what are the commands spent?

CONSTRAINT (facts, not instructions): the LLM must remain the one who decides. The module must NOT tell the agent
which command to send next: no "next action", no "do X now", no naming one valid command as the thing to do. It MAY
state facts: what each kind of task requires and what the simulation counts (in the system prompt, or shown only
when the task is of that kind), the exact form and effect of commands, irreversible choices, and the state computed
from ctx.history / ctx.look / ctx.inventory (what the agent holds, where it has been, what it has observed so far,
which requirements are met). A module that scripts the agent's play is rejected by a reviewer."""

LAYER2_KINDS = """YOUR LAYER: what is specific to THIS environment (the ScienceWorld simulation and its kinds of task). A general
module (layer 1) is ALREADY applied; its code is below and the training games were recorded with it. Do not repeat
or undo it, and do NOT copy its hooks: both modules are loaded together (its hooks run first). Here knowledge of the
world is wanted, as long as it does not depend on a particular variation (the test games are other variations of
the same kinds of task: other substances, objects, animals, starting places). Audit the training games:
  1. Kinds of task: group the games by the kind of task (the field `type`; the task sentence follows a pattern per
     kind). For each kind: which steps raised the score, and in which order? Where does the score stop in the
     games that did not complete, and what would the next credited step have been (compare with completed games
     of the same or a similar kind)? Which commands END a game with failure (a wrong choice that cannot be undone)?
  2. Commands of this simulation: which does the agent misuse or not know (exact form, what they need, what
     they do, e.g. commands that move between rooms, that select the object of the task, that wait)?
  3. The simulation's replies: which are misleading or omit what the agent needs (state of devices, time passing,
     where things are)?
  4. Steps: which kinds of task run out of commands, and on what are the commands spent?
  5. Irreversible commands: list the games the simulation ended as FAILED with their last command. Which command
     form ends games, in which kinds of task, and what distinguishes the fatal uses from the uses that were
     credited (the object named vs the object the task names; what had or had not been done before; whether the
     simulation matched a loose wording to another object)? A check before such a command is sent (on_action
     returning a retry note that states the facts: what the task names, what the command would act on according
     to ctx.valid, what has been observed so far) costs one LLM call; a failed game costs the game.

KINDS. The module MUST define `def kind(task: str) -> str`: your grouping of the tasks by their task sentence ('' for
a task of no kind you handle). After you submit, the module is switched on PER KIND: it is kept only for the kinds
where games with it scored higher than games without it over several runs of training and held-back games, and is
switched off for the others (all its hooks then do nothing). So make the kinds fine enough that a kind you help is
not dropped together with one you harm, and make every hook depend only on things that belong to the task's kind.

CONSTRAINT (facts, not instructions): the LLM must remain the one who decides. The module must NOT tell the agent
which command to send next: no "next action", no "do X now", no naming one valid command as the thing to do. It MAY
state facts: what each kind of task requires and what the simulation counts (in the system prompt, or shown only
when the task is of that kind), the exact form and effect of commands, irreversible choices, and the state computed
from ctx.history / ctx.look / ctx.inventory (what the agent holds, where it has been, what it has observed so far,
which requirements are met). A module that scripts the agent's play is rejected by a reviewer."""

TOOLS = [
    {"name": "games", "description": "Table of training games: id, run, type (kind of task), final score, steps, commands not known, retries, how it ended.",
     "parameters": {"type": "object", "properties": {"below_score": {"type": "integer"}, "run": {"type": "string"}}}},
    {"name": "show_game", "description": "One game in full: task, first message, every step (what the LLM wrote, what was sent, "
     "known or not, the reply as the agent saw it, the score after the step, retries). With valid_at=k also the commands valid before step k.",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "first": {"type": "integer"},
                                                     "last": {"type": "integer"}, "valid_at": {"type": "integer"}}, "required": ["id"]}},
    {"name": "python", "description": "Run Python code. GAMES is the list of training games: dicts with id, run, game "
     "('<task>/<variation>'), type (kind of task), score (final, 0-100), completed, ended ('completed' | 'failed by the simulation' | "
     "'out of commands'), n_steps, task, first_obs, templates, system (the system prompt used), usd, and steps = list of "
     "dicts: step, action (what the LLM wrote), sent, valid (the simulation knew the command), obs (its reply), seen (the "
     "reply as the agent read it), score (after this step; -100 = failed for good), valid_before (commands valid when this "
     "command was chosen), look, inventory (after the step), retry_note, retry_first. Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "read_source", "description": "Lines of a source file (path, start, end, or grep=regex).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}, "grep": {"type": "string"}}, "required": ["path"]}},
    {"name": "test_module", "description": "Load the module and replay the recorded training games through its hooks: "
     "exceptions, system prompt growth, characters added to observations, for how many recorded commands on_action "
     "would retry or rewrite (split by known / not known to the simulation). Does not call the LLM.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "trial", "description": "Play the training sample live with this module and compare with the reference games "
     "on the same tasks (mean score, per kind of task, completed, steps, commands not known, retries, rewrites, cost, hook errors).",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module: the exact code of one of your trials.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {"change": {"type": "string"}, "evidence": {"type": "string"}}}}},
         "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def games_of(run, start=0, name=None):
    G = []
    p = os.path.join(OUT, run, "rows.jsonl")
    for line in open(p) if os.path.exists(p) else []:
        r = json.loads(line)
        d = os.path.join(OUT, run, r["game"].replace("/", "__"))
        if r.get("error") or not os.path.exists(os.path.join(d, "trace.jsonl")):
            continue
        rows = [json.loads(l) for l in open(os.path.join(d, "trace.jsonl")) if l.strip()]
        steps, val = [], rows[0]["valid"]
        for x in rows[1:]:
            steps.append({"step": x["step"], "action": x["action"], "sent": x["sent"], "valid": x["valid"], "obs": x["obs"],
                          "seen": x["seen"], "score": x["score"], "valid_before": val, "look": x["look"], "inventory": x["inventory"],
                          "retry_note": x.get("retry_note"), "retry_first": x.get("retry_first")})
            val = x["valid_list"]
        ended = "completed" if r["completed"] else "failed by the simulation" if rows[-1].get("done") else "out of commands"
        G.append({"id": start + len(G), "run": name or run, "game": r["game"], "type": r["type"], "score": r["score"], "completed": r["completed"],
                  "ended": ended, "n_steps": r["steps"], "task": rows[0]["obs"].split("\n\n")[0].replace("Your task: ", ""),
                  "first_obs": rows[0]["obs"], "first_seen": rows[0]["seen"], "templates": rows[0]["templates"], "look0": rows[0]["look"],
                  "inv0": rows[0]["inventory"], "system": open(os.path.join(d, "system.txt")).read(), "usd": r["usd"],
                  "n_hook_errors": r["n_hook_errors"], "hook_errors": r.get("hook_errors"), "steps": steps})
    return G


def t_games(a, G):
    rows = [g for g in G if (a.get("below_score") is None or g["score"] < a["below_score"]) and (not a.get("run") or g["run"] == a["run"])]
    by = collections.defaultdict(list)
    for g in rows:
        by[g["run"]].append(g["score"])
    head = "; ".join(f"{r}: mean score {sum(v) / len(v):.1f} over {len(v)}" for r, v in sorted(by.items()))
    return (f"{len(rows)} games. {head}\n" + "\n".join(
        f"{g['id']:4d} {g['run']:10s} {g['type'][:44]:44s} score {g['score']:3d} {g['n_steps']:2d} steps, "
        f"{sum(not s['valid'] for s in g['steps']):2d} not known, {sum(bool(s['retry_note']) for s in g['steps']):2d} retries, {g['ended']}"
        + (f" | last: {g['steps'][-1]['action'][:40]!r} -> {g['steps'][-1]['obs'][:50]!r}" if g['ended'].startswith('failed') and g['steps'] else "") for g in rows))[:18000]


def t_show_game(a, G):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(G):
        return "no such id"
    g = G[a["id"]]
    first, last = max(1, int(a.get("first") or 1)), min(len(g["steps"]), int(a.get("last") or len(g["steps"])))
    L = [f"game {g['id']} ({g['run']}, {g['game']}): final score {g['score']}, {g['ended']} after {g['n_steps']} steps",
         "FIRST MESSAGE (as the agent read it): " + g["first_seen"][:2500]]
    for s in g["steps"][first - 1:last]:
        if s["retry_note"]:
            L.append(f"   RETRY: the LLM wrote {s['retry_first']!r}; note: {s['retry_note'][:300]!r}")
        L.append(f"{s['step']:2d} > {s['action']}" + (f"   [sent as: {s['sent']}]" if s["sent"] != s["action"] else "") +
                 ("" if s["valid"] else "   [NOT KNOWN]") + f"   (score {s['score']})\n     {s['seen'][:700]}")
    k = a.get("valid_at")
    if isinstance(k, int) and 1 <= k <= len(g["steps"]):
        L.append(f"VALID before step {k}: " + json.dumps(g["steps"][k - 1]["valid_before"])[:6000])
    return "\n".join(L)[:20000]


def t_python(a, pkl):
    pre = f"import pickle, collections, re, json, difflib\nGAMES = pickle.load(open({pkl!r}, 'rb'))\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(pre + a.get("code", ""))
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=180, cwd=tempfile.gettempdir())
        out = (r.stdout + ("\nSTDERR:\n" + r.stderr[-2000:] if r.stderr.strip() else "")).strip()
    except subprocess.TimeoutExpired:
        out = "timed out after 180 s"
    finally:
        os.unlink(f.name)
    return out[:9000] or "(no output; print what you need)"


def t_read_source(a, layer):
    files = dict(READABLE, **(READABLE_L2 if layer == 2 else {}))
    p = files.get(a.get("path", ""))
    if not p:
        return "available: " + ", ".join(sorted(files))
    lines = open(p).read().splitlines()
    if a.get("grep"):
        try:
            pat = re.compile(a["grep"])
        except re.error as e:
            return f"bad regex: {e}"
        return "\n".join(f"{i}: {l[:220]}" for i, l in enumerate(lines, 1) if pat.search(l))[:9000] or "no match"
    s = max(1, int(a.get("start") or 1))
    e = min(len(lines), int(a.get("end") or s + 249), s + 399)
    return f"{a['path']} lines {s}-{e} of {len(lines)}\n" + "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


class FakeCtx:
    pass


def check_static(code, layer):
    try:
        compile(code, "module", "exec")
    except SyntaxError:
        return "MODULE FAILED TO COMPILE:\n" + traceback.format_exc()[-800:]
    bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M) if m.split(".")[0] not in sys.stdlib_module_names]
    if bad:
        return f"only the standard library may be imported; found {bad}"
    if layer == 1 and (hit := re.findall(WORLD_WORDS, code, re.I)):
        return f"layer 1 must not contain knowledge of this world; the code mentions {sorted({h.lower() for h in hit})}"
    return None


def t_test_module(code, G, layer):
    err = check_static(code, layer)
    if err:
        return False, err
    ns = {}
    try:
        exec(compile(code, "module", "exec"), ns)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-800:]
    hooks = {h: ns[h] for h in ("system_prompt", "observation", "on_action") if callable(ns.get(h))}
    if layer == 2 and REQUIRE_KIND and not callable(ns.get("kind")):
        return False, "a layer-2 module must define kind(task) -> str (see KINDS)"
    if not hooks:
        return False, "the module defines none of system_prompt, observation, on_action"
    errs, added_sys, added_obs, too_long, lost_text = [], 0, [], 0, 0
    act = collections.Counter()
    ex = []
    for g in G:
        ctx = FakeCtx()
        ctx.task, ctx.step, ctx.max_steps, ctx.history, ctx.memory, ctx.first_obs = g["task"], 0, MAX_STEPS, [], {}, g["first_obs"]
        ctx.valid = g["steps"][0]["valid_before"] if g["steps"] else []
        ctx.templates, ctx.look, ctx.inventory = g["templates"], g["look0"], g["inv0"]

        def call(name, value):
            nonlocal too_long, lost_text
            if name not in hooks:
                return None
            try:
                return hooks[name](value, ctx)
            except Exception:  # pylint: disable=broad-exception-caught
                errs.append(f"{name}: {traceback.format_exc()[-300:]}")
                return None
        r = call("system_prompt", g["system"])
        if isinstance(r, str):
            added_sys = max(added_sys, len(r) - len(g["system"]))
        seq = [(None, g["first_obs"])] + [(s, s["obs"]) for s in g["steps"]]
        for i, (s, obs) in enumerate(seq):
            if s is not None:
                ctx.step = s["step"]
                ctx.valid = s["valid_before"]
                r = call("on_action", s["action"])
                k = "known" if s["valid"] else "not known"
                act[(k, "total")] += 1
                if isinstance(r, dict) and r.get("retry"):
                    act[(k, "retry")] += 1
                    if len(ex) < 6:
                        ex.append(f"retry on {s['action']!r} ({k}): {str(r['retry'])[:200]!r}")
                elif isinstance(r, str) and r != s["action"]:
                    okr = r in ctx.valid and difflib.SequenceMatcher(None, s["action"].lower(), r.lower()).ratio() >= 0.6
                    act[(k, "rewrite ok" if okr else "rewrite DROPPED")] += 1
                    if len(ex) < 6:
                        ex.append(f"rewrite {s['action']!r} -> {r!r} ({'ok' if okr else 'DROPPED: not valid or not close'})")
                ctx.history.append({"action": s["action"], "sent": s["sent"], "obs": obs})
                ctx.valid = seq[i + 1][0]["valid_before"] if i + 1 < len(seq) else []
                ctx.look, ctx.inventory = s["look"], s["inventory"]
            r = call("observation", obs)
            if isinstance(r, str):
                if obs not in r:
                    lost_text += 1
                elif len(r) - len(obs) > MAX_OBS:
                    too_long += 1
                else:
                    added_obs.append(len(r) - len(obs))
    L = [f"replayed {len(G)} recorded games ({sum(len(g['steps']) for g in G)} commands). NOTE: the recorded commands were written without your module.",
         f"hook exceptions: {len(errs)}" + ("".join("\n  " + e.replace("\n", " ")[-260:] for e in errs[:3]) if errs else ""),
         f"system prompt: +{added_sys} characters (limit {MAX_SYS[layer]})",
         f"observation: changed {sum(1 for x in added_obs if x)} of {len(added_obs)}; mean added {sum(added_obs) / max(1, len(added_obs)):.0f} chars, "
         f"per game {sum(added_obs) / max(1, len(G)):.0f} chars; over the {MAX_OBS} limit: {too_long}; original text lost: {lost_text}"]
    for k in ("known", "not known"):
        L.append(f"on_action, recorded commands {k}: {act[(k, 'total')]}; retry {act[(k, 'retry')]}, rewrite ok {act[(k, 'rewrite ok')]}, rewrite dropped {act[(k, 'rewrite DROPPED')]}")
    L += ["  " + e for e in ex]
    ok = not errs and added_sys <= MAX_SYS[layer] and not too_long and not lost_text
    if not ok:
        L.append("NOT OK: fix exceptions / limits before a trial.")
    return ok, "\n".join(L)


def t_trial(code, G, layer, sample, ref, name, k, layer1, pkl):
    ok, rep = t_test_module(code, [g for g in G if not g["run"].startswith("trial")], layer)
    if not ok:
        return None, "NOT RUN, the offline replay failed:\n" + rep
    tag = f"opt_{name}_{SESSION}_t{k}"
    path = os.path.join(OUT, tag + ".py")
    open(path, "w").write(code)
    mods = ",".join([m for m in (layer1,) if m] + [path])
    subprocess.run([sys.executable, os.path.join(HERE, "runner.py"), tag, "--games", sample, "--module", mods] + RUNNER_ARGS,
                   stdout=open(os.path.join(OUT, tag + ".log"), "w"), stderr=subprocess.STDOUT, check=False)
    new = games_of(tag, start=len(G), name=f"trial{k}")
    G.extend(new)
    pickle.dump(G, open(pkl, "wb"))
    if not new:
        return None, "the trial produced no games: " + open(os.path.join(OUT, tag + ".log")).read()[-600:]
    by = collections.defaultdict(lambda: [0.0, 0, 0.0])
    for g in new:
        b = by[g["type"]]
        b[0] += g["score"]
        b[1] += 1
        b[2] += ref.get(g["game"], 0)
    n = len(new)
    mean, refm = sum(g["score"] for g in new) / n, sum(ref.get(g["game"], 0) for g in new) / n
    st = [s for g in new for s in g["steps"]]
    herr = sum(g["n_hook_errors"] for g in new)
    he = [e for g in new for e in (g["hook_errors"] or [])][:3]
    refg = [g for g in G if g["game"] in ref and not g["run"].startswith("trial")]
    diff = sorted(((g["score"] - ref.get(g["game"], 0), g) for g in new), key=lambda x: x[0])
    L = [f"trial {k} (run name 'trial{k}'): mean score {mean:.1f} over {n} games; reference games on the same tasks: {refm:.1f}; "
         f"completed {sum(g['completed'] for g in new)}/{n}",
         "  by kind of task (score, reference): " + "; ".join(f"{t} {b[0] / b[1]:.0f} ({b[2] / b[1]:.0f})" for t, b in sorted(by.items())),
         f"  steps per game {len(st) / n:.1f} (reference {sum(g['n_steps'] for g in refg) / max(1, len(refg)):.1f}); commands not known {sum(not s['valid'] for s in st)} of {len(st)}; "
         f"retries {sum(bool(s['retry_note']) for s in st)} (the LLM changed its command in {sum(bool(s['retry_note']) and s['retry_first'] != s['action'] for s in st)}); "
         f"rewrites {sum(s['sent'] != s['action'] for s in st)}; ended: " + ", ".join(f"{v} {k}" for k, v in collections.Counter(g['ended'] for g in new).items()),
         f"  cost per game ${sum(g['usd'] for g in new) / n:.4f} (reference ${sum(g['usd'] for g in refg) / max(1, len(refg)):.4f}); hook errors {herr}" + "".join("\n    " + str(e)[-240:] for e in he),
         "  largest losses vs reference (id: change): " + ", ".join(f"{g['id']}: {d:+.0f}" for d, g in diff[:8] if d < 0),
         "  largest gains vs reference (id: change): " + ", ".join(f"{g['id']}: {d:+.0f}" for d, g in diff[::-1][:8] if d > 0),
         "  Single games vary between runs by tens of points; a difference of a few points in the mean is noise."]
    return {"code": code, "run": tag, "hash": hashlib.md5(code.encode()).hexdigest(), "score": mean, "n": n, "reference": refm, "hook_errors": herr,
            "usd": sum(g["usd"] for g in new), "usd_per_game": sum(g["usd"] for g in new) / n}, "\n".join(L)


def propose(args):
    from metaenv.llm import make_client
    name = os.path.basename(args.out)
    G = []
    for run in args.runs.split(","):
        G += games_of(run, start=len(G))
    assert G, "no training games found"
    pkl = args.out + "_games.pkl"
    pickle.dump(G, open(pkl, "wb"))
    sample_games = set(json.load(open(args.sample)))
    by = collections.defaultdict(list)
    for g in G:
        if g["game"] in sample_games:
            by[g["game"]].append(g["score"])
    ref = {k: sum(v) / len(v) for k, v in by.items()}
    system = COMMON.format(max_steps=args.max_steps, max_sys=MAX_SYS[args.layer], max_obs=MAX_OBS, budget=args.max_tool_calls, min_calls=args.min_tool_calls,
                           trials=args.trials, layer=LAYER1 if args.layer == 1 else LAYER2_KINDS if args.kinds else LAYER2)
    user = (f"{len(G)} training games, runs {args.runs}: mean score {sum(g['score'] for g in G) / len(G):.1f}, completed {sum(g['completed'] for g in G)}/{len(G)}.\n"
            f"Trial sample: {len(sample_games)} training games (reference mean score {sum(ref.values()) / max(1, len(ref)):.1f}).\n")
    if args.layer == 2:
        user += "\nGENERAL-LAYER MODULE ALREADY APPLIED (do not repeat, do not copy):\n```python\n" + open(args.layer1).read() + "\n```\n"
    user += "\nAnalyse, then write, test, trial and submit the module."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = make_client(timeout=900, max_retries=3, tag="scienceworld-opt")
    sub, calls, usd, counts, forced_turns, trials = None, 0, 0.0, collections.Counter(), 0, []
    while sub is None and forced_turns < 4:
        forced = calls >= args.max_tool_calls - 1
        forced_turns += forced
        resp = client.chat.completions.create(
            model=args.model, reasoning_effort=args.effort, messages=msgs, tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "submit"}} if forced else "required")
        usd += resp.usage.prompt_tokens / 1e6 * PRICES[0] + resp.usage.completion_tokens / 1e6 * PRICES[1]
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
            base = [g for g in G if not g["run"].startswith("trial")]
            try:
                if fn == "games":
                    result = t_games(a, G)
                elif fn == "show_game":
                    result = t_show_game(a, G)
                elif fn == "python":
                    result = t_python(a, pkl)
                elif fn == "read_source":
                    result = t_read_source(a, args.layer)
                elif fn == "test_module":
                    result = t_test_module(a.get("code", ""), base, args.layer)[1]
                elif fn == "trial":
                    if len(trials) >= args.trials:
                        result = f"no trials left ({args.trials} used)"
                    else:
                        t, result = t_trial(a.get("code", ""), G, args.layer, args.sample, ref, name, len(trials) + 1, args.layer1, pkl)
                        if t:
                            trials.append(t)
                            usd += t["usd"]
                elif fn == "submit":
                    h = hashlib.md5(a.get("code", "").encode()).hexdigest()
                    t = next((x for x in trials if x["hash"] == h), None)
                    last_chance = forced or calls >= args.max_tool_calls - 3
                    if calls < args.min_tool_calls and not forced:
                        result = f"NOT ACCEPTED YET: only {calls} tool calls used; use at least {args.min_tool_calls}."
                    elif t is not None and not t["hook_errors"]:
                        sub, result = a, "accepted"
                    elif not last_chance:
                        result = ("NOT ACCEPTED: this exact code has not been run in a trial without hook errors. Submit the exact code "
                                  "of one of your trials" + (" or trial this code first." if len(trials) < args.trials else "."))
                    else:
                        good = [x for x in trials if not x["hook_errors"]] or trials
                        if good:
                            best = max(good, key=lambda x: x["score"])
                            sub = {"code": best["code"], "changes": [{"change": "FALLBACK: the submitted code was not trialed; the best trialed module was taken.",
                                                                      "evidence": f"trial mean score {best['score']:.1f} vs {best['reference']:.1f}"}] + (a.get("changes") or [])}
                            result = "accepted (best trialed module taken)"
                        else:
                            result = "NOT ACCEPTED: no trial."
                else:
                    result = "the arguments were not valid JSON" if fn == "bad_arguments" else f"unknown tool {fn}"
            except Exception:  # pylint: disable=broad-exception-caught
                result = "TOOL ERROR:\n" + traceback.format_exc()[-1200:]
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(result) + f"\n[tool calls left: {args.max_tool_calls - calls}; trials left: {args.trials - len(trials)}]"})
        print(f"  [{name}] calls {calls} {dict(counts)} ${usd:.2f}", flush=True)
        json.dump(msgs, open(args.out + "_transcript.json", "w"), indent=1)
    if sub is None:
        raise SystemExit("optimizer did not produce a module")
    open(args.out + ".py", "w").write(sub["code"])
    taken = hashlib.md5(sub["code"].encode()).hexdigest()
    json.dump({"changes": sub.get("changes"), "calls": calls, "tools": dict(counts), "usd": usd,
               "trial_run": next(t["run"] for t in trials if t["hash"] == taken),
               "trials": [{k: v for k, v in t.items() if k != "code"} for t in trials], "model": args.model, "effort": args.effort,
               "runs": args.runs, "layer": args.layer, "sample": args.sample}, open(args.out + ".json", "w"), indent=1)
    print(f"wrote {args.out}.py: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}; trials {[(round(t['score'], 1), t['n'], round(t['reference'], 1), round(t['usd_per_game'], 4)) for t in trials]}")
    for ch in sub.get("changes") or []:
        print("  -", ch.get("change"), "|", str(ch.get("evidence"))[:240])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True, choices=[1, 2])
    ap.add_argument("--runs", required=True, help="comma-separated run tags (training games)")
    ap.add_argument("--sample", required=True, help="json list of training games for the live trials")
    ap.add_argument("--layer1", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tool-calls", type=int, default=45)
    ap.add_argument("--min-tool-calls", type=int, default=15)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--kinds", action="store_true", help="layer 2: the instructions that require kind(task), for per-kind acceptance")
    ap.add_argument("--exec-model", default="gpt-6-luna", help="the agent's model in the live trials")
    ap.add_argument("--exec-effort", default="low")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--simplifications", default="easy")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    assert args.layer == 1 or args.layer1, "layer 2 needs --layer1"
    global MAX_STEPS, REQUIRE_KIND  # pylint: disable=global-statement
    MAX_STEPS, REQUIRE_KIND = args.max_steps, args.layer == 2 and args.kinds
    RUNNER_ARGS[:] = ["--model", args.exec_model, "--effort", args.exec_effort, "--max-steps", str(args.max_steps),
                      "--simplifications", args.simplifications, "--workers", str(args.workers)]
    args.sample = os.path.abspath(args.sample)
    args.layer1 = os.path.abspath(args.layer1) if args.layer1 else ""
    propose(args)


if __name__ == "__main__":
    main()
