"""Learn modules for the EB-ALFRED agent loop from episodes in DEVELOPMENT scenes; tested on other scenes.

  layer 1  general: how the fixed LLM behaves as an agent in a loop of "one image -> a plan of skills", whatever the
           household, the objects and the task types. No knowledge of the environment.
  layer 2  the environment: what is specific to these simulated homes and to this skill interface, learned from
           episodes played WITH layer 1. Facts and state, not the next action.

    python optimizer.py --layer 1 --runs base_dev --sample trial48.json --out <dir>/l1
    python optimizer.py --layer 2 --runs l1_dev --sample trial48.json --layer1 <dir>/l1.py --out <dir>/l2
Runs are read from, and trials are written to, $EB_OUT (see runner.py). Output: <out>.py, <out>.json (changes, trials,
cost), <out>_transcript.json, <out>_episodes.pkl.

What the optimizer can read: the development episodes named by --runs (with, for analysis only, progress, task type and
success), the episodes of its own trials on the --sample tasks (development tasks), the source of runner.py (under the
name run_alf.py, the name the prompts use), and for layer 2 the layer-1 module. Nothing of the test scenes.

Note on check_static: it uses sys.stdlib_module_names, which exists from Python 3.10 on. The paper's runs used
Python 3.9 (as envs/ebalfred pins), where a module that contains an import statement makes test_module / trial return
a tool error, so the learned modules import nothing. The line is left as it was.
"""
import argparse
import collections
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
sys.path.insert(0, HERE)
import runner as run_alf  # noqa: E402  (the prompts and the read_source tool call this file run_alf.py)

OUT = run_alf.OUT
PRICES = (0.10, 0.50)
TRIAL = {"workers": 16, "model": "gpt-6-luna", "effort": "low"}  # how a trial is played; set from the command line
SESSION = time.strftime("%m%d%H%M%S")
MAX_ADD = {1: 1800, 2: 2500}
READABLE = {"run_alf.py": os.path.join(HERE, "runner.py")}
WORLD_WORDS = (r"\b(kitchen|bedroom|living ?room|bathroom|counter\w*|island|table\w*|sofa|couch|bed|fridge|refrigerator|stove\w*|sink\w*|"
               r"cabinet|chair|desk|dresser|shel(?:f|ves)|drawer|toaster|microwave|laptop|pillow|garbage\w*|lamp|faucet|toilet\w*|bathtub\w*|"
               r"television|tv|knife|butterknife|fork|spoon|ladle|spatula|pot|pan|mug|cup|bowl|plate|bread|tomato|lettuce|potato|apple|egg|"
               r"soap\w*|towel\w*|cloth|book|pen|pencil|keychain|creditcard|cellphone|remote\w*|box|vase|statue|candle|"
               r"heat\w*|cool\w*|chill\w*|rins\w*|wash\w*|cook\w*)\b")

COMMON = """You improve a fixed AI agent that does household tasks in simulated homes, by writing ONE Python module that hooks into its
loop. The LLM inside the agent is fixed; the simulator, the tasks, the skills, the step limit and the scoring are not
modified.

The system (run_alf.py, with the benchmark's own planner): the agent is a robot in one room (kitchen, living room,
bedroom or bathroom) and gets an instruction ("Put a clean ladle on a counter", or a longer / indirect wording of such
a task). At each planner call the LLM receives ONE first-person image (500x500) and a text prompt, and replies with
JSON: visual_state_description, reasoning_and_reflection, language_plan, executable_plan (a list of skills, each with
action_id and action_name). The skills of the plan are executed one by one; execution stops at the first skill the
simulator reports as invalid, or when the plan is finished, and the planner is called again with the new image. The
skills are a numbered list that depends on the scene (170 to 250 entries): "find a X" (the robot is moved next to X by
the environment), "pick up the X", "put down the object in hand" (onto / into the receptacle found last), "drop the
object in hand", "open the X", "close the X", "turn on the X", "turn off the X", "slice the X". Several instances of
a type appear as X, X_2, X_3. An episode SUCCEEDS as soon as the hidden goal conditions of the task hold, and FAILS
after {max_steps} executed skills or 10 invalid actions (an unparsable reply counts as one). There is no "done" skill.
The agent is never told that it succeeded, how many goal conditions hold, or where objects are, except through the
feedback texts.

The text prompt of a call is: a fixed system text with the skill list, guidelines and 10 worked examples, the
instruction, the list of ALL skills executed so far with the simulator's feedback for each ("Last action executed
successfully." or "Last action is invalid." with a reason), and the reply format. The LLM keeps no conversation: it
does not see its earlier images or its earlier replies, only that list. One prompt is shown below.

You are given the agent's episodes in DEVELOPMENT scenes (every call: what the LLM wrote, its plan, each executed
skill with the feedback; and, FOR YOUR ANALYSIS ONLY, the fraction of goal conditions met after each skill, the
task type, and whether the episode succeeded). The module will be used in OTHER scenes (other rooms of the same four
kinds, other object placements, tasks of the same kinds), so nothing in it may depend on a particular scene.

Module format: a Python file defining any of these functions (all optional; standard library only):

    def prompt(text: str, ctx) -> str
        The text prompt of a planner call. Must contain the original text; may add at most {max_add} characters
        (before or after it). Nothing persists between calls except what you add again.
    def on_plan(plan: list, ctx) -> None | list | {{"retry": note}}
        Called with the skill ids the LLM returned. A list replaces the plan only if it is a non-empty subsequence
        of it: a module may DROP skills (e.g. cut a plan short), it may never add or choose a skill.
        {{"retry": note}} asks the LLM once more at this call with the note and the same image (one retry per call;
        costs one more LLM call; the retried plan is executed as it is).

ctx: ctx.instruction, ctx.actions (the skill names of this scene; the index is the skill id), ctx.step (skills
executed so far), ctx.max_steps, ctx.invalid (invalid actions so far), ctx.max_invalid, ctx.call (1-based number of
this planner call), ctx.history (one dict per EARLIER call: reply = the LLM's JSON as a dict; planned = the LLM's plan
(ids); kept = the plan after modules; executed = list of dicts action_id, action, ok, feedback), ctx.memory (dict for
this episode). A module gets exactly what the agent gets: NO goal conditions, NO progress, NO success signal, no
object positions, no simulator state, no image. It may compute things from the agent's own executed skills and their
feedback (for example what the robot holds, what is open, what was already tried). A hook that raises is skipped.

Tools you have: episodes (table), show_episode, python (analysis over all development episodes), read_source,
test_module (offline replay of the recorded episodes through your hooks), trial (plays the trial sample live WITH your
module and compares with the reference episodes), submit. You have {budget} tool calls and {trials} trials; use at
least {min_calls} calls before submitting.

{layer}

Rules.
- Measure first with the python tool over ALL development episodes; compare failed with successful episodes and tie
  every finding to success. Then read several failed episodes in full: from which skill on does the progress stop,
  and what did the agent do from there to the end? A solved episode ends by itself; an episode in which every skill
  "executed successfully" and that still goes on has NOT met the goal.
- Build mechanisms and state facts. General advice ("be careful", "plan ahead") does not help. Prefer information
  computed at the moment it is needed (from ctx.history) over long fixed text.
- The offline replay cannot tell you how the LLM reacts to what your module shows it: only `trial` does. Read
  episodes of the trial (they are added to the table under the trial's run name): what does the agent still get wrong
  WITH your module? The outcome of a single episode varies between runs (about one episode in eight flips): look at
  the success rate over the sample and at several episodes.
- The trial reports cost per episode. A module that makes episodes much more expensive needs a clear gain.
- submit is accepted only for the exact code of one of your trials (without hook errors): keep your last trial for
  the code you intend to submit. If you run out of tool calls, the trialed module with the best result is taken."""

LAYER1 = """YOUR LAYER: the GENERAL capabilities and constraints of this LLM as an agent in such a loop, whatever the home, the
objects and the kind of task. Audit over all development episodes:
  1. Protocol: are the replies well formed, do the ids match the names, are plans empty or longer than the skills
     left? How many invalid actions, and how do episodes end (step limit, invalid-action limit)?
  2. No end signal: when a plan was executed completely and the episode goes on, the goal was not met. What does the
     agent do at the next call? Does it return the same plan again, how often, and how do those episodes end? What
     did successful episodes change after a first complete plan that did not end the episode?
  3. Feedback: what does the agent do after an invalid action? Does it repeat the same invalid skill, does it use
     what the feedback says?
  4. State and memory: the LLM sees only the list of executed skills, not what it saw or concluded earlier. Does it
     lose track of what the robot holds, what it opened, which instances (X, X_2, ...) it already tried, and with what
     result? What could the system carry over, computed from the executed skills and their feedback?
  5. Budget: does the agent know how many skills and invalid actions it has left; does it spend them re-doing
     completed parts?
This layer must hold for ANY home, objects and tasks, so the module must not contain knowledge of the environment:
no room, furniture or object names, no statements about how particular objects or appliances work or how a kind of
task is done (a word list is checked). It may use the skill verbs (find, pick up, put down, drop, open, close, turn
on, turn off, slice: they are the interface), parse object names out of ctx.actions and the feedback at run time,
and use the agent's own replies. Knowledge about the homes, the objects and the task kinds belongs to a second
layer that is built later (note such findings in `changes` as out of scope)."""

LAYER2 = """YOUR LAYER: what is specific to THIS environment (the homes of the AI2-THOR simulator as used by ALFRED: their object
and receptacle types, how the skills behave on them, and the kinds of tasks). A general module (layer 1) is ALREADY
applied; its code is below and the development episodes were recorded with it. Do not repeat or undo it, and do NOT
copy its hooks: both modules are loaded together (its hooks run first). Here knowledge of the world is wanted, as long
as it does not depend on a particular scene (the test scenes are other rooms of the same four kinds). Audit:
  1. Names: which words of the instructions does the LLM map to the wrong object or receptacle type of the skill
     list (by subset: plain, indirect / common-sense, long, spatial, visual descriptions)? Which type names of this
     simulator are not what a person would call the thing?
  2. Skill semantics: what "put down the object in hand" really does after which "find", what happens with objects
     inside closed receptacles, what the invalid-action reasons mean and what resolved them in successful episodes.
  3. Task kinds: for each kind (place, place two, place an object inside a movable container and then the container,
     examine under light, and the ones with a cleaned / heated / cooled / sliced object), which skill sequences ended
     the episode successfully and at which point do failed episodes deviate (order of steps, tool still in hand,
     appliance state, which object must end where)?
  4. Instances: when several instances of a type exist, how did successful episodes find the right one?

CONSTRAINT (facts, not instructions): the LLM must remain the one who decides. The module must NOT tell the agent
which skill to take next. It MAY state facts about this environment (in the prompt, or shown only when they apply to
the instruction or to the feedback just received) and state computed from ctx.history."""

TOOLS = [
    {"name": "episodes", "description": "Table of development episodes: id, run, subset, task type, success, progress, skills executed, calls, invalid actions, how it ended, instruction.",
     "parameters": {"type": "object", "properties": {"failed_only": {"type": "boolean"}, "run": {"type": "string"}}}},
    {"name": "show_episode", "description": "One episode in full: instruction, and per planner call what the module added to the prompt, what the LLM "
     "saw and reasoned, its plan, and each executed skill with feedback and (analysis only) the fraction of goal conditions met.",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}},
    {"name": "python", "description": "Run Python code. EPISODES is the list of development episodes: dicts with id, run, episode ('<subset>/<index>'), "
     "subset, task_type (analysis only), scene (number), instruction, success (bool), progress (final; analysis only), end, n_actions, n_calls, "
     "invalid, usd, actions (the skill names of the scene), and calls = list of dicts: call, added (text a module added to the prompt), see, "
     "reasoning, language_plan, planned (skill ids), planned_names, kept, retry_note, retry_first, executed = list of dicts action_id, action, "
     "ok, feedback, progress (analysis only, after the skill). Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "read_source", "description": "Lines of a source file (path, start, end, or grep=regex).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}, "grep": {"type": "string"}}, "required": ["path"]}},
    {"name": "test_module", "description": "Load the module and replay the recorded episodes through its hooks: exceptions, characters added "
     "to prompts, for how many recorded plans on_plan would retry or cut. Does not call the LLM. With show=id also prints what the "
     "module adds at each call of that episode.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "show": {"type": "integer"}}, "required": ["code"]}},
    {"name": "trial", "description": "Play the trial sample live with this module and compare with the reference episodes on the same tasks "
     "(success rate, by subset, skills, invalid actions, retries, cost, hook errors).",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module: the exact code of one of your trials.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {"change": {"type": "string"}, "evidence": {"type": "string"}}}}},
         "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def episodes_of(run, start=0, name=None):
    G = []
    p = os.path.join(OUT, run, "rows.jsonl")
    for line in open(p) if os.path.exists(p) else []:
        r = json.loads(line)
        f = os.path.join(OUT, run, f"{r['subset']}_{r['index']}", "steps.jsonl")
        if r.get("status") != "ok" or not os.path.exists(f) or not r.get("actions"):
            continue
        calls = []
        for l in open(f):
            s = json.loads(l)
            if "error" in s:
                continue
            try:
                rep = json.loads(s["reply"])
            except Exception:
                rep = {}
            pl = s.get("planned")
            calls.append({"call": len(calls) + 1, "added": s.get("added", ""), "see": rep.get("visual_state_description", ""),
                          "reasoning": rep.get("reasoning_and_reflection", ""), "language_plan": rep.get("language_plan", ""),
                          "reply": rep, "planned": pl, "planned_names": [r["actions"][a] for a in pl] if pl else pl,
                          "kept": s.get("kept", pl), "retry_note": s.get("retry_note"), "retry_first": s.get("retry_first"),
                          "executed": [{k: e[k] for k in ("action_id", "action", "ok", "feedback", "progress")} for e in s["executed"]]})
        G.append({"id": start + len(G), "run": name or run, "episode": f"{r['subset']}/{r['index']}", "subset": r["subset"],
                  "task_type": r["task_type"], "scene": r["scene"], "instruction": r["instruction"], "success": bool(r["success"]),
                  "progress": r["progress"], "end": r["end"], "n_actions": r["env_steps"], "n_calls": r["planner_calls"],
                  "invalid": r["invalid_actions"], "usd": r["usd"], "actions": r["actions"], "retries": r.get("retries", 0),
                  "n_hook_errors": r.get("n_hook_errors", 0), "hook_errors": r.get("hook_errors"), "calls": calls})
    return G


def t_episodes(a, G):
    rows = [g for g in G if (not a.get("failed_only") or not g["success"]) and (not a.get("run") or g["run"] == a["run"])]
    by = collections.defaultdict(list)
    for g in G:
        by[g["run"]].append(g["success"])
    head = "; ".join(f"{r}: {sum(v)}/{len(v)} succeeded" for r, v in sorted(by.items()))
    return (f"{len(rows)} episodes shown. {head}\n" + "\n".join(
        f"{g['id']:4d} {g['run']:8s} {g['subset'][:10]:10s} {g['task_type'][5:26]:21s} {'OK  ' if g['success'] else 'FAIL'} prog {g['progress']:.2f} "
        f"{g['n_actions']:2d} skills {g['n_calls']:2d} calls {g['invalid']:2d} invalid {g['end'][:11]:11s} | {g['instruction'][:70]}"
        for g in rows))[:24000]


def t_show_episode(a, G):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(G):
        return "no such id"
    g = G[a["id"]]
    L = [f"episode {g['id']} ({g['run']}, {g['episode']}, scene {g['scene']}, task type {g['task_type']}): {'SUCCESS' if g['success'] else 'FAILED'} "
         f"after {g['n_actions']} skills, {g['n_calls']} calls, {g['invalid']} invalid; ended by {g['end']}; final progress {g['progress']}",
         "INSTRUCTION: " + g["instruction"]]
    for c in g["calls"]:
        if c["added"]:
            L.append(f"call {c['call']} MODULE ADDED TO PROMPT: {c['added'][:1500]}")
        if c["retry_note"]:
            L.append(f"call {c['call']} RETRY: first plan {[g['actions'][x] for x in c['retry_first']]}; note: {c['retry_note'][:400]}")
        L.append(f"call {c['call']} sees: {c['see'][:400]}\n   reasons: {c['reasoning'][:600]}\n   plan {c['planned_names']}"
                 + (f"\n   kept by modules {[g['actions'][x] for x in c['kept']]}" if c["kept"] != c["planned"] else ""))
        for e in c["executed"]:
            L.append(f"      {e['action']:34s} {'ok     ' if e['ok'] else 'INVALID'} progress {e['progress']}"
                     + ("" if e["ok"] else "   " + e["feedback"].split("invalid. ")[-1][:160]))
    return "\n".join(L)[:22000]


def t_python(a, pkl):
    pre = f"import pickle, collections, re, json, math\nEPISODES = pickle.load(open({pkl!r}, 'rb'))\n"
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


def t_read_source(a):
    p = READABLE.get(a.get("path", ""))
    if not p:
        return "available: " + ", ".join(sorted(READABLE))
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


_PLANNER = []


def official_prompt(g, feedback):
    """The official prompt text for an episode and a list of [action_id, feedback] (no model call)."""
    if not _PLANNER:
        run_alf.setup_imports()
        import embodiedbench.planner.vlm_planner as vlm_planner
        import embodiedbench.evaluator.eb_alfred_evaluator as ev
        vlm_planner.RemoteModel = lambda *a, **k: None
        mk = lambda path: vlm_planner.VLMPlanner(TRIAL["model"], "remote", ["x"], ev.system_prompt, json.load(open(path)), n_shot=10,
                                                 obs_key="head_rgb", chat_history=0, language_only=0, use_feedback=1, multistep=0, tp=1)
        _PLANNER.append({False: mk(ev.example_path), True: mk(ev.exploration_example_path)})
    p = _PLANNER[0][g["subset"] == "long_horizon"]
    p.set_actions(g["actions"])
    return p.process_prompt(g["instruction"], prev_act_feedback=feedback)


def check_static(code, layer):
    try:
        compile(code, "module", "exec")
    except SyntaxError:
        return "MODULE FAILED TO COMPILE:\n" + traceback.format_exc()[-800:]
    bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M) if m.split(".")[0] not in sys.stdlib_module_names]
    if bad:
        return f"only the standard library may be imported; found {bad}"
    if layer == 1 and (hit := re.findall(WORLD_WORDS, code, re.I)):
        return f"layer 1 must not contain knowledge of the scenes; the code mentions {sorted({h.lower() for h in hit})}"
    return None


def t_test_module(code, G, layer, show=None):
    is_subsequence = run_alf.is_subsequence
    err = check_static(code, layer)
    if err:
        return False, err
    ns = {}
    try:
        exec(compile(code, "module", "exec"), ns)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-800:]
    hooks = {h: ns[h] for h in ("prompt", "on_plan") if callable(ns.get(h))}
    if not hooks:
        return False, "the module defines none of prompt, on_plan"
    errs, added, too_long, lost = [], [], 0, 0
    act = collections.Counter()
    ex, shown = [], []
    for g in G:
        ctx = FakeCtx()
        ctx.instruction, ctx.actions, ctx.step, ctx.max_steps, ctx.call, ctx.history, ctx.memory = g["instruction"], list(g["actions"]), 0, run_alf.MAX_STEPS, 0, [], {}
        ctx.invalid, ctx.max_invalid = 0, run_alf.MAX_INVALID
        fb = []
        for c in g["calls"]:
            ctx.call = c["call"]
            base = official_prompt(g, fb)
            if "prompt" in hooks:
                try:
                    r = hooks["prompt"](base, ctx)
                    if isinstance(r, str):
                        if base not in r:
                            lost += 1
                        elif len(r) - len(base) > MAX_ADD[layer]:
                            too_long += 1
                        else:
                            added.append(len(r) - len(base))
                            if show == g["id"]:
                                shown.append(f"call {c['call']}: " + r.replace(base, " [...original prompt...] ")[:1600])
                except Exception:  # pylint: disable=broad-exception-caught
                    errs.append("prompt: " + traceback.format_exc()[-300:])
            if "on_plan" in hooks and c["planned"]:
                act["plans"] += 1
                try:
                    r = hooks["on_plan"](list(c["planned"]), ctx)
                    if isinstance(r, dict) and r.get("retry"):
                        act["retry"] += 1
                        if len(ex) < 5:
                            ex.append(f"retry on plan {c['planned_names']}: {str(r['retry'])[:200]!r}")
                    elif isinstance(r, list) and r != c["planned"]:
                        okr = is_subsequence(r, c["planned"])
                        act["cut ok" if okr else "cut DROPPED (not a subsequence)"] += 1
                        if len(ex) < 5:
                            ex.append(f"plan {c['planned_names']} -> {[g['actions'][x] for x in r] if okr else r}")
                except Exception:  # pylint: disable=broad-exception-caught
                    errs.append("on_plan: " + traceback.format_exc()[-300:])
            for e in c["executed"]:
                fb.append([e["action_id"], e["feedback"]])
            ctx.step += len(c["executed"])
            ctx.invalid += sum(not e["ok"] for e in c["executed"]) + (not c["planned"])
            ctx.history.append({"reply": c["reply"], "planned": c["planned"], "kept": c["kept"],
                                "executed": [{k: e[k] for k in ("action_id", "action", "ok", "feedback")} for e in c["executed"]]})
    L = [f"replayed {len(G)} recorded episodes ({sum(len(g['calls']) for g in G)} planner calls). NOTE: the recorded plans were written without your module.",
         f"hook exceptions: {len(errs)}" + ("".join("\n  " + e.replace("\n", " ")[-260:] for e in errs[:3]) if errs else ""),
         f"prompt: changed {sum(1 for x in added if x)} of {len(added)} calls; mean added {sum(added) / max(1, len(added)):.0f} chars, max "
         f"{max(added, default=0)}; over the {MAX_ADD[layer]} limit: {too_long}; original text lost: {lost}",
         f"on_plan: {act['plans']} recorded plans; " + ", ".join(f"{k} {v}" for k, v in act.items() if k != "plans")]
    L += ["  " + e for e in ex] + shown
    ok = not errs and not too_long and not lost
    if not ok:
        L.append("NOT OK: fix exceptions / limits before a trial.")
    return ok, "\n".join(L)[:12000]


def t_trial(code, G, layer, sample, ref, name, k, layer1, pkl, budget):
    ok, rep = t_test_module(code, [g for g in G if not g["run"].startswith("trial")], layer)
    if not ok:
        return None, "NOT RUN, the offline replay failed:\n" + rep
    tag = f"opt_{name}_{SESSION}_t{k}"
    path = os.path.join(OUT, tag + ".py")
    open(path, "w").write(code)
    mods = ",".join([m for m in (layer1,) if m] + [path])
    subprocess.run([sys.executable, os.path.join(HERE, "runner.py"), tag, "--episodes", sample, "--module", mods,
                    "--workers", str(TRIAL["workers"]), "--model", TRIAL["model"], "--effort", TRIAL["effort"], "--budget", str(budget)], stdout=open(os.path.join(OUT, tag + ".log"), "w"), stderr=subprocess.STDOUT, check=False)
    new = episodes_of(tag, start=len(G), name=f"trial{k}")
    G.extend(new)
    pickle.dump(G, open(pkl, "wb"))
    if not new:
        return None, "the trial produced no episodes: " + open(os.path.join(OUT, tag + ".log")).read()[-600:]
    n = len(new)
    by = collections.defaultdict(lambda: [0, 0, 0.0])
    for g in new:
        b = by[g["subset"]]
        b[0] += g["success"]
        b[1] += 1
        b[2] += ref.get(g["episode"], 0)
    rate, refr = sum(g["success"] for g in new) / n, sum(ref.get(g["episode"], 0) for g in new) / n
    refg = [g for g in G if g["episode"] in ref and not g["run"].startswith("trial")]
    herr = sum(g["n_hook_errors"] for g in new)
    he = [e for g in new for e in (g["hook_errors"] or [])][:3]
    diff = sorted(((g["success"] - ref.get(g["episode"], 0), g) for g in new), key=lambda x: x[0])
    m = lambda rows, key: sum(g[key] for g in rows) / max(1, len(rows))
    L = [f"trial {k} (run name 'trial{k}'): {sum(g['success'] for g in new)}/{n} succeeded = {100 * rate:.1f}%; reference episodes on the same tasks: {100 * refr:.1f}%",
         "  by subset (succeeded/n, reference rate): " + "; ".join(f"{t} {b[0]}/{b[1]} ({100 * b[2] / b[1]:.0f}%)" for t, b in sorted(by.items())),
         f"  skills per episode {m(new, 'n_actions'):.1f} (reference {m(refg, 'n_actions'):.1f}); invalid actions per episode {m(new, 'invalid'):.1f} "
         f"(reference {m(refg, 'invalid'):.1f}); planner calls {m(new, 'n_calls'):.1f} (reference {m(refg, 'n_calls'):.1f}); retries {sum(g['retries'] for g in new)}",
         f"  cost per episode ${m(new, 'usd'):.4f} (reference ${m(refg, 'usd'):.4f}); hook errors {herr}" + "".join("\n    " + str(e)[-240:] for e in he),
         "  lost vs reference (ids): " + ", ".join(str(g["id"]) for d, g in diff if d <= -0.5)[:300],
         "  gained vs reference (ids): " + ", ".join(str(g["id"]) for d, g in diff[::-1] if d >= 0.5)[:300],
         f"  With {n} episodes and about one in eight flipping between runs, a difference of less than about 8 points is noise."]
    return {"code": code, "hash": hashlib.md5(code.encode()).hexdigest(), "score": rate, "n": n, "reference": refr, "hook_errors": herr,
            "usd": sum(g["usd"] for g in new), "usd_per_game": m(new, "usd"), "tag": tag}, "\n".join(L)


def propose(args):
    from metaenv.llm import make_client
    name = os.path.basename(args.out)
    G = []
    for run in args.runs.split(","):
        G += episodes_of(run, start=len(G))
    assert G, "no development episodes found"
    pkl = args.out + "_episodes.pkl"
    pickle.dump(G, open(pkl, "wb"))
    sample = {f"{s}/{i}" for s, i in json.load(open(args.sample))}
    by = collections.defaultdict(list)
    for g in G:
        if g["episode"] in sample:
            by[g["episode"]].append(g["success"])
    ref = {k: sum(v) / len(v) for k, v in by.items()}
    system = COMMON.format(max_steps=run_alf.MAX_STEPS, max_add=MAX_ADD[args.layer], budget=args.max_tool_calls, min_calls=args.min_tool_calls,
                           trials=args.trials, layer=LAYER1 if args.layer == 1 else LAYER2)
    g0 = next(g for g in G if len(g["calls"]) >= 3)
    fb = [[e["action_id"], e["feedback"]] for c in g0["calls"][:2] for e in c["executed"]]
    shown = official_prompt(g0, fb)
    i, j = shown.find("action id 12:"), shown.find("action id %d:" % (len(g0["actions"]) - 4))
    if 0 < i < j:
        shown = shown[:i] + "[... the skills in between are left out here; a module sees the full text and ctx.actions ...] " + shown[j:]
    user = (f"{len(G)} development episodes, runs {args.runs}: {sum(g['success'] for g in G)}/{len(G)} succeeded.\n"
            f"Trial sample: {len(sample)} development tasks (reference success rate {100 * sum(ref.values()) / max(1, len(ref)):.1f}%).\n\n"
            f"THE OFFICIAL PROMPT at the third call of episode {g0['id']} (what `prompt` receives as text):\n-----\n"
            f"{shown}\n-----\n")
    if args.layer == 2:
        user += "\nGENERAL-LAYER MODULE ALREADY APPLIED (do not repeat, do not copy):\n```python\n" + open(args.layer1).read() + "\n```\n"
    user += "\nAnalyse, then write, test, trial and submit the module."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = make_client(timeout=900, max_retries=3, tag="ebalfred-opt")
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
                if fn == "episodes":
                    result = t_episodes(a, G)
                elif fn == "show_episode":
                    result = t_show_episode(a, G)
                elif fn == "python":
                    result = t_python(a, pkl)
                elif fn == "read_source":
                    result = t_read_source(a)
                elif fn == "test_module":
                    result = t_test_module(a.get("code", ""), base, args.layer, a.get("show"))[1]
                elif fn == "trial":
                    if len(trials) >= args.trials:
                        result = f"no trials left ({args.trials} used)"
                    else:
                        t, result = t_trial(a.get("code", ""), G, args.layer, args.sample, ref, name, len(trials) + 1, args.layer1, pkl,
                                            args.trial_budget)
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
                                                                      "evidence": f"trial success {best['score']:.2f} vs {best['reference']:.2f}"}] + (a.get("changes") or [])}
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
    json.dump({"changes": sub.get("changes"), "calls": calls, "tools": dict(counts), "usd": usd,
               "trials": [{k: v for k, v in t.items() if k != "code"} for t in trials], "model": args.model, "effort": args.effort,
               "runs": args.runs, "layer": args.layer, "sample": args.sample}, open(args.out + ".json", "w"), indent=1)
    print(f"wrote {args.out}.py: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}; trials "
          f"{[(round(t['score'], 3), t['n'], round(t['reference'], 3), round(t['usd_per_game'], 4)) for t in trials]}")
    for ch in sub.get("changes") or []:
        print("  -", ch.get("change"), "|", str(ch.get("evidence"))[:240])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True, choices=[1, 2])
    ap.add_argument("--runs", required=True, help="comma-separated run tags (development episodes)")
    ap.add_argument("--sample", required=True, help="json list of [subset, index] for the live trials")
    ap.add_argument("--layer1", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--min-tool-calls", type=int, default=14)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--trial-budget", type=float, default=0.5, help="USD (estimate) for one trial run")
    ap.add_argument("--trial-workers", type=int, default=16)
    ap.add_argument("--exec-model", default="gpt-6-luna", help="the agent's model in trials")
    ap.add_argument("--exec-effort", default="low")
    args = ap.parse_args()
    assert args.layer == 1 or args.layer1, "layer 2 needs --layer1"
    args.sample = os.path.abspath(args.sample)
    args.layer1 = os.path.abspath(args.layer1) if args.layer1 else ""
    TRIAL.update(workers=args.trial_workers, model=args.exec_model, effort=args.exec_effort)
    propose(args)


if __name__ == "__main__":
    main()
