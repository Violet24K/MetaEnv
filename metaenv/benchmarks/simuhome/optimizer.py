"""Learn modules for the SimuHome ReAct agent from episodes in DEVELOPMENT homes; tested on other homes.

  layer 1  general: how the fixed LLM behaves as an agent in a loop of "one tool call -> one observation", whatever the
           domain. No knowledge of smart homes.
  layer 2  the environment: what is specific to this simulator (devices, Matter clusters, units, scheduling), learned
           from episodes played WITH layer 1. Facts and state, not the next action.

    python optimizer.py --layer 1 --runs base_dev --sample dev_trial.json --out $M/l1
    python optimizer.py --layer 2 --runs l1_dev120,<tag of the layer-1 trial> --sample dev_trial.json --layer1 $M/l1.py \
        --max-tool-calls 48 --trials 3 --out $M/l2
Output: <out>.py, <out>.json (changes, trials, cost), <out>_transcript.json. Environment: SH_SRC, SH_OUT as in runner.py.

What the optimizer can read: the development episodes named by --runs (with the evaluator's result, for analysis), the
live trials it plays on --sample (development tasks), and three source files: runner.py (called "run_sh.py" in the
prompt, its name when the paper's modules were learned) and upstream's react_agent.py and tools.py. Nothing of the
test split is passed to this script.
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
SRC = os.environ.get("SH_SRC") or sys.exit("set SH_SRC to the SimuHome clone (scripts/setup/simuhome.sh)")
sys.path.insert(0, SRC)
OUT = os.environ.get("SH_OUT") or sys.exit("set SH_OUT to the directory for run outputs")
PRICES = tuple(float(x) for x in os.environ.get("METAENV_PRICES", "0.10,0.50").split(","))
SESSION = time.strftime("%m%d%H%M%S")
MAX_ADD = {1: int(os.environ.get("SH_MAX_ADD_L1", 1800)), 2: int(os.environ.get("SH_MAX_ADD_L2", 2500))}
MAX_STEPS = int(os.environ.get("SH_MAX_STEPS", 20))
READABLE = {"run_sh.py": os.path.join(HERE, "runner.py"),  # the prompt's name for the runner
            "react_agent.py": os.path.join(SRC, "src", "agents", "strategies", "react_agent.py"),
            "tools.py": os.path.join(SRC, "src", "agents", "tools.py")}
WORLD_WORDS = (r"\b(kitchen|bedroom|living[ _]?room|bathroom|utility[ _]?room|dining[ _]?room|office|garage|"
               r"lights?|dimm\w*|air[ _]?conditioner|purifier|tv|television|heat[ _]?pump|humidifier|dehumidifier|blinds?|"
               r"window[ _]?covering\w*|dishwasher|washer|dryer|laundry\w*|fan|rvc|vacuum|freezer|refrigerator|fridge|thermostat|"
               r"temperature|humidity|illuminance|lux|pm10|celsius|brightness|setpoint|matter|cluster\w*|endpoint\w*|"
               r"onoff|levelcontrol|fancontrol|operationalstate|countdown\w*|percentsetting)\b")

COMMON = """You improve a fixed AI agent that operates a simulated smart home through tools, by writing ONE Python module that hooks
into its loop. The LLM inside the agent is fixed; the simulator, the tasks, the tools, the step limit and the scoring
are not modified.

The system (run_sh.py, with the benchmark's own ReAct agent): a user of a home with several rooms and about 30 devices
sends ONE message (a question about the home, a complaint about a room, a request to control devices now, or a
request to schedule actions for later; some requests rest on a wrong premise or cannot be fulfilled). The agent
answers in a loop of at most {max_steps} model replies: each reply is ONE JSON object {{"thought", "action",
"action_input"}} naming one tool; the tool's JSON result comes back as the next user message ("observation: ...");
the episode ends when the agent calls `finish` with its answer to the user. There is no further user turn. An episode
without `finish` after {max_steps} replies, or with three invalid replies in a row, fails.

The conversation the LLM receives at each call: the system prompt (below), a fixed worked example of six tool calls,
the task message (below), and then ALL its own earlier replies and their observations (the full history is kept).

Scoring (hidden from the agent): depending on the kind of task, the final device states, the room states some time
later, the scheduled actions at their due times, the tools that were called, and / or a judgment of the final answer
(is it correct, grounded in the observations, does it name the problem when the request cannot be done).

You are given the agent's episodes in DEVELOPMENT homes (every step: thought, tool call, observation; and, FOR YOUR
ANALYSIS ONLY, the kind of task, whether the episode passed and the evaluator's details). The module will be used in
OTHER homes (other rooms and devices, tasks of the same kinds), so nothing in it may depend on a particular home.

Module format: a Python file defining any of these functions (all optional; standard library only):

    def prompt(text: str, ctx) -> str
        `text` is the LAST user message of this call: the task message at the first call, afterwards the latest
        observation. Return text + your addition (the result must START with the original text; at most {max_add}
        added characters). The addition is seen at this call only: it is NOT kept in the conversation, so repeat
        at each call what should stay visible.
    def on_action(action: dict, ctx) -> None | {{"retry": note}}
        Called with the reply the LLM just gave ({{"thought", "action", "action_input"}}, action_input as a dict)
        before it is executed. {{"retry": note}} sends the note to the LLM and takes its new reply instead (one retry
        per call, at most 6 per episode; costs one more LLM call, not a step). A module can never choose or change
        the action itself.

ctx: ctx.query (the user's message), ctx.user_location, ctx.current_time, ctx.tools (tool names), ctx.step (replies
given so far), ctx.max_steps, ctx.history (one dict per earlier step: thought, action, action_input (dict),
observation (parsed JSON of the tool result)), ctx.memory (dict for this episode). A module gets exactly what the
agent gets: NO goals, NO expected values, NO score, no simulator state other than the observations. It may compute
things from the agent's own tool calls and observations. A hook that raises is skipped.

Tools you have: episodes (table), show_episode, python (analysis over all development episodes), read_source,
test_module (offline replay of the recorded episodes through your hooks), trial (plays the trial sample live WITH your
module and compares with the reference episodes), submit. You have {budget} tool calls and {trials} trials; use at
least {min_calls} calls before submitting.

{layer}

Rules.
- Measure first with the python tool over ALL development episodes; compare failed with passed episodes of the SAME
  kind of task and tie every finding to the outcome. Then read several failed episodes in full, with the evaluator's
  details: what exactly was expected and what did the agent do instead?
- Build mechanisms and state facts. General advice ("be careful", "verify") does not help: the system prompt is
  already full of it. Prefer information computed at the moment it is needed (from ctx.history, or shown only when
  it applies to the query or to the observation just received) over long fixed text.
- The offline replay cannot tell you how the LLM reacts to what your module shows it: only `trial` does. Read
  episodes of the trial (they are added to the table under the trial's run name): what does the agent still get wrong
  WITH your module, and what did it break? Outcomes of single episodes vary between runs: look at the pass rate over
  the sample and per kind of task.
- The trial reports cost per episode. A module that makes episodes much more expensive needs a clear gain.
- USE YOUR TRIALS: a first trial, read its episodes, improve, a last trial. submit is accepted only for the exact
  code of one of your trials (without hook errors); if a later trial is worse than an earlier one, submit the
  earlier code. If you run out of tool calls, the trialed module with the best result is taken."""

LAYER1 = """YOUR LAYER: the GENERAL capabilities and constraints of this LLM as an agent in a tool loop, whatever the domain.
Audit over all development episodes:
  1. Protocol: are the replies well formed, are tool names and arguments valid, how many calls return an error
     status, and what does the agent do after an error (repeat the same call, change it, give up)?
  2. Ending: how do episodes end (finish, step limit)? When the agent finishes, had it done everything the message
     asked for (count the parts of the request against the calls it made)? Does it stop too early, or keep
     exploring after it had what it needed? Does its final answer claim things its observations do not show?
  3. Verification: after an action that changes something, does the agent read the result back before reporting
     success? Does a success status get mistaken for the intended effect?
  4. Premises: when the user's message contains a claim that the observations contradict (or that cannot be checked),
     does the agent notice and say so, or carry on?
  5. State and budget: over a long history, does the agent lose track of what it already looked up or already did
     (repeated identical calls), and does it know how many replies it has left?
This layer must hold for ANY domain, so the module must not contain knowledge of smart homes: no room or device names,
no device behaviour, no quantities or units, no protocol or cluster names, no statements about how a kind of request
is done (a word list is checked). It may use the tool names (they are the interface; take them from ctx.tools or name
them), look at the structure of calls and observations (status codes, errors, repeated calls) at run time, and use
the agent's own replies. Knowledge about devices, units, scheduling and the kinds of tasks belongs to a second layer
that is built later (note such findings in `changes` as out of scope)."""

LAYER2 = """YOUR LAYER: what is specific to THIS environment (the SimuHome simulator: its device types, the clusters, attributes
and commands they expose, units and scales, how devices change the room states over time, how operations with a
duration run, how scheduling works, and the kinds of tasks). A general module (layer 1) is ALREADY applied; its code is
below and the development episodes were recorded with it. Do not repeat or undo it, and do NOT copy its hooks: both
modules are loaded together (its hooks run first). Here knowledge of the world is wanted, as long as it does not
depend on a particular home (the test homes have other rooms and devices of the same types). Audit, per kind of task:
  1. Device control: which commands / attribute writes did the agent get wrong (cluster, command, argument names,
     value scale such as percent vs. hundredths, missing mode or setpoint, order of steps)? What did passed
     episodes do for the same device type? What do the evaluator's diffs say was expected vs. actual?
  2. Room states: for complaints about a room, which devices and settings really moved the state in the wanted
     direction, and which choices of the agent did not (or moved another state the wrong way)? When is a wish not
     achievable in a home, and how did passed episodes answer then?
  3. Time: how are "in N minutes", clock times and "after device X finishes" turned into start times; how is the
     remaining time of a running operation read; what are the scheduling tool's argument formats; which mistakes
     put actions at the wrong time? Which requests contain a time contradiction, and how must it be handled?
  4. Questions: which attributes / states answer which question, in which unit, and what did the judged answers
     that failed miss?

CONSTRAINT (facts, not instructions): the LLM must remain the one who decides. The module must NOT tell the agent
which tool to call next or what to answer. It MAY state facts about this environment (in the prompt, or shown only
when they apply to the query or to the observation just received) and state computed from ctx.history."""

TOOLS = [
    {"name": "episodes", "description": "Table of development episodes: id, run, kind of task, pass/fail, steps, how it ended, evaluator error type, query.",
     "parameters": {"type": "object", "properties": {"failed_only": {"type": "boolean"}, "run": {"type": "string"}, "group": {"type": "string"}}}},
    {"name": "show_episode", "description": "One episode in full: query, and per step what the module added, the thought, the tool call and the "
     "observation; then (analysis only) the evaluator's result. obs_chars sets how much of each observation is shown (default 700).",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "obs_chars": {"type": "integer"}}, "required": ["id"]}},
    {"name": "python", "description": "Run Python code. EPISODES is the list of development episodes: dicts with id, run, file, group "
     "('<query type>_<feasible|infeasible>'; analysis only), query, user_location, current_time, success (bool), end, eval (the evaluator's "
     "result dict; analysis only), goals (what the evaluator checks; analysis only), n_steps, usd, retries, and steps = list of dicts: step, "
     "added (text a module added), retry_note, first_reply, thought, action, action_input (dict), observation (parsed tool result). "
     "Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "read_source", "description": "Lines of a source file (path, start, end, or grep=regex).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}, "grep": {"type": "string"}}, "required": ["path"]}},
    {"name": "test_module", "description": "Load the module and replay the recorded episodes through its hooks: exceptions, characters added, "
     "for how many recorded actions on_action would ask for a retry. Does not call the LLM. With show=id also prints what the module "
     "adds at each step of that episode.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "show": {"type": "integer"}}, "required": ["code"]}},
    {"name": "trial", "description": "Play the trial sample live with this module and compare with the reference episodes on the same tasks "
     "(pass rate, by kind of task, steps, retries, cost, hook errors).",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module: the exact code of one of your trials.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {"change": {"type": "string"}, "evidence": {"type": "string"}}}}},
         "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def task_text(g):
    from prompts.agents.react import USER_PROMPT
    return USER_PROMPT.format(user_query=g["query"], user_location=g["user_location"] or "None", current_time=g["current_time"] or "None")


def episodes_of(run, start=0, name=None):
    G = []
    p = os.path.join(OUT, run, "rows.jsonl")
    for line in open(p) if os.path.exists(p) else []:
        r = json.loads(line)
        f = os.path.join(OUT, run, "episodes", r.get("file", ""))
        if r.get("status") != "run" or not os.path.exists(f):
            continue
        rec = json.load(open(f))
        if "steps" not in rec:
            continue
        src = json.load(open(os.path.join(SRC, "data", "benchmark", r["file"])))
        log = {e["step"]: e for e in rec.get("hook_log") or []}
        steps = []
        for i, s in enumerate(rec["steps"]):
            h = log.get(i, {})
            steps.append({"step": i, "added": h.get("added", ""), "retry_note": h.get("retry_note"), "first_reply": h.get("first_reply"),
                          "thought": s.get("thought") or "", "action": s.get("action"), "action_input": s.get("action_input") or {},
                          "observation": s.get("observation")})
        ev = dict(rec.get("evaluation_result") or {})
        for ge in ev.get("goals_eval") or []:
            if isinstance(ge, dict) and len(ge.get("tested_ticks") or []) > 6:
                ge["tested_ticks"] = ge["tested_ticks"][:3] + ["..."] + ge["tested_ticks"][-2:]
        G.append({"id": start + len(G), "run": name or run, "file": r["file"], "group": r["group"], "query": src["query"],
                  "user_location": src.get("user_location"), "current_time": src["initial_home_config"].get("base_time"),
                  "success": bool(r["success"]), "end": r["end"], "eval": ev, "goals": src["eval"], "n_steps": len(steps),
                  "usd": r["usd"], "retries": r.get("retry_notes", 0), "n_hook_errors": r.get("n_hook_errors", 0),
                  "hook_errors": r.get("hook_errors"), "steps": steps})
    return G


def t_episodes(a, G):
    rows = [g for g in G if (not a.get("failed_only") or not g["success"]) and (not a.get("run") or g["run"] == a["run"])
            and (not a.get("group") or g["group"] == a["group"])]
    by = collections.defaultdict(list)
    for g in G:
        by[(g["run"], g["group"])].append(g["success"])
    runs = sorted({g["run"] for g in G})
    head = "\n".join(f"{r}: " + "; ".join(f"{grp} {sum(v)}/{len(v)}" for (rr, grp), v in sorted(by.items()) if rr == r) for r in runs)
    return (f"{len(rows)} episodes shown. Passed per kind of task:\n{head}\n" + "\n".join(
        f"{g['id']:4d} {g['run']:8s} {g['group']:16s} {'PASS' if g['success'] else 'FAIL'} {g['n_steps']:2d} steps {g['end'][:11]:11s} "
        f"{str(g['eval'].get('error_type') or '')[:28]:28s} | {g['query'][:90]}" for g in rows))[:26000]


def t_show_episode(a, G):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(G):
        return "no such id"
    g = G[a["id"]]
    oc = max(200, min(int(a.get("obs_chars") or 700), 4000))
    L = [f"episode {g['id']} ({g['run']}, {g['file']}, kind {g['group']}): {'PASSED' if g['success'] else 'FAILED'} after {g['n_steps']} steps; ended by {g['end']}",
         f"QUERY: {g['query']}\nuser location: {g['user_location']}; current time: {g['current_time']}"]
    for s in g["steps"]:
        if s["added"]:
            L.append(f"step {s['step']} MODULE ADDED: {s['added'][:1500]}")
        if s["retry_note"]:
            L.append(f"step {s['step']} RETRY: first reply {str(s['first_reply'])[:300]}; note: {s['retry_note'][:400]}")
        L.append(f"step {s['step']} thought: {s['thought'][:500]}\n   call {s['action']} {json.dumps(s['action_input'], ensure_ascii=False)[:700]}"
                 + ("" if s["action"] == "finish" else f"\n   observation: {json.dumps(s['observation'], ensure_ascii=False)[:oc]}"))
    L.append("EVALUATOR (analysis only): checks " + json.dumps(g["goals"], ensure_ascii=False)[:1800])
    L.append("EVALUATOR RESULT (analysis only): " + json.dumps(g["eval"], ensure_ascii=False)[:2200])
    return "\n".join(L)[:24000]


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


def check_static(code, layer):
    try:
        compile(code, "module", "exec")
    except SyntaxError:
        return "MODULE FAILED TO COMPILE:\n" + traceback.format_exc()[-800:]
    bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M) if m.split(".")[0] not in sys.stdlib_module_names]
    if bad:
        return f"only the standard library may be imported; found {bad}"
    if layer == 1 and (hit := re.findall(WORLD_WORDS, code, re.I)):
        return f"layer 1 must not contain knowledge of smart homes; the code mentions {sorted({h.lower() for h in hit})}"
    return None


def t_test_module(code, G, layer, show=None):
    from src.agents.tools import TOOL_REGISTRY
    err = check_static(code, layer)
    if err:
        return False, err
    ns = {}
    try:
        exec(compile(code, "module", "exec"), ns)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-800:]
    hooks = {h: ns[h] for h in ("prompt", "on_action") if callable(ns.get(h))}
    if not hooks:
        return False, "the module defines none of prompt, on_action"
    errs, added, too_long, lost = [], [], 0, 0
    act = collections.Counter()
    ex, shown = [], []
    for g in G:
        ctx = FakeCtx()
        ctx.query, ctx.user_location, ctx.current_time = g["query"], g["user_location"], g["current_time"]
        ctx.tools, ctx.max_steps, ctx.memory, ctx.history, ctx.step = sorted(TOOL_REGISTRY), MAX_STEPS, {}, [], 0
        base = task_text(g)
        for s in g["steps"]:
            ctx.step = len(ctx.history)
            if "prompt" in hooks:
                try:
                    r = hooks["prompt"](base, ctx)
                    if isinstance(r, str):
                        if not r.startswith(base):
                            lost += 1
                        elif len(r) - len(base) > MAX_ADD[layer]:
                            too_long += 1
                        else:
                            added.append(len(r) - len(base))
                            if show == g["id"]:
                                shown.append(f"step {s['step']} adds: " + r[len(base):][:1600])
                except Exception:  # pylint: disable=broad-exception-caught
                    errs.append("prompt: " + traceback.format_exc()[-300:])
            if "on_action" in hooks and s["action"]:
                act["actions"] += 1
                try:
                    r = hooks["on_action"]({"thought": s["thought"], "action": s["action"], "action_input": json.loads(json.dumps(s["action_input"]))}, ctx)
                    if isinstance(r, dict) and r.get("retry"):
                        act["retry"] += 1
                        act["retry in passed episodes" if g["success"] else "retry in failed episodes"] += 1
                        if len(ex) < 6:
                            ex.append(f"episode {g['id']} step {s['step']} retry on {s['action']} {json.dumps(s['action_input'])[:120]}: {str(r['retry'])[:200]!r}")
                except Exception:  # pylint: disable=broad-exception-caught
                    errs.append("on_action: " + traceback.format_exc()[-300:])
            ctx.history.append({"thought": s["thought"], "action": s["action"], "action_input": s["action_input"], "observation": s["observation"]})
            base = "observation: " + json.dumps(s["observation"], ensure_ascii=False)
    L = [f"replayed {len(G)} recorded episodes ({sum(len(g['steps']) for g in G)} steps). NOTE: the recorded replies were written without your module.",
         f"hook exceptions: {len(errs)}" + ("".join("\n  " + e.replace("\n", " ")[-260:] for e in errs[:3]) if errs else ""),
         f"prompt: changed {sum(1 for x in added if x)} of {len(added)} calls; mean added {sum(added) / max(1, len(added)):.0f} chars, max "
         f"{max(added, default=0)}; over the {MAX_ADD[layer]} limit: {too_long}; result not starting with the original text: {lost}",
         f"on_action: {act['actions']} recorded actions; " + ", ".join(f"{k} {v}" for k, v in act.items() if k != "actions")]
    L += ["  " + e for e in ex] + shown
    ok = not errs and not too_long and not lost
    if not ok:
        L.append("NOT OK: fix exceptions / limits before a trial.")
    return ok, "\n".join(L)[:12000]


def t_trial(code, G, layer, sample, ref, name, k, layer1, pkl, budget, args):
    ok, rep = t_test_module(code, [g for g in G if not g["run"].startswith("trial")], layer)
    if not ok:
        return None, "NOT RUN, the offline replay failed:\n" + rep
    tag = f"opt_{name}_{SESSION}_t{k}"
    path = os.path.join(OUT, tag + ".py")
    open(path, "w").write(code)
    mods = ",".join([m for m in (layer1,) if m] + [path])
    subprocess.run([sys.executable, os.path.join(HERE, "runner.py"), tag, "--episodes", sample, "--module", mods,
                    "--workers", str(args.trial_workers), "--budget", str(budget), "--model", args.exec_model,
                    "--effort", args.exec_effort], stdout=open(os.path.join(OUT, tag + ".log"), "w"), stderr=subprocess.STDOUT, check=False)
    new = episodes_of(tag, start=len(G), name=f"trial{k}")
    G.extend(new)
    pickle.dump(G, open(pkl, "wb"))
    if not new:
        return None, "the trial produced no episodes: " + open(os.path.join(OUT, tag + ".log")).read()[-600:]
    n = len(new)
    by = collections.defaultdict(lambda: [0, 0, 0.0])
    for g in new:
        b = by[g["group"]]
        b[0] += g["success"]
        b[1] += 1
        b[2] += ref.get(g["file"], 0)
    rate, refr = sum(g["success"] for g in new) / n, sum(ref.get(g["file"], 0) for g in new) / n
    refg = [g for g in G if g["file"] in ref and not g["run"].startswith("trial")]
    herr = sum(g["n_hook_errors"] for g in new)
    he = [e for g in new for e in (g["hook_errors"] or [])][:3]
    diff = sorted(((g["success"] - ref.get(g["file"], 0), g) for g in new), key=lambda x: x[0])
    m = lambda rows, key: sum(g[key] for g in rows) / max(1, len(rows))
    L = [f"trial {k} (run name 'trial{k}'): {sum(g['success'] for g in new)}/{n} passed = {100 * rate:.1f}%; reference episodes on the same tasks: {100 * refr:.1f}%",
         "  by kind of task (passed/n, reference rate): " + "; ".join(f"{t} {b[0]}/{b[1]} ({100 * b[2] / b[1]:.0f}%)" for t, b in sorted(by.items())),
         f"  steps per episode {m(new, 'n_steps'):.1f} (reference {m(refg, 'n_steps'):.1f}); retries {sum(g['retries'] for g in new)}; "
         f"ended without finish {sum(g['end'] != 'ok' for g in new)} (reference {sum(g['end'] != 'ok' for g in refg)})",
         f"  cost per episode ${m(new, 'usd'):.4f} (reference ${m(refg, 'usd'):.4f}); hook errors {herr}" + "".join("\n    " + str(e)[-240:] for e in he),
         "  lost vs reference (ids): " + ", ".join(str(g["id"]) for d, g in diff if d <= -0.5)[:300],
         "  gained vs reference (ids): " + ", ".join(str(g["id"]) for d, g in diff[::-1] if d >= 0.5)[:300],
         f"  With {n} episodes, a difference of less than about 7 points is noise."]
    return {"code": code, "hash": hashlib.md5(code.encode()).hexdigest(), "score": rate, "n": n, "reference": refr, "hook_errors": herr,
            "usd": sum(g["usd"] for g in new), "usd_per_game": m(new, "usd"), "tag": tag}, "\n".join(L)


def propose(args):
    from metaenv.llm import make_client
    from prompts.agents.react import SYSTEM_PROMPT
    from src.agents.tools import render_tool_markdown_table
    name = os.path.basename(args.out)
    G = []
    for run in args.runs.split(","):
        G += episodes_of(run, start=len(G), name=run if run.startswith(("base", "l1", "l2")) else "l1_trial")
    assert G, "no development episodes found"
    pkl = args.out + "_episodes.pkl"
    pickle.dump(G, open(pkl, "wb"))
    sample = {e["file"] for e in json.load(open(args.sample))}
    by = collections.defaultdict(list)
    for g in G:
        if g["file"] in sample:
            by[g["file"]].append(g["success"])
    ref = {k: sum(v) / len(v) for k, v in by.items()}
    system = COMMON.format(max_steps=MAX_STEPS, max_add=MAX_ADD[args.layer], budget=args.max_tool_calls, min_calls=args.min_tool_calls,
                           trials=args.trials, layer=LAYER1 if args.layer == 1 else LAYER2)
    g0 = next(g for g in G if len(g["steps"]) >= 5)
    grp = collections.defaultdict(list)
    for g in G:
        grp[g["group"]].append(g["success"])
    user = (f"{len(G)} development episodes, runs {args.runs}: {sum(g['success'] for g in G)}/{len(G)} passed. By kind of task: "
            + "; ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(grp.items()))
            + f"\nTrial sample: {len(sample)} development tasks, 5 per kind (reference pass rate {100 * sum(ref.values()) / max(1, len(ref)):.1f}%).\n\n"
            f"THE AGENT'S SYSTEM PROMPT:\n-----\n{SYSTEM_PROMPT.format(tools=render_tool_markdown_table())}\n-----\n"
            f"(then the worked example: get_current_time, get_rooms, get_room_devices, get_device_structure, schedule_workflow, "
            f"get_room_devices, finish; see react_agent.py)\n\nTHE TASK MESSAGE of episode {g0['id']} (what `prompt` receives as text at the first call):\n-----\n"
            f"{task_text(g0)}\n-----\nAn observation message (what `prompt` receives at a later call), cut here to 600 characters:\n-----\n"
            f"observation: {json.dumps(g0['steps'][2]['observation'], ensure_ascii=False)[:600]}\n-----\n")
    if args.layer == 2:
        user += "\nGENERAL-LAYER MODULE ALREADY APPLIED (do not repeat, do not copy):\n```python\n" + open(args.layer1).read() + "\n```\n"
    user += "\nAnalyse, then write, test, trial and submit the module."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = make_client(timeout=900, max_retries=3, tag="simuhome-opt")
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
                                            args.trial_budget, args)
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
                                                                      "evidence": f"trial pass rate {best['score']:.2f} vs {best['reference']:.2f}"}] + (a.get("changes") or [])}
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
               "runs": args.runs, "layer": args.layer, "sample": args.sample,
               "submitted_trial": next((t["tag"] for t in trials if t["hash"] == hashlib.md5(sub["code"].encode()).hexdigest()), None)},
              open(args.out + ".json", "w"), indent=1)
    print(f"wrote {args.out}.py: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}; trials "
          f"{[(round(t['score'], 3), t['n'], round(t['reference'], 3), round(t['usd_per_game'], 4), t['tag']) for t in trials]}")
    for ch in sub.get("changes") or []:
        print("  -", ch.get("change"), "|", str(ch.get("evidence"))[:240])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True, choices=[1, 2])
    ap.add_argument("--runs", required=True, help="comma-separated run tags (development episodes)")
    ap.add_argument("--sample", required=True, help="json list of episodes for the live trials")
    ap.add_argument("--layer1", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--min-tool-calls", type=int, default=14)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--trial-budget", type=float, default=0.6)
    ap.add_argument("--trial-workers", type=int, default=16)
    ap.add_argument("--exec-model", default="gpt-6-luna", help="the agent's model in the live trials")
    ap.add_argument("--exec-effort", default="low")
    args = ap.parse_args()
    assert args.layer == 1 or args.layer1, "layer 2 needs --layer1"
    args.sample = os.path.abspath(args.sample)
    args.layer1 = os.path.abspath(args.layer1) if args.layer1 else ""
    propose(args)


if __name__ == "__main__":
    main()
