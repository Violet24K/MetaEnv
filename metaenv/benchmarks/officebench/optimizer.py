"""Learn modules for the OfficeBench agent system from TRAINING workflows, to be tested on held-out workflows.

Two layers, each one Python module with hooks into the step loop (runner.py --module):

  layer 1  general capabilities and constraints of the agent in this world: how the fixed LLM behaves as an agent
           whatever the task (reply protocol, limits, termination). Nothing app-specific.
  layer 2  what is specific to the environment: the apps' operations (their documentation, what they return, how
           they are executed), learned from the agent's experience WITH layer 1 already applied.

For test fold X the optimizer sees only the other fold's episodes (folds file: workflow families) and the source
of the agent system (apps, policy, environment, runner); never the checks (utils/evaluate.py, checks.py, tasks/).
From a task file only the instruction text is used (it is part of every recorded prompt). The outcome shown for an
episode is --outcome: `is_pass` (upstream's checks, what the optimizer saw in the paper's runs) or `is_pass_fix`.

    python optimizer.py --source SRC --episodes EP --folds F --out MODS --fold A --layer 1 --runs base,base2
    python optimizer.py --source SRC --episodes EP --folds F --out MODS --fold A --layer 2 --runs l1A_tr \
        --layer1 MODS/A/l1.py
Output: <out>/<fold>/l<layer>.py, .json (changes, cost), _transcript.json, episodes_l<layer>.pkl

The runner is shown to the optimizer under the name `run.py` (the name the prompts use).
"""

import argparse
import ast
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
RUNNER = os.path.join(HERE, "runner.py")  # `run.py` for the optimizer
SRC = EPISODES = FOLDS = MODS = None  # set in main() from --source / --episodes / --folds / --out
PASS, FAILED = "is_pass", "failed_check"  # --outcome is_pass_fix switches to the corrected outcome
MAX_ADDED = 800  # characters one module may add to a prompt
READABLE = ("apps/", "utils/policies.py", "utils/env.py", "utils/helper.py", "intercode/", "run.py")

COMMON = """You improve a fixed AI agent system that does office tasks (spreadsheets, documents, PDFs, calendar, email,
shell) inside a docker container, by writing ONE Python module that hooks into the system's step loop. The LLM
inside the agent is fixed and the tasks are not modified. What you can change is the layer between the LLM and the
apps: what the agent is told at each step, how its reply becomes an action, how the action is carried out, and what
comes back as the observation.

Each step the system (run.py: module_loop; utils/policies.py: LLMPolicy.build_prompt) builds a prompt (task, history
of earlier actions with their observations, the operations of the current app with one-line documentation), asks
the LLM for one action as a Python/JSON dict, executes it (utils/env.py: exec_action; each operation is a script in
apps/) and appends (action, observation) to the history. An episode ends with the finish_task action, when the
same action was given 5 times in a row, or after {max_steps} steps. A checker then inspects the files, calendar,
emails and the answer left behind.

You are given the agent's episodes on TRAINING task families (every step: prompt, raw reply, action, observation;
outcome) and the source code. The module will be used on OTHER task families over the same apps, so nothing in it
may depend on a particular task, file name or value.

Module format: a Python file defining any of these functions (all optional; standard library only):

    def action_prompt(prompt: str, ctx) -> str
        Rewrite the prompt of this step. It must still end with '##Command:'.
    def on_reply(reply: str, ctx) -> None | str | dict
        Called with the LLM's raw reply before it is parsed. Return None to leave it, a str to use instead of the
        reply, or {{"retry": text}} to ask the LLM again with `text` appended to the same prompt (at most 2 times
        per step; a retry does not use up a step).
    def before_action(action: dict, ctx) -> None | dict | str
        Called with the parsed action before it is executed. A dict is executed instead (this is how to add
        parameters or new operations: document them in action_prompt and translate them here). A str means the
        module carried out or refused the action itself; the string becomes the observation.
    def after_action(action, observation, ctx) -> None | str
        Called after execution. A str replaces the observation that is kept in the history and shown in all later
        prompts.

ctx: ctx.task, ctx.step (1-based), ctx.max_steps, ctx.history (list of (action, observation) so far),
ctx.current_app, ctx.apps (app -> {{operation -> its one-line documentation}}), ctx.memory (dict for the episode),
ctx.run(command) -> output of a shell command in the task container (python3 with openpyxl, python-docx, PyPDF2
etc. is installed there). A hook that raises is skipped for that call.

Tools: read_source / grep_source (the agent system's code), episodes (table of training episodes), show_episode,
python (run analysis code over all training episodes: measure how often something happens before you build for
it), test_module (replays the recorded steps through your hooks offline and reports what they would have done),
submit. You have {budget} tool calls; use at least {min_calls} before submitting.

{layer}

Rules. Measure first, over ALL training episodes, with the python tool; then read a few episodes and the source at
that point; build only for what the numbers show. Build mechanisms and state facts; general advice to the agent
("be careful", "verify your work", "plan first") has been tried and does not help. A module may add at most
{max_added} characters to a prompt. A change that concerns fewer than 5% of the training episodes is not worth its
cost. In submit, list each change with the measurement that supports it."""

LAYER1 = """YOUR LAYER: the general capabilities and constraints of this agent. Find how this LLM behaves as an agent in this
system irrespective of which app or operation is involved, and what the system enforces or assumes that the agent
does not know or does not comply with. Audit over all training episodes:
  1. Reply: how often is the LLM's reply not executed as the action it intended, and in which forms does that occur?
     What does the system do then, and what does it cost the episode?
  2. Limits: which limits does the system or the model API enforce (steps, sizes, time) that the agent is not told
     or that the system itself runs into? How do the quantities involved grow over an episode?
  3. Termination: how do failed episodes end, and what in the loop leads there?
This layer must not contain anything about a particular app or operation (no app names, no file formats): it has
to hold for any set of apps. App-specific problems belong to a second layer that is built later."""

LAYER2 = """YOUR LAYER: what is specific to this environment, i.e. the apps and their operations. A first module with the
general layer (reply protocol, limits, termination) is ALREADY applied; its code is given below and the training
episodes were recorded with it. Do not repeat or undo it. Audit over all training episodes, per app and operation:
  1. Observation: after an operation, does the agent get what it needs to know (what changed, what is there now,
     why it failed)? Compare observations with what the agent does next.
  2. Execution: does an operation do what the agent meant? Look at arguments, defaults, quoting, errors, and what
     the operation's script really does (apps/*).
  3. Information: what does the documentation shown to the agent omit that the source shows (arguments, behavior,
     formats, limits, where things are stored)?
  4. Missing operations: what does the agent do in many steps or through the shell because no operation does it
     directly? A new or extended operation can be documented in action_prompt and carried out in before_action
     (ctx.run).
Here app-specific content is wanted, as long as it does not depend on a particular task."""

TOOLS = [
    {"name": "read_source", "description": "Lines of a file of the agent system: apps/<app>_app/<file>.py, "
     "apps/__init__.py, utils/policies.py, utils/env.py, intercode/envs/ic_env.py, intercode/utils/utils.py, run.py "
     "(the runner with the module hooks).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "grep_source", "description": "Regex search over the agent system's Python files.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "episodes", "description": "Table of training episodes: id, task id, success, steps, how it ended, task.",
     "parameters": {"type": "object", "properties": {"only_failed": {"type": "boolean"}}}},
    {"name": "show_episode", "description": "Steps of one training episode: raw reply, action, observation. With "
     "prompt_of_step=k also the full prompt of step k.",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "first": {"type": "integer"},
                                                     "last": {"type": "integer"}, "prompt_of_step": {"type": "integer"}},
                    "required": ["id"]}},
    {"name": "python", "description": "Run Python code. EPISODES is the list of training episodes: dicts with id, "
     "task_id, run, task, n_apps, success, failed_check (name of the first failed check, or None), steps, max_steps, "
     "finished, ending, error, system (the system message), and steps_data = list of dicts with prompt, reply (raw "
     "LLM reply), action (dict if it parsed, else the string that was executed), observation, rejected (the "
     "system answered 'Malformed action'). Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "test_module", "description": "Load the module and replay recorded training steps through its hooks "
     "with a recording ctx (ctx.run returns ''): reports exceptions, prompt growth, for which recorded replies "
     "on_reply asks for a retry or substitutes, which actions before_action rewrites or handles, how after_action "
     "changes observations.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {
             "audit": {"type": "integer"}, "change": {"type": "string"}, "evidence": {"type": "string"}}}}},
         "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def load_episodes(fold, runs, max_steps):
    F = json.load(open(FOLDS))[fold]["tasks"]
    eps = []
    for run in runs:
        for t in F:
            for p in sorted(glob.glob(os.path.join(EPISODES, run, t, "*", "result.json"))):
                d = os.path.dirname(p)
                r = json.load(open(p))
                env = json.load(open(os.path.join(d, "env_history.json")))
                llm = json.load(open(os.path.join(d, "llm_history.json")))
                steps = []
                for i in range(max(len(env), len(llm))):
                    a, o = env[i] if i < len(env) else (None, None)
                    _, prompt, reply = llm[i] if i < len(llm) else (None, None, None)
                    steps.append({"prompt": prompt, "reply": reply, "action": a, "observation": o,
                                  "rejected": bool(o) and str(o).startswith("Malformed action")})
                last = env[-1][0] if env else None
                ending = ("error: " + r["error"].strip().splitlines()[-1][:160]) if r.get("error") else \
                    (last.get("action") if isinstance(last, dict) and last.get("action") in ("finish_task", "got_stuck")
                     else "step limit")
                eps.append({"id": len(eps), "task_id": t, "subtask": r["subtask_id"], "run": run,
                            "task": json.load(open(os.path.join(SRC, "tasks", t, "subtasks", f"{r['subtask_id']}.json")))["task"],
                            "n_apps": int(t[0]), "success": bool(r[PASS]),
                            "failed_check": None if r[PASS] else str(r[FAILED])[:60], "steps": len(steps),
                            "max_steps": max_steps, "finished": r["finished"], "ending": ending, "error": r.get("error"),
                            "system": llm[0][0] if llm else "", "steps_data": steps})
    return eps


def readable(path):
    path = path.lstrip("./")
    if not any(path == r or path.startswith(r) for r in READABLE) or ".." in path or not path.endswith(".py"):
        return None
    p = RUNNER if path == "run.py" else os.path.join(SRC, path)
    return p if os.path.exists(p) else None


def t_read_source(a):
    p = readable(a.get("path", ""))
    if not p:
        return "not available (readable: " + ", ".join(READABLE) + ")"
    lines = open(p, errors="replace").read().splitlines()
    s = max(1, int(a.get("start") or 1))
    e = min(len(lines), int(a.get("end") or s + 199), s + 399)
    return f"{a['path']} lines {s}-{e} of {len(lines)}\n" + "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


def t_grep_source(a):
    try:
        pat = re.compile(a.get("pattern", ""))
    except re.error as e:
        return f"bad regex: {e}"
    files = [RUNNER]
    for root in ("apps", "intercode"):
        for d, _, fs in os.walk(os.path.join(SRC, root)):
            files += [os.path.join(d, f) for f in sorted(fs) if f.endswith(".py")]
    files += [os.path.join(SRC, "utils", f) for f in ("policies.py", "env.py", "helper.py")]
    hits = []
    for f in files:
        name = "run.py" if f == RUNNER else os.path.relpath(f, SRC)
        for i, l in enumerate(open(f, errors="replace").read().splitlines(), 1):
            if pat.search(l):
                hits.append(f"{name}:{i}: {l.rstrip()[:200]}")
    return "\n".join(hits[:80]) + (f"\n... {len(hits) - 80} more" if len(hits) > 80 else "") or "no match"


def t_episodes(a, eps):
    rows = [e for e in eps if not a.get("only_failed") or not e["success"]]
    c = collections.Counter(e["ending"].split(":")[0] for e in rows)
    return (f"{len(rows)} episodes; endings: " + ", ".join(f"{k}: {v}" for k, v in c.most_common()) + "\n"
            + "\n".join(f"{e['id']:4d} {e['task_id']:6s} {e['run']:8s} {'ok  ' if e['success'] else 'FAIL'} {e['steps']:2d} steps "
                        f"{e['ending'][:22]:22s} {e['task'][:90]}" for e in rows))[:16000]


def t_show_episode(a, eps):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(eps):
        return "no such episode id"
    e = eps[a["id"]]
    n = len(e["steps_data"])
    first, last = max(1, int(a.get("first") or 1)), min(n, int(a.get("last") or n))
    L = [f"Task {e['task_id']} ({e['n_apps']} apps): {e['task']}\n{'SUCCESS' if e['success'] else 'FAILED (' + str(e['failed_check']) + ')'}; "
         f"ended by: {e['ending']}; {n} steps. Showing {first}-{last}."]
    k = a.get("prompt_of_step")
    if isinstance(k, int) and 1 <= k <= n:
        L.append(f"--- system message\n{e['system']}\n--- prompt of step {k}\n{str(e['steps_data'][k - 1]['prompt'])[:9000]}\n---")
    for i in range(first - 1, last):
        s = e["steps_data"][i]
        L.append(f"step {i + 1}: reply {str(s['reply'])[:500]!r}\n  action {str(s['action'])[:400]}\n"
                 f"  observation {str(s['observation'])[:600]!r}")
    return "\n".join(L)[:16000]


def t_python(a, pkl):
    pre = f"import pickle, collections, re, json, ast\nEPISODES = pickle.load(open({pkl!r}, 'rb'))\n"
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
    def __init__(self, ep, i, apps, memory):
        self.task, self.step, self.max_steps, self.apps, self.memory = ep["task"], i + 1, ep["max_steps"], apps, memory
        self.history = [(s["action"], s["observation"]) for s in ep["steps_data"][:i]]
        sw = [a.get("target_app") for a, _ in self.history if isinstance(a, dict) and a.get("action") == "switch_app"]
        self.current_app = sw[-1] if sw else None
        self.ran = []

    def run(self, command):
        self.ran.append(str(command))
        return ""


def app_docs():
    """app -> {operation -> documentation}, as ctx.apps in run.py."""
    sys.path.insert(0, SRC)
    import apps as ob_apps  # pylint: disable=import-outside-toplevel
    return {a: {n: getattr(m, "DEMO", "") for n, m in acts.items()} for a, acts in ob_apps.AVAILABLE_ACTIONS.items()}


def t_test_module(code, eps, layer):
    try:
        compile(code, "module", "exec")
        bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M) if m.split(".")[0] not in sys.stdlib_module_names]
        if bad:
            return False, f"only the standard library may be imported; found {bad}"
        if layer == 1 and (hit := re.findall(r"\b(excel|xlsx|docx|pdf|ocr|calendar|email|openpyxl|ics)\b", code, re.I)):
            return False, f"layer 1 must not be app-specific; the code mentions {sorted(set(h.lower() for h in hit))}"
        mod = {"__name__": "ob_module"}
        exec(code, mod)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-1500:]
    hooks = [h for h in ("action_prompt", "on_reply", "before_action", "after_action") if callable(mod.get(h))]
    if not hooks:
        return False, "the module defines none of the hooks"
    apps, errs, n, grow, t0 = app_docs(), [], 0, 0, time.time()
    c, ex = collections.Counter(), collections.defaultdict(list)
    for ep in eps[::2]:
        mem = {}
        for i, s in enumerate(ep["steps_data"]):
            if s["prompt"] is None or s["reply"] is None:
                continue
            ctx = FakeCtx(ep, i, apps, mem)
            n += 1
            try:
                if "action_prompt" in hooks:
                    p = mod["action_prompt"](s["prompt"], ctx)
                    if not isinstance(p, str) or not p.rstrip().endswith("##Command:"):
                        errs.append(f"action_prompt must return a prompt that ends with '##Command:' (episode {ep['id']} step {i + 1})")
                    else:
                        c["prompt_changed"] += p != s["prompt"]
                        grow = max(grow, len(p) - len(s["prompt"]))
                        c["prompt_shrunk"] += len(p) < len(s["prompt"])
                        if p != s["prompt"] and len(ex["prompt"]) < 1 and i >= 3:
                            import difflib  # pylint: disable=import-outside-toplevel
                            ex["prompt"].append("\n".join(l for l in difflib.unified_diff(s["prompt"].splitlines(), p.splitlines(), lineterm="", n=0)
                                                          if not l.startswith(("---", "+++", "@@")))[:1800])
                if "on_reply" in hooks:
                    v = mod["on_reply"](s["reply"], ctx)
                    kind = "retry" if isinstance(v, dict) and v.get("retry") else "substitute" if isinstance(v, str) else "pass"
                    c[f"reply_{kind}_{'rejected' if s['rejected'] else 'accepted'}"] += 1
                    if kind != "pass" and len(ex[kind]) < 3:
                        ex[kind].append(f"{s['reply'][:120]!r} -> {str(v)[:200]!r}")
                if "before_action" in hooks and isinstance(s["action"], dict):
                    r = mod["before_action"](dict(s["action"]), ctx)
                    if isinstance(r, str):
                        c["action_handled"] += 1
                    elif isinstance(r, dict) and r != s["action"]:
                        c["action_rewritten"] += 1
                        if len(ex["rewrite"]) < 3:
                            ex["rewrite"].append(f"{str(s['action'])[:120]} -> {str(r)[:160]}")
                if "after_action" in hooks and s["observation"] is not None:
                    r = mod["after_action"](s["action"], s["observation"], ctx)
                    if isinstance(r, str) and r != s["observation"]:
                        c["observation_changed"] += 1
                        if len(ex["obs"]) < 3:
                            ex["obs"].append(f"{len(str(s['observation']))} chars -> {len(r)} chars: {r[:160]!r}")
                c["ctx_run_calls"] += len(ctx.ran)
            except Exception:  # pylint: disable=broad-exception-caught
                errs.append(f"episode {ep['id']} step {i + 1}: " + traceback.format_exc()[-500:])
    if grow > MAX_ADDED:
        errs.append(f"action_prompt adds up to {grow} characters; the limit is {MAX_ADDED}.")
    rep = [f"hooks: {hooks}; replayed {n} recorded steps in {time.time() - t0:.1f}s",
           f"action_prompt: changed {c['prompt_changed']} prompts, made {c['prompt_shrunk']} shorter, largest growth {grow} chars",
           f"on_reply on replies the system REJECTED: retry {c['reply_retry_rejected']}, substitute {c['reply_substitute_rejected']}, "
           f"left alone {c['reply_pass_rejected']}; on replies the system ACCEPTED: retry {c['reply_retry_accepted']}, "
           f"substitute {c['reply_substitute_accepted']}, left alone {c['reply_pass_accepted']}",
           f"before_action: rewrote {c['action_rewritten']}, handled itself {c['action_handled']}; after_action changed "
           f"{c['observation_changed']} observations; ctx.run called {c['ctx_run_calls']} times (returns '' offline)"]
    for k, v in ex.items():
        rep += [f"  example ({k}): {x}" for x in v]
    if errs:
        rep.append(f"{len(errs)} ERRORS, first ones:\n" + "\n".join(errs[:4]))
    return not errs, "\n".join(rep)


def propose(args):
    from metaenv.llm import make_client, usd as usd_of
    out_dir = os.path.join(MODS, args.fold)
    os.makedirs(out_dir, exist_ok=True)
    name = f"l{args.layer}"
    dest = os.path.join(out_dir, name + ".py")
    if os.path.exists(dest):
        print("exists:", dest)
        return
    train = "B" if args.fold == "A" else "A"
    eps = load_episodes(train, args.runs.split(","), args.max_steps)
    assert eps, "no training episodes found"
    pkl = os.path.join(out_dir, f"episodes_{name}.pkl")
    pickle.dump(eps, open(pkl, "wb"))
    system = COMMON.format(max_steps=args.max_steps, budget=args.max_tool_calls, min_calls=args.min_tool_calls, max_added=MAX_ADDED,
                           layer=LAYER1 if args.layer == 1 else LAYER2)
    user = (f"{len(eps)} training episodes ({sum(e['success'] for e in eps)} successful) of "
            f"{len({(e['task_id'], e['subtask']) for e in eps})} tasks, runs: {args.runs}.\n")
    if args.layer == 2:
        user += "\nGENERAL-LAYER MODULE ALREADY APPLIED (do not repeat):\n```python\n" + open(args.layer1).read() + "\n```\n"
    user += "\nAnalyse, then write, test and submit the module."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = make_client(timeout=600, max_retries=3, tag="ob-opt")
    sub, calls, usd, counts, forced_turns = None, 0, 0.0, collections.Counter(), 0
    while sub is None and forced_turns < 4:
        forced = calls >= args.max_tool_calls - 1
        forced_turns += forced
        resp = client.chat.completions.create(
            model=args.model, reasoning_effort=args.effort, messages=msgs, tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "submit"}} if forced else "required")
        usd += usd_of(resp.usage.prompt_tokens, resp.usage.completion_tokens)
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
                elif fn == "episodes":
                    result = t_episodes(a, eps)
                elif fn == "show_episode":
                    result = t_show_episode(a, eps)
                elif fn == "python":
                    result = t_python(a, pkl)
                elif fn == "test_module":
                    result = t_test_module(a.get("code", ""), eps, args.layer)[1]
                elif fn == "submit" and calls < args.min_tool_calls and not forced:
                    result = (f"NOT ACCEPTED YET: only {calls} tool calls used; use at least {args.min_tool_calls}. Measure with the "
                              "python tool how often each problem you fix occurs, and read the source at that point.")
                elif fn == "submit":
                    ok, rep = t_test_module(a.get("code", ""), eps, args.layer)
                    if ok:
                        sub, result = a, "accepted"
                    else:
                        result = "REJECTED by the offline replay:\n" + rep
                else:
                    result = "the arguments were not valid JSON" if fn == "bad_arguments" else f"unknown tool {fn}"
            except Exception:  # pylint: disable=broad-exception-caught
                result = "TOOL ERROR:\n" + traceback.format_exc()[-1200:]
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
        print(f"  [{args.fold} l{args.layer}] calls {calls} {dict(counts)} ${usd:.2f}", flush=True)
    json.dump(msgs, open(os.path.join(out_dir, name + "_transcript.json"), "w"), indent=1)
    if sub is None:
        raise SystemExit("optimizer did not produce a module")
    open(dest, "w").write(sub["code"])
    json.dump({"code": sub["code"], "changes": sub.get("changes"), "calls": calls, "tools": dict(counts), "usd": usd,
               "model": args.model, "effort": args.effort, "runs": args.runs, "layer": args.layer,
               "train_fold": train}, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
    print(f"wrote {dest}: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}")
    for ch in sub.get("changes") or []:
        print("  -", ch.get("change"), "|", str(ch.get("evidence"))[:240])


def main():
    global SRC, EPISODES, FOLDS, MODS, PASS, FAILED
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="the OfficeBench source tree (scripts/setup/officebench.sh)")
    ap.add_argument("--episodes", required=True, help="the runner's --out directory")
    ap.add_argument("--folds", required=True, help="folds file")
    ap.add_argument("--out", required=True, help="directory for the modules: <out>/<fold>/l<layer>.py")
    ap.add_argument("--fold", required=True, choices=["A", "B"], help="TEST fold; the optimizer sees only the other")
    ap.add_argument("--layer", type=int, required=True, choices=[1, 2])
    ap.add_argument("--runs", required=True, help="comma-separated run tags whose training-fold episodes are shown")
    ap.add_argument("--layer1", default="", help="layer 2: the layer-1 module the episodes were recorded with")
    ap.add_argument("--outcome", default="is_pass", choices=["is_pass", "is_pass_fix"],
                    help="which stored outcome of an episode the optimizer is shown")
    ap.add_argument("--max-steps", type=int, default=20, help="the step limit the episodes were run with")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tool-calls", type=int, default=60)
    ap.add_argument("--min-tool-calls", type=int, default=25)
    args = ap.parse_args()
    SRC, EPISODES, FOLDS, MODS = os.path.realpath(args.source), os.path.abspath(args.episodes), args.folds, os.path.abspath(args.out)
    PASS, FAILED = args.outcome, "failed_check" + args.outcome[len("is_pass"):]
    propose(args)


if __name__ == "__main__":
    main()
