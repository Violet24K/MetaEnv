"""Layer 2: learn an OS-level module for the agent system (T3A on Android) from SOURCE apps, for use on held-out apps.

Apps are split into two folds (folds.py). For target fold X, the optimizer sees only the other fold: the agent's
episodes there (tasks, outcomes, every step's screen, action and summary; the agent already runs with the
Layer-1 protocol module) and the source code of the agent system. It writes ONE app-independent Python module
with hooks into the agent's step loop (android_world/agents/t3a.py, AW_OS_MODULE): what the agent is told, how
its actions are executed, when the next screen is read. The module is proposed once and deployed on fold X as it
is; it is not run on emulators before that. Fold X's tasks, results and trajectories are never shown to the
optimizer.

    python optimizer.py --fold B --folds splits/androidworld/folds.json --source <android_world checkout> \
        --runs <source-fold run dir> [<run dir> ...] --out <dir>      # writes <dir>/r1.py, r1.json, r1_transcript.json

Needs the android_world package on PYTHONPATH (the episodes are pickles of its classes).
"""

import argparse
import collections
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
import results as aw_results  # noqa: E402

SRC = None  # the patched android_world checkout (set from --source)
MAX_ADDED = 500  # characters a module may add to the action prompt

SYSTEM = """You improve a fixed AI agent system that operates Android apps, by writing ONE Python module that
hooks into the system's step loop. The LLM inside the agent is fixed; the apps and the phone are not modified.
What you can change is the layer between them: what the agent is told and shown at each step, how the action it
picks is carried out, and when and how the next screen is read.

Each step the system (source/android_world/agents/t3a.py, class T3A, method step) reads the screen as a list of UI
elements, builds a prompt (goal, summaries of earlier steps, the element list, action documentation, guidelines),
asks the LLM for one action, executes it, reads the screen again and asks the LLM to summarize the step. A task
ends when the agent outputs a status or answer action or when the task's step budget is used up (then it counts
as failed). A checker then inspects the device state or the answer.

You are given the agent's episodes on TRAINING apps (tasks, outcomes, every step) and the source code. Your
module will be used on OTHER apps with unknown tasks, so every change must be app-independent: no app names, no
package-specific logic, no task-specific values. Find out from the training episodes WHY the system fails, look
in the source for the cause, and fix causes that lie in the system layer rather than in one app.

Module format: a Python file defining any of these functions (all optional):

    def action_prompt(prompt: str, ctx) -> str
        Rewrite the action-selection prompt of this step (add, remove or change text: guidance, action
        documentation, the description of the screen). The reply format ("Reason: ...\\nAction: {json}") is fixed.
    def before_action(action: dict, ctx) -> dict | str | None
        Called with the action the agent picked, before it is executed. Return a dict to execute that action
        instead (standard action JSON; this is how you add parameters or new action types: document them in
        action_prompt and translate them here). Return a str if the module carried out or refused the action
        itself: nothing more is executed and the string is shown to the agent as the result of the step.
        Return None to leave the action unchanged.
    def after_action(action: dict, ctx) -> None
        Called after the action was executed and before the next screen is read.
    def summary_prompt(prompt: str, ctx) -> str
        Rewrite the step-summary prompt.

ctx: ctx.goal, ctx.step (1-based), ctx.max_steps (the task's step budget), ctx.history (summaries of earlier
steps), ctx.ui_elements (the elements the agent saw this step; an action's "index" is a position in this list;
fields as in representation_utils.UIElement), ctx.screen_size, ctx.memory (a dict that lives for the episode),
and the input layer: ctx.screen() -> current UI elements read now, ctx.execute(action_dict) runs one standard
action, ctx.key(keycode), ctx.key_combo([keycodes]), ctx.type(text), ctx.tap(x, y), ctx.sleep(seconds).
Only the standard library may be imported. A hook must finish within about 10 seconds. A hook that raises is
skipped for that call, so the system then behaves as without it.

Tools: read_source / grep_source (the agent system's code), episodes (table of the training episodes),
show_episode (steps of one episode), python (run analysis code over the training episodes: this is how you
measure how often something happens before you build for it), test_module (replays recorded steps through your
hooks offline), submit. You have {budget} tool calls.

Method. Audit each stage of the step loop with the python tool over ALL training episodes before reading single
episodes, and build only for what the numbers show:
  1. Observation: is what the system records and shows as the screen after an action what is really there? Compare
     each step's recorded after-screen with the screen the next step starts from, per action type.
  2. Execution: does an action do what the agent meant? Compare the intent of an action (its parameters) with the
     resulting screen, per action type; read the executor's source for options and behaviors the prompt does not
     mention or the agent does not expect.
  3. Information: what does the system know or enforce that the agent is never told (limits, available actions
     and options, state)? Compare the prompt with the source.
  4. Termination: how do failed episodes end, and what in the loop leads there?
Then read a few episodes to confirm each finding, and read the source at that point.

What to build. Mechanisms, not advice: changes in after_action (e.g. poll ctx.screen() until a condition holds,
with a time limit), in before_action (rewrite or carry out actions), and factual additions to the prompt (what
an action or option does, what the limits are). General advice to the agent ("verify before finishing", "inspect
the whole list", "be careful") has been tried and does not help: do not add it. action_prompt may add at most
{max_added} characters to the prompt, and summary_prompt must not be used for advice. Every change must name the
audit number that supports it; a change that concerns fewer than 5% of the training episodes is not worth its
cost. In submit, list each change with that evidence."""

TOOLS = [
    {"name": "read_source", "description": "Lines of a file of the agent system (path relative to "
     "source/android_world, e.g. agents/t3a.py, env/actuation.py, env/json_action.py, env/adb_utils.py, "
     "env/representation_utils.py, env/interface.py, episode_runner.py).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "grep_source", "description": "Regex search over the agent system's Python files (not tests).",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "episodes", "description": "Table of training episodes: id, task, success, steps/budget, how it ended.",
     "parameters": {"type": "object", "properties": {"only_failed": {"type": "boolean"},
                                                     "task_prefix": {"type": "string"}}}},
    {"name": "show_episode", "description": "Steps of one training episode: the agent's reason and action, the "
     "step summary; with screens=true also the element list the agent was shown before the step and the one "
     "recorded after it. Limit the step range when screens=true.",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "first": {"type": "integer"},
                                                     "last": {"type": "integer"}, "screens": {"type": "boolean"}},
                    "required": ["id"]}},
    {"name": "python", "description": "Run Python code. EPISODES is the list of training episodes: dicts with id, "
     "task, goal, success, steps, budget, ending, and steps_data = list of dicts with action (dict or None), "
     "reason, summary, before (list of UI elements: dicts with text, content_description, class_name, "
     "resource_name, package_name, hint_text, is_clickable, is_editable, is_checked, is_focused, is_scrollable, "
     "bbox), after (same, the screen recorded after the step), prompt (the action prompt). Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "test_module", "description": "Load the module and replay recorded training steps through "
     "action_prompt and before_action with a recording ctx: reports exceptions, how the prompt changed and which "
     "actions were rewritten. after_action and real execution cannot be tested offline.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {
             "change": {"type": "string"}, "evidence": {"type": "string"}}}}}, "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]

EL_FIELDS = ("text", "content_description", "class_name", "resource_name", "package_name", "hint_text",
             "is_clickable", "is_editable", "is_checked", "is_focused", "is_scrollable")


def other(fold):
    return "A" if fold == "B" else "B"


def budgets():
    """task -> step budget (10 x the task's complexity), from the upstream registry."""
    sys.path.insert(0, SRC)
    from android_world import registry  # pylint: disable=import-outside-toplevel
    r = registry.TaskRegistry()
    return {n: int(10 * c.complexity) for n, c in r.get_registry(r.ANDROID_WORLD_FAMILY).items()}


def _action(out):
    m = re.search(r"Action:\s*(\{.*\})", out or "", re.S)
    if not m:
        return None
    try:
        return json.JSONDecoder().raw_decode(m.group(1))[0]
    except json.JSONDecodeError:
        return None


def ending(e):
    outs = (e.get("episode_data") or {}).get("action_output") or []
    a = _action(outs[-1]) if outs else None
    if not a:
        return "step budget used up"
    if a.get("action_type") == "status":
        return f"agent declared the task {a.get('goal_status')}"
    if a.get("action_type") == "answer":
        return "agent gave an answer"
    return "step budget used up"


def el_dict(e):
    d = {k: getattr(e, k, None) for k in EL_FIELDS}
    b = getattr(e, "bbox_pixels", None)
    d["bbox"] = (int(b.x_min), int(b.y_min), int(b.x_max), int(b.y_max)) if b else None
    return d


def slim(rows, bud):
    """Plain-dict episodes for the optimizer's tools (no android_world classes: the python tool runs anywhere)."""
    out = []
    for r in rows:
        if r["exception"] is not None:
            continue
        e, ed = r["episode"], r["episode"].get("episode_data") or {}
        outs = ed.get("action_output") or []
        steps = []
        for i, o in enumerate(outs):
            m = re.search(r"Reason:\s*(.*?)\s*Action:", o or "", re.S)
            get = lambda k: (ed.get(k) or [None] * len(outs))[i] if i < len(ed.get(k) or []) else None  # noqa: E731
            steps.append({"action": _action(o), "reason": m.group(1) if m else (o or ""),
                          "summary": get("summary"), "prompt": get("action_prompt"),
                          "before": [el_dict(x) for x in get("before_element_list") or []],
                          "after": [el_dict(x) for x in get("after_element_list") or []] if get("after_element_list") else None,
                          "os_errors": get("os_errors"), "os_result": get("os_result")})
        out.append({"task": e["task_template"], "goal": e.get("goal"), "seed": r["seed"],
                    "instance": e.get("instance_id"), "success": bool(e.get("is_successful")),
                    "steps": e.get("episode_length"), "budget": bud.get(e["task_template"]),
                    "ending": "success" if e.get("is_successful") else ending(e), "steps_data": steps})
    out.sort(key=lambda x: (x["task"], str(x["seed"]), str(x["instance"])))
    for i, x in enumerate(out):
        x["id"] = i
    return out


def load_slim(run_dirs, cache_dir, name):
    """Episodes of the run directories; cached as a pickle the python tool loads."""
    p = os.path.join(cache_dir, f"episodes_{name}.pkl")
    if not os.path.exists(p):
        rows = [r for d in run_dirs for r in aw_results.load(d)]
        pickle.dump(slim(rows, budgets()), open(p, "wb"))
    return p, pickle.load(open(p, "rb"))


# ---------------------------------------------------------------- tools

def source_text(path):
    """A source file as the optimizer sees it."""
    return open(path, errors="replace").read()


def t_read_source(a):
    root = os.path.realpath(os.path.join(SRC, "android_world"))
    p = os.path.realpath(os.path.join(root, a.get("path", "")))
    if not p.startswith(root + os.sep) or not p.endswith(".py") or not os.path.exists(p):
        return "no such file (give a .py path relative to source/android_world)"
    lines = source_text(p).splitlines()
    s = max(1, int(a.get("start") or 1))
    e = min(len(lines), int(a.get("end") or s + 199), s + 399)
    return f"{a['path']} lines {s}-{e} of {len(lines)}\n" + "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


def t_grep_source(a):
    try:
        pat = re.compile(a.get("pattern", ""))
    except re.error as e:
        return f"bad regex: {e}"
    hits = []
    root = os.path.join(SRC, "android_world")
    for d, _, fs in os.walk(root):
        if "task_evals" in d:
            continue
        for f in sorted(fs):
            if f.endswith(".py") and not f.endswith("_test.py"):
                for i, l in enumerate(source_text(os.path.join(d, f)).splitlines(), 1):
                    if pat.search(l):
                        hits.append(f"{os.path.relpath(os.path.join(d, f), root)}:{i}: {l.rstrip()[:200]}")
    return "\n".join(hits[:80]) + (f"\n... {len(hits) - 80} more" if len(hits) > 80 else "") or "no match"


def t_episodes(a, eps):
    rows = [e for e in eps if (not a.get("only_failed") or not e["success"])
            and e["task"].startswith(a.get("task_prefix") or "")]
    c = collections.Counter(e["ending"] for e in rows)
    head = f"{len(rows)} episodes; endings: " + ", ".join(f"{k}: {v}" for k, v in c.most_common())
    return head + "\n" + "\n".join(f"{e['id']:4d} {e['task']:45s} {'ok  ' if e['success'] else 'FAIL'} "
                                   f"{e['steps']}/{e['budget']} steps  {e['ending']}" for e in rows)


def fmt_els(els, limit=70):
    L = []
    for i, e in enumerate(els or []):
        if "systemui" in (e.get("package_name") or ""):
            continue
        flags = "".join(c for c, k in (("C", "is_clickable"), ("E", "is_editable"), ("✓", "is_checked"),
                                       ("F", "is_focused"), ("S", "is_scrollable")) if e.get(k))
        label = (e.get("text") or e.get("content_description") or e.get("hint_text") or "").replace("\n", "\\n")[:80]
        L.append(f"    [{i}] {(e.get('class_name') or '').split('.')[-1]} {label!r} "
                 f"{(e.get('resource_name') or '').split('/')[-1]} {flags}")
    if not L:
        return "    (only system UI elements: status bar etc.)" if els else "    (no elements)"
    return "\n".join(L[:limit]) + (f"\n    ... {len(L) - limit} more" if len(L) > limit else "")


def t_show_episode(a, eps):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(eps):
        return "no such episode id"
    e = eps[a["id"]]
    n = len(e["steps_data"])
    first, last = max(1, int(a.get("first") or 1)), min(n, int(a.get("last") or n))
    if a.get("screens"):
        last = min(last, first + 5)
    L = [f"Task {e['task']}: {e['goal']}\n{'SUCCESS' if e['success'] else 'FAILED'}: {e['ending']}, "
         f"{e['steps']} of {e['budget']} steps. Showing steps {first}-{last} of {n}."]
    for i in range(first - 1, last):
        s = e["steps_data"][i]
        if a.get("screens"):
            L.append(f"--- step {i + 1}: screen shown to the agent\n{fmt_els(s['before'])}")
        L.append(f"step {i + 1}: {json.dumps(s['action'])}\n  reason: {str(s['reason'])[:400]}\n"
                 f"  summary: {str(s['summary'])[:400]}"
                 + (f"\n  module result: {s['os_result']}" if s.get("os_result") else ""))
        if a.get("screens") and s["after"] is not None:
            L.append(f"    screen recorded after the step\n{fmt_els(s['after'])}")
    return "\n".join(L)[:14000]


def t_python(a, pkls):
    pre = ("import pickle, collections, re, json\n"
           + "".join(f"{k} = pickle.load(open({p!r}, 'rb'))\n" for k, p in pkls.items()))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(pre + a.get("code", ""))
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=180,
                           cwd=tempfile.gettempdir())
        out = (r.stdout + ("\nSTDERR:\n" + r.stderr[-2000:] if r.stderr.strip() else "")).strip()
    except subprocess.TimeoutExpired:
        out = "timed out after 180 s"
    finally:
        os.unlink(f.name)
    return out[:8000] or "(no output; print what you need)"


class El:  # recorded element with attribute access, for replaying hooks
    def __init__(self, d):
        self.__dict__.update(d)
        self.bbox_pixels = None


class FakeCtx:
    def __init__(self, ep, i):
        s = ep["steps_data"][i]
        self.goal, self.step, self.max_steps = ep["goal"], i + 1, ep["budget"]
        self.history = [str(x["summary"] or "") for x in ep["steps_data"][:i]]
        self.ui_elements = [El(d) for d in s["before"]]
        self._after = [El(d) for d in (s["after"] or s["before"])]
        self.screen_size, self.memory, self.calls = (1080, 2400), {}, []

    def screen(self):
        return self._after

    def __getattr__(self, name):
        if name in ("execute", "key", "key_combo", "type", "tap", "sleep"):
            return lambda *x: self.calls.append((name, x))
        raise AttributeError(name)


def t_test_module(code, eps):
    try:
        compile(code, "module", "exec")
        bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M)
               if m.split(".")[0] not in sys.stdlib_module_names]
        if bad:
            return False, f"only the standard library may be imported; found {bad}"
        mod = {}
        exec(code, mod)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-1500:]
    hooks = [h for h in ("action_prompt", "before_action", "after_action", "summary_prompt") if callable(mod.get(h))]
    if not hooks:
        return False, "the module defines none of the hooks"
    errs, n, changed, rewritten, handled, example, t0, grow = [], 0, 0, collections.Counter(), 0, None, time.time(), 0
    for ep in eps[::3]:
        mem = {}
        for i, s in enumerate(ep["steps_data"]):
            ctx = FakeCtx(ep, i)
            ctx.memory = mem
            n += 1
            try:
                if "action_prompt" in hooks and s["prompt"]:
                    p = mod["action_prompt"](s["prompt"], ctx)
                    if not isinstance(p, str) or "Your Answer:" not in p:
                        errs.append(f"action_prompt must return the prompt string ending as before (episode {ep['id']} step {i + 1})")
                    elif p != s["prompt"]:
                        changed += 1
                        grow = max(grow, len(p) - len(s["prompt"]))
                        if example is None or i == 4:
                            example = (ep["id"], i + 1, s["prompt"], p)
                if "before_action" in hooks and isinstance(s["action"], dict):
                    r = mod["before_action"](dict(s["action"]), ctx)
                    if isinstance(r, str):
                        handled += 1
                    elif isinstance(r, dict) and r != s["action"]:
                        rewritten[f"{json.dumps(s['action'])[:90]} -> {json.dumps(r)[:90]}"] += 1
                    elif r is not None and not isinstance(r, dict):
                        errs.append(f"before_action returned {type(r).__name__}")
                if "after_action" in hooks and isinstance(s["action"], dict):
                    mod["after_action"](dict(s["action"]), ctx)
            except Exception:  # pylint: disable=broad-exception-caught
                errs.append(f"episode {ep['id']} step {i + 1}: " + traceback.format_exc()[-500:])
    if grow > MAX_ADDED:
        errs.append(f"action_prompt adds up to {grow} characters; the limit is {MAX_ADDED}. Keep facts, drop advice.")
    rep = [f"hooks: {hooks}; replayed {n} recorded steps in {time.time() - t0:.1f}s",
           f"action_prompt changed the prompt on {changed} steps; before_action rewrote {sum(rewritten.values())} "
           f"actions and handled {handled} itself"]
    rep += [f"  {k}  x{v}" for k, v in rewritten.most_common(5)]
    if example:
        import difflib  # pylint: disable=import-outside-toplevel
        d = [l for l in difflib.unified_diff(example[2].splitlines(), example[3].splitlines(), lineterm="", n=0)
             if not l.startswith(("---", "+++", "@@"))]
        rep.append(f"prompt diff on episode {example[0]} step {example[1]}:\n" + "\n".join(d)[:2500])
    if errs:
        rep.append(f"{len(errs)} ERRORS, first ones:\n" + "\n".join(errs[:4]))
    return not errs, "\n".join(rep)


# ---------------------------------------------------------------- propose

def propose(fold, folds, run_dirs, out_dir, model, effort, max_calls, min_calls=35, rnd=1):
    from metaenv.llm import make_client, usd as usd_of  # pylint: disable=import-outside-toplevel
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f"r{rnd}.py")
    if os.path.exists(dest):
        print("exists:", dest)
        return dest
    tr = other(fold)
    pkl, eps = load_slim(run_dirs, out_dir, f"{tr}_base")
    pkls = {"EPISODES": pkl}
    user = (f"TRAINING APPS: {', '.join(folds[tr]['apps'])}. {len(eps)} episodes of the agent "
            f"({sum(e['success'] for e in eps)} successful), 3 runs of each of {len({e['task'] for e in eps})} tasks.\n")
    user += "\nAnalyse, then write, test and submit the module."
    msgs = [{"role": "system", "content": SYSTEM.replace("{budget}", str(max_calls)).replace("{max_added}", str(MAX_ADDED))}, {"role": "user", "content": user}]
    client = make_client(timeout=600, max_retries=3, tag="aw-osopt")
    sub, calls, usd, counts, forced_turns = None, 0, 0.0, collections.Counter(), 0
    while sub is None and forced_turns < 4:
        forced = calls >= max_calls - 1
        forced_turns += forced
        resp = client.chat.completions.create(
            model=model, reasoning_effort=effort, messages=msgs, tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "submit"}} if forced else "required")
        usd += usd_of(resp.usage.prompt_tokens, resp.usage.completion_tokens)
        m = resp.choices[0].message
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [tc.model_dump() for tc in m.tool_calls or []]})
        for tc in m.tool_calls or []:
            calls += 1
            name = tc.function.name
            counts[name] += 1
            try:
                a = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                a, name = {}, "bad_arguments"
            try:
                if name == "read_source":
                    result = t_read_source(a)
                elif name == "grep_source":
                    result = t_grep_source(a)
                elif name == "episodes":
                    result = t_episodes(a, eps)
                elif name == "show_episode":
                    result = t_show_episode(a, eps)
                elif name == "python":
                    result = t_python(a, pkls)
                elif name == "test_module":
                    result = t_test_module(a.get("code", ""), eps)[1]
                elif name == "submit" and calls < min_calls and not forced:
                    result = (f"NOT ACCEPTED YET: only {calls} tool calls used; use at least {min_calls}. Measure with "
                              "the python tool how often each problem you fix occurs, and read the source at that point.")
                elif name == "submit":
                    ok, rep = t_test_module(a.get("code", ""), eps)
                    if ok:
                        sub, result = a, "accepted"
                    else:
                        result = "REJECTED by the offline replay:\n" + rep
                else:
                    result = "the arguments were not valid JSON" if name == "bad_arguments" else f"unknown tool {name}"
            except Exception:  # pylint: disable=broad-exception-caught
                result = "TOOL ERROR:\n" + traceback.format_exc()[-1200:]
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
        print(f"  [{fold} r{rnd}] calls {calls} {dict(counts)} ${usd:.2f}", flush=True)
    json.dump(msgs, open(os.path.join(out_dir, f"r{rnd}_transcript.json"), "w"), indent=1)
    if sub is None:
        raise SystemExit("optimizer did not produce a module")
    open(dest, "w").write(sub["code"])
    json.dump({"code": sub["code"], "changes": sub.get("changes"), "calls": calls, "tools": dict(counts), "usd": usd,
               "model": model}, open(os.path.join(out_dir, f"r{rnd}.json"), "w"), indent=1)
    print(f"wrote {dest}: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}")
    for c in sub.get("changes") or []:
        print("  -", c.get("change"), "|", str(c.get("evidence"))[:200])
    return dest


# ---------------------------------------------------------------- runs


def main():
    global SRC
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["A", "B"], help="TARGET fold; the optimizer sees only the other")
    ap.add_argument("--folds", required=True, help="folds file (splits/androidworld/folds.json)")
    ap.add_argument("--source", required=True, help="the patched android_world checkout")
    ap.add_argument("--runs", required=True, nargs="+", help="run directories of the agent on the SOURCE fold")
    ap.add_argument("--out", required=True, help="output directory: r1.py, r1.json, r1_transcript.json")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tool-calls", type=int, default=80)
    ap.add_argument("--min-tool-calls", type=int, default=35, help="a submit before this many tool calls is sent back")
    args = ap.parse_args()
    SRC = os.path.abspath(args.source)
    folds = json.load(open(args.folds))
    source_tasks = set(folds[other(args.fold)]["tasks"])
    for d in args.runs:  # information boundary: only episodes of source-fold tasks may be read
        foreign = {r["task"] for r in aw_results.load(d)} - source_tasks
        if foreign:
            raise SystemExit(f"{d} holds episodes of tasks outside the source fold: {sorted(foreign)[:5]}")
    propose(args.fold, folds, args.runs, args.out, args.model, args.effort, args.max_tool_calls, args.min_tool_calls)


if __name__ == "__main__":
    main()
