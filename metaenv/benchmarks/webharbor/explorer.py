"""Site optimizer: explores one website without tasks and without any score, and writes one agent-side adapter.

The optimizer is the frozen backbone with three tools:
  explore         open a page of a fresh copy of the live site (text, forms, links), optionally run a DOM snippet
                  first; the HTTP requests the browser sent are appended (what a browser's network panel shows)
  try_action      smoke-test one action of a draft adapter on a fresh copy of the site
  submit_adapter  submit the module with at least two tests per action. The tests run on a fresh copy of the site
                  (local validation gate): failing actions are returned for repair and, at the end of the budget,
                  removed from the adapter.
It never reads the site's tasks, verifiers, databases or source code, and no task is ever run for it.

--experience-text: a file with experience from OTHER websites (brief.py), placed verbatim in the first message.
--guidance: tell the optimizer that prompt() may also carry site guidance for the agent.

Output: <run>/episodes/<tag>/episode.json (diagnosis, intent, code, gate results), transcript.json, and the module
<run>/adapters/auto/<tag>.py (imported by the runner as `auto.<tag>`).

    python explorer.py --site amtrak --tag amtrak_noexp --model gpt-6-luna --try-replica 1
"""

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from metaenv.llm import make_client

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
from paths import AUTO  # noqa: E402
from runner import Ledger  # noqa: E402

RULES_AND_API = """Rules for adapter actions (soundness):
- Only do what the site's own front end does for a human: navigate to URLs the UI would open,
  issue the same GET requests its JavaScript issues, submit the page's own forms. Never fabricate
  POST requests or write state the UI could not write.
- Be general for this site: never hard-code answers, task-specific values, or task ids.
- Raw browser actions stay available; your actions are shortcuts, not replacements.
- Prefer few, high-value actions that remove the steps where the agent actually got stuck.

Adapter API (module must define ADAPTER):
```python
from adapters import generic
from adapters.generic import js          # await js(browser, JS_FUNCTION_SOURCE, *args) -> json.loads(result)
# JS_FUNCTION_SOURCE is a JS arrow function returning JSON.stringify(...); may be async via (() => (async () => {...})())

async def my_action(browser, params, ctx):   # params: dict from the agent; ctx["base_url"] = site root URL
    await browser.navigate_to(ctx["base_url"].rstrip("/") + "/some/path?x=1")
    page_text = await generic.read_page(browser, {"max_chars": 6000}, ctx)   # full text of current page
    return "result text for the agent"       # start with "ERROR:" on failure

class Adapter(generic.Adapter):              # generic already provides read_page and a site map
    name = "auto"
    def __init__(self):
        super().__init__()
        self.actions.update({"my_action": my_action})
    def prompt(self):
        return super().prompt() + '  my_action {"x": "<...>"} -> what it does and returns\\n'

ADAPTER = Adapter()
```
Other browser helpers: `await browser.get_current_page_url()`; `page = await browser.get_current_page()`.

"""

INTRO = ("You can explore the live website like a user with the browser's developer tools open: open pages, run "
         "DOM snippets in them, and see the HTTP requests the browser sends.")

SYSTEM_B = """You improve how an AI web agent uses one website by writing an *agent-side adapter*:
a Python module that adds typed actions to the agent's browser action space. The website itself
is never modified. {intro}

You do NOT know which tasks the agent will be given. It will be evaluated on a diverse set of realistic tasks
that users of this kind of website do (searching, comparing, looking things up, managing an account or booking).
Your adapter must help on such tasks in general, and must not slow the agent down on tasks it does not help with.

The agent: an LLM that each turn sees the DOM of the visible viewport and picks one action
(click/input/scroll/navigate/... by element index, or an adapter action), max 15 steps per task.
Adapter actions return text that is shown to the agent and stays visible for the rest of the task.

""" + RULES_AND_API + """Workflow (you have about {budget} tool calls; use them):
1. Explore the site's main sections (search and results, booking steps, account/trips, information/help pages) to
   learn its workflows and where an agent clicking through the UI would waste steps or get stuck (multi-step forms,
   hidden filters, information spread across pages, ...).
2. Write the module. Put JS in Python raw strings (r\"\"\"...\"\"\"). Smoke-test every action with try_action and fix it
   until its latest test returns a correct result; drop actions you cannot make work.
3. Call submit_adapter with the complete module source and, for EVERY action, at least 2 tests with realistic and
   varied parameters (different cities/dates/values a user might give). The tests are run on a fresh copy of the site:
   if any test raises or returns text starting with "ERROR", the submission is returned to you with the outputs to fix.
   At the end of the budget, actions that still fail their tests are removed from the adapter."""

GUIDANCE = """

Besides actions, the adapter can give the agent GUIDANCE: prompt() may append a short section (at most 12 lines,
starting with the line "SITE GUIDANCE:") that tells the agent how tasks on this website are done correctly: where
things are, which page must be opened for which kind of question, what a complete answer contains, pitfalls of this
site's UI. Guidance costs no steps and applies to every task, including those your actions do not cover. Write only
what you verified on the site or what applies to this kind of site in general; never task-specific values."""

EXPLORE_TOOL = {"type": "function", "function": {
    "name": "explore", "description": "Open a page of the live site (fresh copy) and return its text, forms (fields, "
    "method, action) and links. Optionally run a JS snippet in the page first, e.g. to fill and submit a form or "
    "click a button; the page after the snippet is returned.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "e.g. '/' or '/booking/search'"},
        "js": {"type": "string", "description": "optional JS arrow function run in the page, e.g. "
               "\"() => { document.querySelector('#from').value='NYP'; document.forms[0].submit(); }\""}},
        "required": ["path"]}}}

TRY_TOOL = {"type": "function", "function": {
    "name": "try_action", "description": "Smoke-test one action of a draft adapter on a fresh copy of the live site: "
    "loads the full module source, opens start_path, runs the action with params, returns the final page and the "
    "action's result text (or the exception). Use it before submitting.",
    "parameters": {"type": "object", "properties": {
        "code": {"type": "string", "description": "complete adapter module source"},
        "action": {"type": "string"}, "params": {"type": "object"},
        "start_path": {"type": "string", "description": "page to open first, e.g. '/'"}},
        "required": ["code", "action"]}}}

SUBMIT_TOOL = {"type": "function", "function": {
    "name": "submit_adapter", "description": "Submit the complete adapter module with tests for every action. The tests are "
    "run on a fresh copy of the site; failing actions are reported back (or removed at the end of the budget).",
    "parameters": {"type": "object", "properties": {
        "diagnosis": {"type": "string", "description": "What would consume an agent's steps or cause failures on this site, with evidence."},
        "intent": {"type": "string", "description": "What the adapter adds and why it should help."},
        "code": {"type": "string"},
        "tests": {"type": "array", "description": "at least 2 per action, with varied realistic parameters",
                  "items": {"type": "object", "properties": {
                      "action": {"type": "string"}, "params": {"type": "object"},
                      "start_path": {"type": "string", "description": "page to open first, e.g. '/'"}},
                      "required": ["action", "params"]}}},
        "required": ["diagnosis", "intent", "code", "tests"]}}}


def test_failed(out):
    res = out.split("result:\n", 1)[1] if "result:\n" in out else out
    return (res.lstrip().startswith(("ERROR", "EXCEPTION")) or "MODULE FAILED" in out or "STDERR:" in out
            or "unknown action" in out)


def validate(module_name):
    r = subprocess.run([sys.executable, "-c",
                        f"import sys; sys.path.insert(0, {str(HERE)!r}); import adapters; a = adapters.load({module_name!r}); "
                        "assert a.actions and isinstance(a.prompt(), str); print(sorted(a.actions))"],
                       capture_output=True, text=True, timeout=60)
    return r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def action_names(module):
    r = subprocess.run([sys.executable, "-c", f"import sys, json; sys.path.insert(0, {str(HERE)!r}); import adapters; "
                        f"print('ACTIONS=' + json.dumps(sorted(adapters.load({module!r}).actions)))"],
                       capture_output=True, text=True, timeout=60)
    line = [l for l in r.stdout.splitlines() if l.startswith("ACTIONS=")]
    return [a for a in json.loads(line[-1][8:]) if a != "read_page"] if line else []


def run_tests(args, module, actions, tests, min_tests=2):
    """Run the submitted tests; return (failing actions, report)."""
    per = {a: [] for a in actions}
    for t in tests[:4 * max(1, len(actions))]:
        act = t.get("action", "")
        if act not in per:
            continue
        out = probe(args, ["--module", module, "--action", act, "--params", json.dumps(t.get("params") or {}),
                           "--path", t.get("start_path") or "/"])
        per[act].append((json.dumps(t.get("params") or {})[:200], test_failed(out), out[:600]))
    failing, lines = [], []
    for act, res in per.items():
        if len(res) < min_tests:
            failing.append(act)
            lines.append(f"- {act}: only {len(res)} test(s) given; at least {min_tests} required")
        elif any(f for _, f, _ in res):
            failing.append(act)
            lines += [f"- {act} {p}: FAILED\n{o}" for p, f, o in res if f]
    return failing, "\n".join(lines)


DROP_SNIPPET = """

# --- removed by the local validation gate: these actions failed their tests ---
_FAILED = {failed!r}
for _a in _FAILED:
    ADAPTER.actions.pop(_a, None)
_orig_prompt = ADAPTER.prompt
ADAPTER.prompt = lambda: "\\n".join(l for l in _orig_prompt().splitlines()
                                    if not any(l.strip() == a or l.strip().startswith(a + " ") for a in _FAILED))
"""


def probe(args, extra):
    cmd = [sys.executable, str(HERE / "probe.py"), "--site", args.site, "--replica", str(args.try_replica), *extra,
           "--requests"]
    # own process group, so a probe that hangs is killed with its browser instead of crashing the optimizer
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=HERE, start_new_session=True)
    try:
        stdout, stderr = p.communicate(timeout=200)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()
        return "ERROR: the probe did not finish within 200 s (page or action hangs)"
    return (stdout[-7000:] or "") + (("\nSTDERR: " + stderr[-1200:]) if p.returncode else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--experience-text", help="file with an experience block from other websites (brief.py); used verbatim")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tool-calls", type=int, default=30)
    ap.add_argument("--max-tries", type=int, default=8, help="try_action calls")
    ap.add_argument("--min-explore", type=int, default=8, help="explore calls required before a submission is accepted")
    ap.add_argument("--budget", type=float, default=0.6)
    ap.add_argument("--try-replica", type=int, required=True, help="site replica used for the probes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rejects", type=int, default=3, help="test rejections before failing actions are dropped")
    ap.add_argument("--guidance", action="store_true",
                    help="tell the optimizer that prompt() may also carry site guidance for the agent")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    client = make_client(timeout=300, max_retries=2, tag="optimizer")
    out = paths.EPISODES / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(out / "ledger_optimizer.json", args.budget)
    AUTO.mkdir(parents=True, exist_ok=True)
    (AUTO / "__init__.py").touch()

    tools = [EXPLORE_TOOL, TRY_TOOL, SUBMIT_TOOL]
    user = (f"WEBSITE: {args.site} (start page: '/')\n"
            + (f"\n{Path(args.experience_text).read_text().strip()}\n" if args.experience_text else "")
            + f"\n(run nonce {args.seed})\nExplore, then write and submit the adapter.")
    system = SYSTEM_B.replace("{intro}", INTRO).replace("{budget}", str(args.max_tool_calls))
    if args.guidance:
        system += GUIDANCE
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    sub, calls, tries, counts, last_reject, prompt_tokens, gate = None, 0, 0, {}, None, [], []
    forced_turns = 0  # one model turn can hold several tool calls, so bound forced turns, not calls
    while sub is None and forced_turns < 3 and not ledger.exhausted():
        forced = calls >= args.max_tool_calls - 1
        forced_turns += forced
        resp = client.chat.completions.create(
            model=args.model, reasoning_effort=args.effort, messages=msgs, tools=tools,
            tool_choice={"type": "function", "function": {"name": "submit_adapter"}} if forced else "required")
        ledger.add(args.model, resp.usage)
        prompt_tokens.append(resp.usage.prompt_tokens)
        m = resp.choices[0].message
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [tc.model_dump() for tc in m.tool_calls or []]} if m.tool_calls
                    else {"role": "assistant", "content": m.content or ""})
        for tc in m.tool_calls or []:
            calls += 1
            name = tc.function.name
            counts[name] = counts.get(name, 0) + 1
            try:
                a = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                a, name = {}, "bad_arguments"
            if name == "submit_adapter" and counts.get("explore", 0) < args.min_explore and not forced:
                result = (f"NOT ACCEPTED YET: you have explored {counts.get('explore', 0)} pages; explore at least "
                          f"{args.min_explore} (cover the site's other sections: account/trips, info/help, other booking "
                          "steps), verify that each action really changes the page as intended, then resubmit.")
            elif name == "submit_adapter":
                (AUTO / f"{args.tag}.py").write_text(a.get("code", ""))
                ok, msg = validate(f"auto.{args.tag}")
                if ok:
                    acts = action_names(f"auto.{args.tag}")
                    failing, report = run_tests(args, f"auto.{args.tag}", acts, a.get("tests") or [])
                    gate.append({"actions": acts, "failing": failing})
                    if not failing:
                        sub, result = a, "submitted: all tests passed"
                    elif forced or len(gate) >= args.max_rejects:
                        kept = [x for x in acts if x not in failing]
                        if kept:
                            a["code"] = a["code"] + DROP_SNIPPET.format(failed=failing)
                            (AUTO / f"{args.tag}.py").write_text(a["code"])
                            ok2, msg2 = validate(f"auto.{args.tag}")
                            sub = a if ok2 else None
                        result = f"submitted with failing actions removed: {failing}" if sub else "all actions failed"
                        if sub is None:
                            forced_turns = 3  # nothing usable: stop
                    else:
                        result = f"REJECTED by tests (fix or drop these actions, then resubmit):\n{report}"[:6000]
                else:
                    result, last_reject = f"REJECTED: module failed to import; fix and resubmit.\n{msg}", msg[-500:]
            elif name == "explore":
                result = probe(args, ["--explore", "--path", a.get("path") or "/", "--js", a.get("js") or ""])
            elif name == "try_action":
                tries += 1
                if tries > args.max_tries:
                    result = "ERROR: try_action budget used up; submit now."
                else:
                    tmp = f"{args.tag}_try"
                    (AUTO / f"{tmp}.py").write_text(a.get("code", ""))
                    ok, msg = validate(f"auto.{tmp}")
                    result = (probe(args, ["--module", f"auto.{tmp}", "--action", a.get("action", ""),
                                           "--params", json.dumps(a.get("params") or {}), "--path", a.get("start_path") or "/"])
                              if ok else f"MODULE FAILED TO LOAD:\n{msg}")
            else:
                result = "ERROR: unknown or unavailable tool"
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        if args.max_tool_calls - 3 <= calls < args.max_tool_calls - 1 and sub is None:
            msgs.append({"role": "user", "content": "Tool budget nearly used: call submit_adapter soon; it will then be forced."})

    episode = {"site": args.site, "info": "gray", "experience_text": args.experience_text, "optimizer": args.model,
               "effort": args.effort,
               "seed": args.seed, "tag": args.tag, "tool_calls": calls, "tool_counts": counts, "tries": tries,
               "optimizer_usd": ledger.spent, "max_prompt_tokens": max(prompt_tokens or [0]),
               "gate": gate, "guidance": args.guidance}
    if sub:
        episode.update(diagnosis=sub.get("diagnosis", ""), intent=sub.get("intent", ""), code=sub["code"])
    else:
        episode["error"] = "no submission" + (f"; last import error: {last_reject}" if last_reject else "")
        (AUTO / f"{args.tag}.py").unlink(missing_ok=True)
    import sites
    sites.remove_replica(args.site, args.try_replica)
    (out / "episode.json").write_text(json.dumps(episode, indent=2))
    (out / "transcript.json").write_text(json.dumps(msgs, indent=1)[:3_000_000])
    print(json.dumps({k: episode.get(k) for k in ("tag", "tool_counts", "optimizer_usd", "max_prompt_tokens", "error")}))


if __name__ == "__main__":
    main()
