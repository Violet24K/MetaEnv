"""Learn modules for the τ²-bench agent loop from TRAINING tasks (upstream's train split), tested on the test split.

  layer 1  general: how the fixed LLM behaves as a customer-service agent in this loop whatever the domain.
           ONE module, learned from the training conversations of all three domains; nothing domain-specific.
  layer 2  domain priors: ONE module per domain, learned from that domain's training conversations recorded WITH
           layer 1 applied.

The optimizer sees training conversations with their outcome and reference actions, the policy, the tool schemas, the
runner and the domain's tool code. It never sees test tasks, their results, or the evaluator.

    python optimizer.py --layer 1 --runs base_tr1,base_tr2 --out mods/l1
    python optimizer.py --layer 2 --domain retail --runs l1_tr1 --layer1 mods/l1.py --out mods/l2_retail
Output: <out>.py, <out>.json (changes, trials, cost), <out>_transcript.json
Environment: TAU2_OUT (directory of the runs written by runner.py; the trials are written there too) and TAU2_SRC
(the upstream checkout). Runs in the benchmark environment.
"""
import argparse
import collections
import hashlib
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import traceback

from metaenv.llm import make_client

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ["TAU2_OUT"]
UP = os.environ["TAU2_SRC"]
DOMAINS = ("airline", "retail", "telecom")
WRITES = {d: set() for d in DOMAINS}     # state-changing agent tools seen in reference actions
PRICES = (0.10, 0.50)
SESSION = time.strftime("%m%d%H%M%S")
MAX_ADDED = {1: 1500, 2: 3000}     # characters a module may add to the system prompt
DOMAIN_WORDS = (r"\b(airline|flights?|reservations?|passengers?|baggage|cabin|retail|exchange|telecom|roaming|"
                r"sim|apn|mms|refuel(ing)?|ctx\.domain)\b")
READABLE = {"run.py": os.path.join(HERE, "runner.py"),      # the prompts call the runner "run.py"
            "llm_agent.py": os.path.join(UP, "src/tau2/agent/llm_agent.py"),
            "orchestrator.py": os.path.join(UP, "src/tau2/orchestrator/orchestrator.py"),
            "user_simulator.py": os.path.join(UP, "src/tau2/user/user_simulator.py")}
for _d in DOMAINS:
    for _f in ("tools.py", "data_model.py", "user_tools.py"):
        _p = os.path.join(UP, f"src/tau2/domains/{_d}/{_f}")
        if os.path.exists(_p):
            READABLE[f"{_d}/{_f}"] = _p

COMMON = """You improve a fixed AI customer-service agent by writing ONE Python module that hooks into its loop. The LLM
inside the agent is fixed; the tools, the tasks, the simulated user and the scoring are not modified.

The system (run.py: MetaEnvAgent on upstream's llm_agent.py): the agent gets a system prompt (a short instruction and the
domain's policy) and the domain's tools. A simulated user (another LLM with a script: who they are, what they want,
what they reveal only when asked) talks to it. Each turn the agent either sends one text message to the user or makes
tool calls; tool results come back; this repeats until the user ends the conversation, the agent transfers to a
human, or a step limit. Scoring is 0 or 1 from the final state: the database must end exactly as it would after the
reference actions (nothing missing, nothing extra, exact arguments), and depending on the task some facts must have
been told to the user, some assertions about the conversation or about the user's device must hold.

You are given the agent's conversations on TRAINING tasks (every message, tool call and result; the outcome and what
failed; the reference actions; the user's script). The module will be used on OTHER tasks, so nothing in it may
depend on a particular task, customer, id or value.

Module format: a Python file defining any of these functions (all optional; standard library only):

    def system_prompt(text: str, ctx) -> str
        The full system prompt (instruction + policy). May add at most {max_added} characters; must keep the policy.
    def tool_description(name: str, description: str, ctx) -> str
        The description of a tool as the LLM sees it. Names and parameters cannot be changed.
    def on_user(text: str, ctx) -> str
        The user's message as the agent sees it (e.g. with a note appended). The user's words must be kept.
    def after_tool(name: str, arguments: dict, result: str, ctx) -> str
        A tool result as the agent sees it (e.g. an error explained, a note appended). The result must be kept.
    def before_send(message: dict, ctx) -> None | {{"retry": text}}
        message = {{"content": str | None, "tool_calls": [{{"name", "arguments"}}]}}: what the LLM wants to do this
        turn. Returning {{"retry": text}} discards it and asks the LLM again with `text` as a note (at most 2 retries
        per turn; each costs one more LLM call; if the hook returns the same note again, the LLM's second answer
        is sent). The module can never write a message or a tool call itself. The LLM often repeats its draft after
        a vague note; a note that states the specific fact it overlooked changes more.
    def format_message(text: str, ctx) -> str
        The agent's text message as the user receives it. May only unwrap or delete (a result containing a word that
        is not in the original is dropped).

ctx: ctx.domain ("airline" | "retail" | "telecom"), ctx.policy, ctx.tools ({{name: {{"description", "parameters"}}}}),
ctx.messages (what the agent has seen so far: dicts with role "user" | "assistant" | "tool", content, tool_calls, and
for tool results name), ctx.turn, ctx.memory (dict for this conversation). A hook that raises is skipped.

Tools you have: episodes (table), show_episode, python (analysis over all training conversations), policy,
tool_schemas, read_source, test_module (offline replay of the recorded conversations through your hooks), trial
(runs the agent WITH your module live on a fixed sample of training tasks and compares with the same tasks before),
submit. You have {budget} tool calls and {trials} trials; use at least {min_calls} calls before submitting.

{layer}

Rules.
- Measure first with the python tool over ALL training conversations; compare failed with successful ones. Tie every
  finding to the outcome: something frequent that is equally frequent in successful conversations is not a cause.
- Then read several failed conversations in full, next to their reference actions and the policy text at that point.
- Build mechanisms and state facts. General advice ("be careful", "verify", "keep a checklist", "follow the policy")
  does not help: the system prompt already holds 7,000-23,000 characters of policy, and more text there is the
  weakest lever. A module that only appends text to the system prompt has been tried and did not beat the reference.
- The strong levers act at the moment of a decision: before_send asking the LLM to reconsider ONE specific kind of
  action (for example an action that ends or hands off the conversation, or one that changes state) with a note
  that is computed from ctx.messages (what is still open, what was confirmed, what a tool returned); after_tool
  adding to a result the fact the agent needs next; format_message / on_user repairing what is lost in transport.
- Use your trials on different mechanisms (one mechanism per trial, or a module and the same module with one hook
  removed), so that you know what each hook does; then submit the best supported combination.
- The offline replay cannot tell you how the LLM reacts to a changed prompt or to a retry note: a module that changes
  what the LLM sees changes what it writes. Only `trial` shows that. Results on single tasks vary between runs (the
  user is an LLM): look at totals, and at conversations in the trial (they are added to the episode table).
- A before_send retry that fires on most turns doubles the cost and usually harms; make conditions specific.
- A retry that fires and leaves the action unchanged, or a hook that almost never fires, does nothing: check in the
  trial report how often each retry fired and how often the LLM changed its action, and read those conversations.
- submit is accepted only for code that has been run in a trial without hook errors: keep your last trial for the
  exact code you intend to submit. If you run out of tool calls, the trialed module with the best result is taken.
  If no variant beats the reference in trials, submit the trialed module with the fewest changes and say so in
  `changes`."""

LAYER1 = """YOUR LAYER: the GENERAL capabilities and constraints of this LLM as an agent in this loop, whatever the domain. The
training conversations come from three domains; find what holds across them. Audit:
  1. Protocol: what does the LLM write that the loop or the user does not get as intended (message form, several
     tool calls, a message where a tool call was needed, tool errors)? What does the system do then?
  2. State-changing actions: when does the agent change the database relative to what the user asked and confirmed,
     and relative to all the user's requests (too early, twice, with something left out, never)?
  3. Termination: how do failed conversations end; is something the user asked for still open at the end?
  4. Information: what did the agent need that was in the tool results or the user's words and did not use?
The module must not contain anything about a particular domain: no domain names, no domain rules, no literal tool
names, and it must not branch on ctx.domain. It may classify tools generically at run time from ctx.tools (their
descriptions and parameters), e.g. which tool hands the conversation off, which tools change state. It has to hold for a domain it has never seen. Domain-specific findings belong to
a second layer that is built later (note them in `changes` as out of scope)."""

LAYER2 = """YOUR LAYER: priors for ONE domain: {domain}. A general module (layer 1) is ALREADY applied; its code is below and the
training conversations were recorded with it. Do not repeat or undo it, and do NOT copy its hooks into your module:
both modules are loaded together (its hooks run first; when both ask for a retry at the same decision the LLM gets
both notes in one retry). Here domain content is wanted, as long as it does not depend on a particular task. Audit the {domain} training conversations:
  1. Policy: which rules of the policy does the agent break or over-apply in failed conversations (compare the
     agent's state-changing calls with the reference actions: missing, extra, different arguments)? Which rules are
     stated in the policy in a way the agent misreads, and which are implied but not stated?
  2. Procedures: which sequences of steps does this domain need that the agent shortens, reorders or abandons?
  3. Tools: what do the tool descriptions or results omit that the tool code shows (argument formats, defaults, what
     a call changes, what an error means)?
  4. The user: what does the user in this domain typically hold back or ask for that the agent mishandles?"""

TOOLS = [
    {"name": "episodes", "description": "Table of training conversations: id, domain, task, run, outcome, what failed, "
     "messages, ending.", "parameters": {"type": "object", "properties": {
         "only_failed": {"type": "boolean"}, "domain": {"type": "string"}, "run": {"type": "string"}}}},
    {"name": "show_episode", "description": "One conversation in full: the user's script, every message, tool call and "
     "result, the outcome with what failed, the reference actions.",
     "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "first": {"type": "integer"},
                                                     "last": {"type": "integer"}}, "required": ["id"]}},
    {"name": "python", "description": "Run Python code. EPISODES is the list of training conversations: dicts with id, "
     "domain, task, run, success, breakdown (reward component -> 0/1), failed (list of strings: what failed), "
     "termination, script (the user's instructions), reference (list of {requestor, name, arguments}: the reference "
     "actions; requestor 'user' = done on the user's device), agent_writes_matched (per reference action: bool), missing_writes (reference state changes "
     "not made, with exact arguments; on the user's device or by the agent), extra_writes (state changes the agent "
     "made that are not in the reference), retries (module retries: turn, note, draft, final, changed), "
     "messages (list of dicts: role 'assistant' | 'user' | 'tool', content, tool_calls [{name, arguments, "
     "requestor}], and for tool results name, error (bool), requestor). Print what you need.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "policy", "description": "The policy text of a domain (as in the agent's system prompt).",
     "parameters": {"type": "object", "properties": {"domain": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}}, "required": ["domain"]}},
    {"name": "tool_schemas", "description": "The tools of a domain as the LLM sees them (name, description, parameters).",
     "parameters": {"type": "object", "properties": {"domain": {"type": "string"}}, "required": ["domain"]}},
    {"name": "read_source", "description": "Lines of a source file. Files: " + ", ".join(sorted(READABLE)) + ".",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}, "grep": {"type": "string"}},
                    "required": ["path"]}},
    {"name": "test_module", "description": "Load the module and replay the recorded training conversations through its "
     "hooks: exceptions, system prompt growth, how many user messages / tool results it changes, on how many "
     "recorded agent turns before_send would have asked for a retry (split by successful and failed conversations), "
     "what format_message does. Does not call the LLM.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "trial", "description": "Run the agent with this module live on the fixed sample of training tasks and "
     "compare with the reference runs on the same tasks (pass counts per domain, tasks that changed, retries, "
     "messages per conversation, hook errors). The conversations are added to the episode table under a new run name.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "submit", "description": "Submit the final module (must be code that was run in a trial).",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "changes": {
         "type": "array", "items": {"type": "object", "properties": {
             "change": {"type": "string"}, "evidence": {"type": "string"}}}}},
         "required": ["code", "changes"]}},
]
TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def episodes_of(run, domain, start=0):
    p = os.path.join(OUT, run, domain, "results.json")
    if not os.path.exists(p):
        return []
    r = json.load(open(p))
    tasks = {str(t["id"]): t for t in r["tasks"]}
    eps, ev = [], collections.defaultdict(list)
    pe = os.path.join(OUT, run, domain, "events.jsonl")
    for line in open(pe) if os.path.exists(pe) else []:
        x = json.loads(line)
        ev[str(x["task"])].append({k: x.get(k) for k in ("turn", "note", "draft", "final", "changed")})
    for s in r["simulations"]:
        t = tasks.get(str(s["task_id"]), {})
        ri = s.get("reward_info") or {}
        if ri.get("reward") is None:
            continue
        ec = t.get("evaluation_criteria") or {}
        failed = []
        bd = ri.get("reward_breakdown") or {}
        if bd.get("DB") == 0:
            failed.append("database state differs from the reference")
        for a in ri.get("env_assertions") or []:
            if not a.get("met"):
                e = a["env_assertion"]
                failed.append(f"assertion not met: {e.get('func_name')} {json.dumps(e.get('arguments'))}")
        for c in ri.get("communicate_checks") or []:
            if not c.get("met"):
                failed.append(f"not told to the user: {c.get('info')!r}")
        for c in ri.get("nl_assertions") or []:
            if not c.get("met"):
                failed.append(f"assertion judged false: {c.get('nl_assertion')!r} ({str(c.get('justification'))[:200]})")
        msgs, names = [], {}
        for m in s.get("messages") or []:
            calls = [{"name": c["name"], "arguments": c["arguments"], "requestor": c.get("requestor")} for c in m.get("tool_calls") or []]
            for c in m.get("tool_calls") or []:
                names[c["id"]] = c["name"]
            d = {"role": m["role"], "content": m.get("content"), "tool_calls": calls}
            if m["role"] == "tool":
                d.update(name=names.get(m.get("id")), error=bool(m.get("error")), requestor=m.get("requestor"))
            msgs.append(d)
        ins = (t.get("user_scenario") or {}).get("instructions")
        checks = ri.get("action_checks") or []
        ref_w = [c["action"] for c in checks if c.get("tool_type") == "write" and c["action"].get("requestor") == "assistant"]
        WRITES[domain].update(a["name"] for a in ref_w)
        missing = [{"name": c["action"]["name"], "arguments": c["action"]["arguments"]} for c in checks
                   if c.get("tool_type") == "write" and not c.get("action_match")]
        ref_keys = {(a["name"], json.dumps(a["arguments"], sort_keys=True)) for a in ref_w}
        agent_w = [c for m in msgs if m["role"] == "assistant" for c in m["tool_calls"]]
        eps.append({"id": start + len(eps), "domain": domain, "task": str(s["task_id"]), "run": run,
                    "success": ri["reward"] >= 1, "breakdown": bd, "failed": failed if ri["reward"] < 1 else [],
                    "termination": ("agent handed off to a human" if any(c["name"].startswith("transfer") for m in msgs if m["role"] == "assistant" for c in m["tool_calls"])
                                    else "user ended the conversation" if s.get("termination_reason") == "user_stop" else str(s.get("termination_reason"))),
                    "script": ins,
                    "reference": [{"requestor": a.get("requestor"), "name": a["name"], "arguments": a["arguments"]} for a in ec.get("actions") or []],
                    "agent_writes_matched": [bool(c.get("action_match")) for c in ri.get("action_checks") or []],
                    "missing_writes": missing, "_agent_calls": agent_w, "_ref_keys": ref_keys,
                    "retries": ev.get(str(s["task_id"]), []), "messages": msgs, "policy": s.get("policy") or ""})
    for e in eps:        # extra writes: state-changing calls of the agent that are not in the reference
        e["extra_writes"] = [{"name": c["name"], "arguments": c["arguments"]} for c in e.pop("_agent_calls")
                             if c["name"] in WRITES[domain] and (c["name"], json.dumps(c["arguments"], sort_keys=True)) not in e["_ref_keys"]]
        e.pop("_ref_keys")
    return eps


def t_episodes(a, eps):
    rows = [e for e in eps if (not a.get("only_failed") or not e["success"]) and (not a.get("domain") or e["domain"] == a["domain"])
            and (not a.get("run") or e["run"] == a["run"])]
    c = collections.Counter((e["run"], e["domain"], e["success"]) for e in rows)
    head = "; ".join(f"{r} {d}: {c[(r, d, True)]}/{c[(r, d, True)] + c[(r, d, False)]}" for r, d in sorted({(e['run'], e['domain']) for e in rows}))
    return (f"{len(rows)} conversations. passed: {head}\n" + "\n".join(
        f"{e['id']:4d} {e['domain']:8s} {e['task'][:38]:38s} {e['run']:12s} {'ok  ' if e['success'] else 'FAIL'} {len(e['messages']):3d} msgs "
        f"{str(e['termination'])[:27]:27s} {'; '.join(e['failed'])[:110]}" for e in rows))[:18000]


def t_show_episode(a, eps):
    if not isinstance(a.get("id"), int) or not 0 <= a["id"] < len(eps):
        return "no such id"
    e = eps[a["id"]]
    n = len(e["messages"])
    first, last = max(1, int(a.get("first") or 1)), min(n, int(a.get("last") or n))
    L = [f"{e['domain']} task {e['task']} (run {e['run']}): {'PASSED' if e['success'] else 'FAILED: ' + '; '.join(e['failed'])}; "
         f"ended by {e['termination']}; {n} messages, showing {first}-{last}",
         "USER'S SCRIPT: " + json.dumps(e["script"], ensure_ascii=False)[:2500],
         "REFERENCE ACTIONS: " + json.dumps(e["reference"], ensure_ascii=False)[:2500],
         "REFERENCE WRITES THE AGENT DID NOT MAKE: " + json.dumps(e["missing_writes"], ensure_ascii=False)[:1200],
         "AGENT WRITES NOT IN THE REFERENCE: " + json.dumps(e["extra_writes"], ensure_ascii=False)[:1200]]
    for x in e["retries"]:
        L.append(f"RETRY at agent turn {x['turn']}: note {x['note'][:160]!r}; draft {json.dumps(x['draft'], ensure_ascii=False)[:200]} -> "
                 f"{'CHANGED to ' + json.dumps(x['final'], ensure_ascii=False)[:200] if x['changed'] else 'the LLM repeated its draft'}")
    for i in range(first - 1, last):
        m = e["messages"][i]
        if m["role"] == "tool":
            L.append(f"{i + 1} TOOL RESULT {m.get('name')}{' ERROR' if m.get('error') else ''} (for {m.get('requestor')}): {str(m['content'])[:700]}")
        else:
            calls = "".join(f"\n     CALL {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)[:500]})" for c in m["tool_calls"])
            L.append(f"{i + 1} {m['role'].upper()}: {str(m['content'] or '')[:1200]}{calls}")
    return "\n".join(L)[:20000]


def t_python(a, pkl):
    pre = f"import pickle, collections, re, json\nEPISODES = pickle.load(open({pkl!r}, 'rb'))\n"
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


def t_lines(text, a, name):
    lines = text.splitlines()
    if a.get("grep"):
        try:
            pat = re.compile(a["grep"])
        except re.error as e:
            return f"bad regex: {e}"
        return "\n".join(f"{i}: {l[:220]}" for i, l in enumerate(lines, 1) if pat.search(l))[:9000] or "no match"
    s = max(1, int(a.get("start") or 1))
    e = min(len(lines), int(a.get("end") or s + 249), s + 399)
    return f"{name} lines {s}-{e} of {len(lines)}\n" + "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


def schemas(domain, cache={}):
    if domain not in cache:
        code = ("import json,sys\nfrom tau2.runner import build_environment\n"
                f"e=build_environment({domain!r})\nprint(json.dumps([t.openai_schema['function'] for t in e.get_tools()]))")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        cache[domain] = json.loads(r.stdout.strip().splitlines()[-1])
    return cache[domain]


class FakeCtx:
    def __init__(self, ep, tools):
        self.domain, self.policy, self.tools = ep["domain"], ep["policy"], tools
        self.messages, self.turn, self.memory = [], 0, {}


def check_static(code, layer):
    try:
        compile(code, "module", "exec")
    except SyntaxError:
        return "MODULE FAILED TO COMPILE:\n" + traceback.format_exc()[-800:]
    bad = [m for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.M) if m.split(".")[0] not in sys.stdlib_module_names]
    if bad:
        return f"only the standard library may be imported; found {bad}"
    if layer == 1 and (hit := re.findall(DOMAIN_WORDS, code, re.I)):
        return f"layer 1 must not be domain-specific; the code mentions {sorted({h[0].lower() if isinstance(h, tuple) else h.lower() for h in hit})}"
    return None


def t_test_module(code, eps, layer, base_mods=()):
    err = check_static(code, layer)
    if err:
        return False, err
    try:
        mod = {"__name__": "tau2_module"}
        exec(code, mod)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
        return False, "MODULE FAILED TO LOAD:\n" + traceback.format_exc()[-1500:]
    names = ("system_prompt", "tool_description", "on_user", "after_tool", "before_send", "format_message")
    hooks = [h for h in names if callable(mod.get(h))]
    if not hooks:
        return False, "the module defines none of the hooks"
    errs, c, ex, grow = [], collections.Counter(), collections.defaultdict(list), 0
    for ep in eps:
        tools = {s["name"]: {"description": s["description"], "parameters": s["parameters"]} for s in schemas(ep["domain"])}
        ctx = FakeCtx(ep, tools)
        tag = "ok" if ep["success"] else "fail"
        try:
            if "system_prompt" in hooks and ep["policy"]:
                base = "<instructions>\n...\n</instructions>\n<policy>\n" + ep["policy"] + "\n</policy>"
                p = mod["system_prompt"](base, ctx)
                if not isinstance(p, str) or ep["policy"][:2000] not in p:
                    errs.append("system_prompt must return the prompt with the policy kept")
                else:
                    grow = max(grow, len(p) - len(base))
            if "tool_description" in hooks:
                for n, t in tools.items():
                    d = mod["tool_description"](n, t["description"], ctx)
                    c["tool_desc_changed"] += isinstance(d, str) and d != t["description"]
            calls = []
            for m in ep["messages"][1:]:
                if m["role"] == "user" and isinstance(m["content"], str):
                    v = m["content"]
                    if "on_user" in hooks:
                        v = mod["on_user"](m["content"], ctx)
                        v = v if isinstance(v, str) and v.strip() else m["content"]
                        c["user_changed_" + tag] += v != m["content"]
                        if v != m["content"] and len(ex["on_user"]) < 2:
                            ex["on_user"].append(v[-300:])
                        if m["content"][:200] not in v:
                            errs.append("on_user must keep the user's words")
                    ctx.messages.append({"role": "user", "content": v, "tool_calls": None})
                elif m["role"] == "tool":
                    if m.get("requestor") == "user":
                        continue
                    name, args = calls.pop(0) if calls else (m.get("name"), {})
                    v = str(m["content"])
                    if "after_tool" in hooks:
                        r = mod["after_tool"](name, args, v, ctx)
                        if isinstance(r, str) and r.strip() and r != v:
                            c["tool_changed_" + tag] += 1
                            if len(ex["after_tool"]) < 3:
                                ex["after_tool"].append(f"{name}: ...{r[-300:]!r}")
                            v = r
                    ctx.messages.append({"role": "tool", "content": v, "tool_calls": None, "name": name})
                elif m["role"] == "assistant":
                    ctx.turn += 1
                    view = {"content": m["content"], "tool_calls": [{"name": x["name"], "arguments": x["arguments"]} for x in m["tool_calls"]]}
                    c["turns_" + tag] += 1
                    if "before_send" in hooks:
                        r = mod["before_send"](json.loads(json.dumps(view)), ctx)
                        if isinstance(r, dict) and r.get("retry"):
                            c["retry_" + tag] += 1
                            if len(ex["retry"]) < 4:
                                ex["retry"].append(f"[{ep['domain']} ep {ep['id']} {tag}] {json.dumps(view)[:160]} -> note {str(r['retry'])[:200]!r}")
                    if "format_message" in hooks and m["content"] and not m["tool_calls"]:
                        r = mod["format_message"](m["content"], ctx)
                        if isinstance(r, str) and r != m["content"]:
                            c["formatted"] += 1
                            if len(ex["format"]) < 2:
                                ex["format"].append(f"{m['content'][:120]!r} -> {r[:120]!r}")
                    calls = [(x["name"], x["arguments"]) for x in m["tool_calls"]]
                    ctx.messages.append({"role": "assistant", **view})
        except Exception:  # pylint: disable=broad-exception-caught
            errs.append(f"episode {ep['id']}: " + traceback.format_exc()[-500:])
    if grow > MAX_ADDED[layer]:
        errs.append(f"system_prompt adds {grow} characters; the limit is {MAX_ADDED[layer]}.")
    rep = [f"hooks: {hooks}; replayed {len(eps)} conversations; system prompt +{grow} chars; tool descriptions changed: {c['tool_desc_changed']}",
           f"agent turns: {c['turns_ok']} in passed conversations, {c['turns_fail']} in failed ones",
           f"before_send would retry: {c['retry_ok']} turns in passed, {c['retry_fail']} in failed conversations",
           f"on_user changed {c['user_changed_ok']} / {c['user_changed_fail']} messages (passed / failed); after_tool changed "
           f"{c['tool_changed_ok']} / {c['tool_changed_fail']} results; format_message changed {c['formatted']} messages"]
    for k, v in ex.items():
        rep += [f"  example ({k}): {x}" for x in v]
    if errs:
        rep.append(f"{len(errs)} ERRORS, first ones:\n" + "\n".join(errs[:4]))
    return not errs, "\n".join(rep)


def sample_tasks(eps, domains, seed=0, n_fail=8, n_ok=6):
    """Per domain: tasks failed in some reference run, and tasks passed in all (fixed for the session)."""
    rnd, out = random.Random(seed), {}
    for d in domains:
        by = collections.defaultdict(list)
        for e in eps:
            if e["domain"] == d:
                by[e["task"]].append(e["success"])
        fail = sorted(t for t, v in by.items() if not all(v))
        ok = sorted(t for t, v in by.items() if all(v))
        rnd.shuffle(fail)
        rnd.shuffle(ok)
        out[d] = {t: sum(by[t]) / len(by[t]) for t in fail[:n_fail] + ok[:n_ok]}
    return out


def t_trial(code, eps, layer, sample, name, k, layer1, pkl, args):
    ok, rep = t_test_module(code, [e for e in eps if not e["run"].startswith("trial")], layer)
    if not ok:
        return None, "NOT RUN, the offline replay failed:\n" + rep
    tag = f"opt_{name}_{SESSION}_t{k}"   # unique per session: run.py resumes an existing directory
    path = os.path.join(OUT, tag + ".py")
    open(path, "w").write(code)
    mods = ",".join([m for m in (layer1,) if m] + [path])
    sample = {d: ts for d, ts in sample.items() if ts}      # a domain without sampled tasks is not run (an empty id list would mean all tasks)
    for d, ts in sample.items():
        json.dump(list(ts), open(os.path.join(OUT, f"{tag}_{d}.tasks.json"), "w"))
    procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "runner.py"), tag, d, "--split", "train", "--tasks",
                               "@" + os.path.join(OUT, f"{tag}_{d}.tasks.json"),
                               "--module", mods, "--concurrency", str(args.trial_concurrency), "--seed", str(args.trial_seed + k),
                               *json.loads(args.runner_args)],
                              stdout=open(os.path.join(OUT, f"{tag}_{d}.log"), "w"), stderr=subprocess.STDOUT) for d, ts in sample.items()]
    for p in procs:
        p.wait()
    L, usd, herr, tot = [f"trial {k} (run name 'trial{k}'):"], 0.0, 0, [0, 0, 0.0]
    for d, ts in sample.items():
        rows = [json.loads(l) for l in open(os.path.join(OUT, tag, d, "rows.jsonl"))] if os.path.exists(os.path.join(OUT, tag, d, "rows.jsonl")) else []
        rows = [r for r in rows if r["reward"] is not None]
        new = episodes_of(tag, d, start=len(eps))
        for e in new:
            e["run"] = f"trial{k}"
        eps.extend(new)
        got = {r["task"]: r["reward"] >= 1 for r in rows}
        ref = sum(ts[t] for t in got)
        up = [t for t in got if got[t] and ts[t] < 0.5]
        down = [t for t in got if not got[t] and ts[t] > 0.5]
        rt = [x for e in new for x in e["retries"]]
        usd += sum(r["agent_usd"] + r["user_usd"] for r in rows)
        herr += sum(r["n_hook_errors"] for r in rows)
        tot = [tot[0] + sum(got.values()), tot[1] + len(got), tot[2] + ref]
        L.append(f"  {d}: passed {sum(got.values())}/{len(got)} (reference runs on the same tasks: {ref:.1f}); newly passed {up[:8]}; newly failed {down[:8]}; "
                 f"retries {len(rt)} (the LLM changed its action in {sum(bool(x['changed']) for x in rt)}), messages per conversation {sum(r['messages'] for r in rows) / max(1, len(rows)):.1f}, "
                 f"formatted {sum(r.get('formatted', 0) for r in rows)}, hook errors {sum(r['n_hook_errors'] for r in rows)}")
    L.append(f"  total: {tot[0]}/{tot[1]} against {tot[2]:.1f} in the reference runs. The sample over-represents failed tasks, so some gain "
             "is expected from chance alone (regression to the mean); a loss is a real warning.")
    pickle.dump(eps, open(pkl, "wb"))
    return {"code": code, "hash": hashlib.md5(code.encode()).hexdigest(), "passed": tot[0], "n": tot[1], "reference": tot[2], "hook_errors": herr, "usd": usd}, "\n".join(L)


def propose(args):
    domains = (args.domain,) if args.layer == 2 else tuple(args.domains.split(","))
    name = os.path.basename(args.out)
    eps = []
    for run in args.runs.split(","):
        for d in domains:
            eps += episodes_of(run, d, start=len(eps))
    assert eps, "no training conversations found"
    pkl = args.out + "_episodes.pkl"
    pickle.dump(eps, open(pkl, "wb"))
    sample = sample_tasks(eps, domains, n_fail=args.n_fail, n_ok=args.n_ok)
    system = COMMON.format(max_added=MAX_ADDED[args.layer], budget=args.max_tool_calls, min_calls=args.min_tool_calls, trials=args.trials,
                           layer=LAYER1 if args.layer == 1 else LAYER2.format(domain=args.domain))
    c = collections.Counter((e["domain"], e["success"]) for e in eps)
    user = (f"{len(eps)} training conversations, runs {args.runs}: " + ", ".join(f"{d} {c[(d, True)]}/{c[(d, True)] + c[(d, False)]} passed" for d in domains)
            + f".\nTrial sample: {sum(len(v) for v in sample.values())} training tasks.\n")
    if args.layer == 2:
        user += "\nGENERAL-LAYER MODULE ALREADY APPLIED (do not repeat):\n```python\n" + open(args.layer1).read() + "\n```\n"
    user += "\nAnalyse, then write, test, trial and submit the module."
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = make_client(timeout=900, max_retries=3, tag="tau2-opt")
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
            try:
                if fn == "episodes":
                    result = t_episodes(a, eps)
                elif fn == "show_episode":
                    result = t_show_episode(a, eps)
                elif fn == "python":
                    result = t_python(a, pkl)
                elif fn == "policy":
                    d = a.get("domain")
                    pol = next((e["policy"] for e in eps if e["domain"] == d and e["policy"]), None)
                    result = t_lines(pol, a, f"{d} policy") if pol else f"no policy for {d!r} (domains here: {domains})"
                elif fn == "tool_schemas":
                    result = json.dumps(schemas(a.get("domain")), indent=0)[:14000] if a.get("domain") in domains else f"domains here: {domains}"
                elif fn == "read_source":
                    p = READABLE.get(a.get("path", ""))
                    ok_dom = args.layer == 1 or "/" not in a.get("path", "") or a["path"].startswith(args.domain + "/")
                    result = t_lines(open(p).read(), a, a["path"]) if p and ok_dom else "not available: " + ", ".join(sorted(READABLE))
                elif fn == "test_module":
                    result = t_test_module(a.get("code", ""), [e for e in eps if not e["run"].startswith("trial")], args.layer)[1]
                elif fn == "trial":
                    if len(trials) >= args.trials:
                        result = f"no trials left ({args.trials} used)"
                    else:
                        t, result = t_trial(a.get("code", ""), eps, args.layer, sample, name, len(trials) + 1, args.layer1, pkl, args)
                        if t:
                            trials.append(t)
                            usd += t["usd"]
                elif fn == "submit":
                    h = hashlib.md5(a.get("code", "").encode()).hexdigest()
                    t = next((x for x in trials if x["hash"] == h), None)
                    if calls < args.min_tool_calls and not forced:
                        result = f"NOT ACCEPTED YET: only {calls} tool calls used; use at least {args.min_tool_calls}."
                    elif (t is None or t["hook_errors"]) and not forced and calls < args.max_tool_calls - 3:
                        result = ("NOT ACCEPTED: this exact code has not been run in a trial without hook errors. Submit the exact code of "
                                  "one of your trials" + (" or trial this code first." if len(trials) < args.trials else "."))
                    elif t is None or t["hook_errors"]:
                        good = [x for x in trials if not x["hook_errors"]]
                        if good:
                            best = max(good, key=lambda x: x["passed"] - x["reference"])
                            sub = {"code": best["code"], "changes": [{"change": "FALLBACK: the submitted code was not trialed; the best trialed module was taken.",
                                                                      "evidence": f"trial {best['passed']}/{best['n']} vs {best['reference']:.1f}"}] + (a.get("changes") or [])}
                            result = "accepted (best trialed module taken)"
                        else:
                            result = "NOT ACCEPTED: no trial without hook errors."
                    else:
                        ok, rep = t_test_module(a.get("code", ""), [e for e in eps if not e["run"].startswith("trial")], args.layer)
                        if ok:
                            sub, result = a, "accepted"
                        else:
                            result = "REJECTED by the offline replay:\n" + rep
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
    json.dump({"changes": sub.get("changes"), "calls": calls, "tools": dict(counts), "usd": usd, "trials": [{k: v for k, v in t.items() if k != "code"} for t in trials],
               "sample": sample, "model": args.model, "effort": args.effort, "runs": args.runs, "layer": args.layer,
               "domain": args.domain}, open(args.out + ".json", "w"), indent=1)
    print(f"wrote {args.out}.py: {len(sub['code'].splitlines())} lines, {calls} tool calls, ${usd:.2f}; trials {[(t['passed'], t['n'], round(t['reference'], 1)) for t in trials]}")
    for ch in sub.get("changes") or []:
        print("  -", ch.get("change"), "|", str(ch.get("evidence"))[:240])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True, choices=[1, 2])
    ap.add_argument("--domain", default="", choices=["", *DOMAINS])
    ap.add_argument("--domains", default=",".join(DOMAINS), help="layer 1: the domains whose training runs are pooled")
    ap.add_argument("--runs", required=True, help="comma-separated run tags (training split)")
    ap.add_argument("--layer1", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tool-calls", type=int, default=60)
    ap.add_argument("--min-tool-calls", type=int, default=20)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--n-fail", type=int, default=8)
    ap.add_argument("--n-ok", type=int, default=6)
    ap.add_argument("--trial-concurrency", type=int, default=10)
    ap.add_argument("--trial-seed", type=int, default=400, help="trial k runs with seed <this> + k")
    ap.add_argument("--runner-args", default="[]", help="JSON list of further runner.py arguments for the trials "
                    "(agent / user / judge models and efforts, step limits)")
    args = ap.parse_args()
    assert args.layer == 1 or (args.domain and args.layer1), "layer 2 needs --domain and --layer1"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    propose(args)


if __name__ == "__main__":
    main()
