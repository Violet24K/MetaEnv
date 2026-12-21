"""τ²-bench text tasks (airline / retail / telecom) with module hooks on the agent loop.

    python runner.py <tag> <domain> --split train|test [--tasks id1,id2 | @ids.json] [--num N] [--module a.py,b.py] [--seed 300]
Output: $TAU2_OUT/<tag>/<domain>/results.json (upstream format), rows.jsonl (one line per task), extra.jsonl,
events.jsonl (one line per retry asked by a module). Runs in the benchmark environment (the `tau2` package installed).

The agent is upstream's LLMAgent (same instruction, policy, tools, one message or tool call per turn). Without a
module it is the upstream agent. The tools, the tasks, the user simulator and the evaluation are not touched.

Module hooks (all optional; ctx.domain is "airline" | "retail" | "telecom"):
    system_prompt(text, ctx) -> str                       # the full system prompt (instruction + policy)
    tool_description(name, description, ctx) -> str       # description shown to the LLM; name and parameters are fixed
    on_user(text, ctx) -> str                             # the user's message as the agent sees it
    after_tool(name, arguments, result, ctx) -> str       # a tool result as the agent sees it
    before_send(message, ctx) -> None | {"retry": text}   # message = {"content": str|None, "tool_calls": [{"name","arguments"}]}
                                                          # retry: the LLM is asked again with `text` as a note (at most 2 per turn)
    format_message(text, ctx) -> str                      # the agent's text message as the user gets it; may only unwrap or
                                                          # delete: a result with a word that is not in the original is dropped
ctx: domain, policy, tools ({name: {"description", "parameters"}}), messages (list of {"role", "content",
"tool_calls"}; what the agent has seen), turn, memory (dict, per conversation).
A hook cannot write the agent's message or tool call: every action sent is the LLM's. A retry with the same note is
asked once: the LLM's answer to it is sent. Retries are logged in events.jsonl (draft, note, final, changed).
"""
import re
import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from metaenv.llm import log_usage

OUT = Path(os.environ["TAU2_OUT"])           # where runs are written; set by the pipeline to <run directory>/out
MODEL = "gpt-6-luna"                         # default model; called directly through the OpenAI Responses API (direct_completion)
PRICES = tuple(float(x) for x in os.environ.get("METAENV_PRICES", "0.10,0.50").split(","))                         # $ per 1M tokens, gpt-6-luna
STATE = {"domain": None, "mods": [], "extra": None, "lock": threading.Lock(), "direct": {MODEL}}


def direct_completion(original):
    """Replacement for litellm.completion inside tau2.utils.llm_utils: the agent, user-simulator and communicate-judge
    models (STATE["direct"]; gpt-6-luna in the paper) go straight to the OpenAI Responses API with the requested
    reasoning effort (LiteLLM drops reasoning_effort for this model name). Other models (the upstream
    natural-language-assertion judge) keep upstream's route. Reasoning items are not carried between turns.
    Token usage of every call is appended to $METAENV_USAGE_LOG."""
    import litellm
    from openai import OpenAI
    client = OpenAI(max_retries=6, timeout=300)

    def completion(model, messages, tools=None, tool_choice=None, **kw):
        name = model.split("/")[-1]

        def upstream():
            r = original(model=model, messages=messages, tools=tools, tool_choice=tool_choice, **kw)
            u = getattr(r, "usage", None)
            if u is not None:
                log_usage(name, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0, "tau2-upstream-route")
            return r

        if name not in STATE["direct"]:
            return upstream()
        effort = kw.get("reasoning_effort")
        assert effort, "reasoning_effort must be given for " + name
        items = []
        for m in messages:
            role, content = m["role"], m.get("content")
            if role == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": str(content)})
                continue
            if content:
                items.append({"role": role, "content": content})
            for tc in m.get("tool_calls") or []:
                f = tc["function"]
                items.append({"type": "function_call", "call_id": tc["id"], "name": f["name"],
                              "arguments": f["arguments"] if isinstance(f["arguments"], str) else json.dumps(f["arguments"])})
        args = {"model": name, "input": items, "reasoning": {"effort": effort}, "store": False}
        if tools:
            args["tools"] = [{"type": "function", **t["function"]} for t in tools]
            args["tool_choice"] = tool_choice if isinstance(tool_choice, str) else "auto"
        if kw.get("response_format"):
            return upstream()
        r = client.responses.create(**args)
        assert r.reasoning.effort == effort, f"effort {r.reasoning.effort} != requested {effort}"
        text = "".join(c.text for o in r.output if o.type == "message" for c in o.content if c.type == "output_text")
        calls = [{"id": o.call_id, "type": "function", "function": {"name": o.name, "arguments": o.arguments}}
                 for o in r.output if o.type == "function_call"]
        u = r.usage
        log_usage(name, u.input_tokens, u.output_tokens, "tau2")
        return litellm.ModelResponse(
            model=name, choices=[{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                                   "message": {"role": "assistant", "content": text or None, "tool_calls": calls or None}}],
            usage={"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens, "total_tokens": u.total_tokens,
                   "completion_tokens_details": {"reasoning_tokens": u.output_tokens_details.reasoning_tokens},
                   "prompt_tokens_details": {"cached_tokens": u.input_tokens_details.cached_tokens}})

    return completion


def load_modules(paths):
    mods = []
    for p in [x for x in paths.split(",") if x]:
        ns = {"__name__": "tau2_module", "__file__": p}
        exec(compile(open(p).read(), p, "exec"), ns)  # pylint: disable=exec-used
        mods.append(ns)
    return mods


class Ctx:
    def __init__(self, domain, policy, tools):
        self.domain, self.policy, self.tools = domain, policy, tools
        self.messages, self.turn, self.memory = [], 0, {}


class ToolView:
    """A tool with another description; name, parameters and behaviour are the original's."""

    def __init__(self, tool, description):
        self._tool, self._description = tool, description

    def __getattr__(self, name):
        return getattr(self._tool, name)

    @property
    def openai_schema(self):
        s = json.loads(json.dumps(self._tool.openai_schema))
        s["function"]["description"] = self._description
        return s


def make_agent_class():
    from tau2.agent.llm_agent import LLMAgent, LLMAgentState
    from tau2.data_model.message import MultiToolMessage, SystemMessage, ToolMessage, UserMessage
    from tau2.utils.llm_utils import generate

    class MetaEnvAgent(LLMAgent):
        def __init__(self, tools, domain_policy, llm, llm_args=None, task=None, **kw):
            super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, **kw)
            self.task_id = getattr(task, "id", None)
            self.mods, self.hook_errors = STATE["mods"], []
            self.stat = {"retries": 0, "retry_in": 0, "retry_out": 0, "notes": 0}
            schemas = {t.name: t.openai_schema["function"] for t in tools}
            self.ctx = Ctx(STATE["domain"], domain_policy,
                           {n: {"description": s["description"], "parameters": s["parameters"]} for n, s in schemas.items()})
            self.tools = [ToolView(t, str(self.hook("tool_description", schemas[t.name]["description"], t.name)))
                          for t in tools] if any(m.get("tool_description") for m in self.mods) else tools

        def hook(self, name, value, *pre):
            for m in self.mods:
                if m.get(name):
                    try:
                        r = m[name](*pre, value, self.ctx)
                        if isinstance(r, str) and r.strip():
                            value = r
                    except Exception:  # pylint: disable=broad-exception-caught
                        self.hook_errors.append(f"{name}: {traceback.format_exc()[-300:]}")
            return value

        @property
        def system_prompt(self):
            return self.hook("system_prompt", super().system_prompt)

        def get_init_state(self, message_history=None):
            return LLMAgentState(system_messages=[SystemMessage(role="system", content=self.system_prompt)],
                                 messages=list(message_history or []))

        def _seen(self, message):
            """The incoming message as the agent sees it (copies; the orchestrator's objects are not changed)."""
            if isinstance(message, MultiToolMessage):
                return [x for m in message.tool_messages for x in self._seen(m)]
            if isinstance(message, UserMessage) and isinstance(message.content, str):
                new = self.hook("on_user", message.content)
                if new != message.content:
                    self.stat["notes"] += 1
                    message = message.model_copy(update={"content": new})
                self.ctx.messages.append({"role": "user", "content": message.content, "tool_calls": None})
            elif isinstance(message, ToolMessage):
                call = self.ctx.memory.get("_calls", {}).get(message.id, {})
                old = message.content if isinstance(message.content, str) else json.dumps(message.content)
                new = old
                for m in self.mods:
                    if m.get("after_tool"):
                        try:
                            r = m["after_tool"](call.get("name"), call.get("arguments"), new, self.ctx)
                            if isinstance(r, str) and r.strip():
                                new = r
                        except Exception:  # pylint: disable=broad-exception-caught
                            self.hook_errors.append(f"after_tool: {traceback.format_exc()[-300:]}")
                if new != old:
                    self.stat["notes"] += 1
                    message = message.model_copy(update={"content": new})
                self.ctx.messages.append({"role": "tool", "content": new, "tool_calls": None, "name": call.get("name")})
            return [message]

        def _generate_next_message(self, message, state):
            state.messages.extend(self._seen(message))
            self.ctx.turn += 1
            base = state.system_messages + state.messages
            reply = generate(model=self.llm, tools=self.tools, messages=base, call_name="agent_response", **self.llm_args)
            used = set()
            for _ in range(2):
                view = {"content": reply.content,
                        "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in (reply.tool_calls or [])]}
                notes = []
                for m in self.mods:        # notes of all modules are given together; a note already given is not repeated
                    if m.get("before_send"):
                        try:
                            r = m["before_send"](view, self.ctx)
                            if isinstance(r, dict) and r.get("retry") and str(r["retry"]) not in used:
                                notes.append(str(r["retry"]))
                        except Exception:  # pylint: disable=broad-exception-caught
                            self.hook_errors.append(f"before_send: {traceback.format_exc()[-300:]}")
                if not notes:              # nothing new to say: the LLM's answer stands
                    break
                used.update(notes)
                note = "\n\n".join(dict.fromkeys(notes))
                self.stat["retries"] += 1
                event = {"task": self.task_id, "turn": self.ctx.turn, "note": note[:300], "draft": view}
                u = reply.usage or {}
                self.stat["retry_in"] += u.get("prompt_tokens", 0)
                self.stat["retry_out"] += u.get("completion_tokens", 0)
                # plain text, not JSON: shown as JSON the LLM copies the form and writes its next message as {"content": ...}
                draft = "This turn you were about to " + (
                    "call " + "; ".join(f"{c['name']} with arguments {json.dumps(c['arguments'], ensure_ascii=False)}" for c in view["tool_calls"])
                    if view["tool_calls"] else "send this message to the user:\n" + str(view["content"]))[:3000] + "\nIt has NOT been sent or executed."
                extra = SystemMessage(role="system", content=draft + "\n\nNote from the harness: " + note
                                      + "\n\nNow do this turn again: either write your message to the user as plain text, or make "
                                      "the tool call. If you still judge the same action right, repeat it.")
                reply = generate(model=self.llm, tools=self.tools, messages=base + [extra],
                                 call_name="agent_response", **self.llm_args)
                event["final"] = {"content": reply.content, "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in (reply.tool_calls or [])]}
                event["changed"] = event["final"] != view
                with STATE["lock"]:
                    with open(STATE["extra"].replace("extra.jsonl", "events.jsonl"), "a") as f:
                        f.write(json.dumps(event, ensure_ascii=False) + "\n")
            if reply.content and not reply.tool_calls:
                new = self.hook("format_message", reply.content)
                if new != reply.content:
                    words = set(re.findall(r"\w+", reply.content.encode().decode("unicode_escape", "ignore") + " " + reply.content))
                    if new.strip() and all(w in words for w in re.findall(r"\w+", new)):
                        self.stat["formatted"] = self.stat.get("formatted", 0) + 1
                        reply.content = new
                    else:
                        self.hook_errors.append("format_message: result adds words; dropped")
            calls = self.ctx.memory.setdefault("_calls", {})
            for c in reply.tool_calls or []:
                calls[c.id] = {"name": c.name, "arguments": c.arguments}
            self.ctx.messages.append({"role": "assistant", "content": reply.content,
                                      "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in (reply.tool_calls or [])]})
            with STATE["lock"]:
                with open(STATE["extra"], "a") as f:
                    f.write(json.dumps({"task": self.task_id, "turn": self.ctx.turn, **self.stat,
                                        "hook_errors": self.hook_errors[-3:], "n_hook_errors": len(self.hook_errors)}) + "\n")
            return reply

    return MetaEnvAgent


def judged(task):
    """Does the reward of this task depend on an LLM judge?"""
    ec = task.get("evaluation_criteria") or {}
    basis = ec.get("reward_basis") or ["DB", "COMMUNICATE"]
    return ("NL_ASSERTION" in basis and bool(ec.get("nl_assertions"))) or ("COMMUNICATE" in basis and bool(ec.get("communicate_info")))


def rows_of(results_path, tag, domain, extra_path):
    r = json.load(open(results_path))
    tasks = {str(t["id"]): t for t in r["tasks"]}
    extra = {}
    if os.path.exists(extra_path):
        for line in open(extra_path):
            e = json.loads(line)
            extra[str(e["task"])] = e
    rows = []
    for s in r["simulations"]:
        tok = {"assistant": [0, 0, 0, 0], "user": [0, 0, 0, 0]}
        for m in s.get("messages") or []:
            u = m.get("usage") or {}
            if m["role"] in tok and u:
                tok[m["role"]][0] += u.get("prompt_tokens", 0)
                tok[m["role"]][1] += u.get("completion_tokens", 0)
                ru = ((m.get("raw_data") or {}).get("usage") or {}).get("completion_tokens_details") or {}
                tok[m["role"]][2] += ru.get("reasoning_tokens") or 0
                tok[m["role"]][3] += 1
        e = extra.get(str(s["task_id"]), {})
        a_in, a_out = tok["assistant"][0] + e.get("retry_in", 0), tok["assistant"][1] + e.get("retry_out", 0)
        ri = s.get("reward_info") or {}
        rows.append({"tag": tag, "domain": domain, "task": str(s["task_id"]), "seed": s.get("seed"),
                     "reward": ri.get("reward"), "breakdown": ri.get("reward_breakdown"),
                     "judged": judged(tasks.get(str(s["task_id"]), {})), "termination": s.get("termination_reason"),
                     "seconds": round(s.get("duration") or 0, 1), "messages": len(s.get("messages") or []),
                     "agent_in": a_in, "agent_out": a_out, "user_in": tok["user"][0], "user_out": tok["user"][1],
                     "agent_usd": round(a_in / 1e6 * PRICES[0] + a_out / 1e6 * PRICES[1], 5),
                     "user_usd": round(tok["user"][0] / 1e6 * 0.10 + tok["user"][1] / 1e6 * 0.50, 5),
                     "agent_reasoning_per_call": round(tok["assistant"][2] / max(1, tok["assistant"][3]), 1),
                     "user_reasoning_per_call": round(tok["user"][2] / max(1, tok["user"][3]), 1),
                     "retries": e.get("retries", 0), "notes": e.get("notes", 0), "formatted": e.get("formatted", 0), "n_hook_errors": e.get("n_hook_errors", 0)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("domain", choices=["airline", "retail", "telecom"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--num", type=int, default=None)
    ap.add_argument("--module", default="")
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--model", default=MODEL, help="agent model")
    ap.add_argument("--user-model", default=MODEL, help="user-simulator model")
    ap.add_argument("--user-effort", default="low")
    ap.add_argument("--judge-model", default=MODEL, help="model of the communicate-info judge")
    ap.add_argument("--judge-effort", default="low")
    ap.add_argument("--max-steps", type=int, default=200, help="upstream's step limit of a conversation")
    ap.add_argument("--max-errors", type=int, default=10, help="upstream's limit on tool errors in a conversation")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    out = OUT / args.tag / args.domain
    out.mkdir(parents=True, exist_ok=True)
    STATE.update(domain=args.domain, mods=load_modules(args.module), extra=str(out / "extra.jsonl"),
                 direct={args.model.split("/")[-1], args.user_model.split("/")[-1], args.judge_model.split("/")[-1]})
    if not (out / "results.json").exists():
        open(STATE["extra"], "w").close()

    from tau2.data_model.simulation import CommunicateScoring, TextRunConfig
    from tau2.registry import registry
    from tau2.runner import run_domain
    import tau2.utils.llm_utils as lu
    lu.completion = direct_completion(lu.completion)
    cls = make_agent_class()

    def factory(tools, domain_policy, **kw):
        keep = {k: v for k, v in kw.items() if k in ("llm", "llm_args", "task", "additional_stop_tool_names")}
        return cls(tools=tools, domain_policy=domain_policy, **keep)

    registry.register_agent_factory(factory, "metaenv_agent")
    judge = {"model": args.judge_model, "model_args": {"reasoning_effort": args.judge_effort}}
    if args.effort != "low":
        print("NOTE: agent effort", args.effort, flush=True)
    cfg = TextRunConfig(
        domain=args.domain, task_split_name=args.split, task_ids=(json.load(open(args.tasks[1:])) if args.tasks.startswith("@") else [x for x in args.tasks.split(",") if x]) or None,
        num_tasks=args.num, agent="metaenv_agent", llm_agent=args.model, llm_args_agent={"reasoning_effort": args.effort},
        llm_user=args.user_model, llm_args_user={"reasoning_effort": args.user_effort}, num_trials=1, seed=args.seed,
        max_steps=args.max_steps, max_errors=args.max_errors, max_concurrency=args.concurrency, save_to=str(out), auto_resume=True,
        communicate_scoring=CommunicateScoring(scorer="semantic", judge=judge))
    t0 = time.time()
    run_domain(cfg)
    rows = rows_of(out / "results.json", args.tag, args.domain, STATE["extra"])
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if r["reward"] is not None]
    print(f"DONE {args.tag} {args.domain}: {sum(r['reward'] >= 1 for r in ok)}/{len(ok)} scored of {len(rows)}; "
          f"agent ${sum(r['agent_usd'] for r in rows):.3f} user ${sum(r['user_usd'] for r in rows):.3f}; {time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
