"""Model access for every MetaEnv runner and optimizer: the OpenAI API, and nothing else.

Scripts call ``make_client()`` and then use the chat-completions call shape::

    client.chat.completions.create(model=..., reasoning_effort=..., messages=..., tools=..., tool_choice=...)

Requests that combine function tools with a reasoning effort are sent through the Responses API, because
``/v1/chat/completions`` refuses that combination for the GPT-6 models; everything else goes to chat completions.
Reasoning items returned by the model are not kept in the conversation on either route.

The key is read from the ``OPENAI_API_KEY`` environment variable by the OpenAI SDK. Nothing is read from disk here.

If ``METAENV_USAGE_LOG`` names a file, one JSON line per call (model, token counts, estimated USD) is appended to it,
so that ``metaenv.run`` can print what a run spent. The estimate uses ``METAENV_PRICES`` ("<input>,<output>" in USD per
million tokens; default "0.10,0.50", the GPT-6 Luna list price used in the paper's cost figures). It is not a bill.

This file must stay importable on Python 3.9 (EB-ALFRED runs on 3.9; ScienceWorld and StarCraft II on 3.10).
"""

import fcntl
import json
import os
import time
from types import SimpleNamespace

DEFAULT_MAX_TOKENS = 16000  # reasoning models spend output tokens on thinking first


def prices():
    """(input, output) USD per million tokens."""
    a, b = os.environ.get("METAENV_PRICES", "0.10,0.50").split(",")
    return float(a), float(b)


def usd(in_tokens, out_tokens):
    p = prices()
    return in_tokens / 1e6 * p[0] + out_tokens / 1e6 * p[1]


def log_usage(model, in_tokens, out_tokens, tag=None):
    path = os.environ.get("METAENV_USAGE_LOG")
    if not path:
        return
    line = json.dumps({"time": round(time.time(), 1), "tag": tag, "model": model, "in_tokens": in_tokens,
                       "out_tokens": out_tokens, "usd": round(usd(in_tokens, out_tokens), 6)})
    try:
        with open(path, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line + "\n")
    except OSError:
        pass


class _ToolCall(SimpleNamespace):
    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


def to_responses_input(messages):
    """Chat messages -> Responses API input items."""
    items = []
    for m in messages:
        role, content = m["role"], m.get("content")
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": str(content)})
            continue
        if isinstance(content, list):
            kind = "output_text" if role == "assistant" else "input_text"
            content = [{"type": kind, "text": c["text"]} if c.get("type") == "text"
                       else {"type": "input_image", "image_url": c["image_url"]["url"]} for c in content]
        if content:
            items.append({"role": role, "content": content})
        for tc in m.get("tool_calls") or []:
            items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                          "arguments": tc["function"]["arguments"]})
    return items


def from_responses(r, model):
    text = "".join(c.text for o in r.output if o.type == "message" for c in o.content if c.type == "output_text")
    calls = [_ToolCall(id=o.call_id, type="function", function=SimpleNamespace(name=o.name, arguments=o.arguments))
             for o in r.output if o.type == "function_call"]
    msg = SimpleNamespace(role="assistant", content=text or None, tool_calls=calls or None)
    in_t, out_t = r.usage.input_tokens, r.usage.output_tokens
    return SimpleNamespace(model=model, choices=[SimpleNamespace(index=0, message=msg, finish_reason=r.status)],
                           usage=SimpleNamespace(prompt_tokens=in_t, completion_tokens=out_t, total_tokens=in_t + out_t),
                           raw_usage=r.usage)


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, model, messages, reasoning_effort=None, tools=None, tool_choice=None,
               max_completion_tokens=None, max_tokens=None, **kw):
        if tools and reasoning_effort and reasoning_effort != "none":
            choice = {"type": "function", "name": tool_choice["function"]["name"]} if isinstance(tool_choice, dict) \
                else tool_choice or "auto"
            r = from_responses(self.owner.openai().responses.create(
                model=model, input=to_responses_input(messages), reasoning={"effort": reasoning_effort}, store=False,
                tools=[{"type": "function", **t["function"]} for t in tools], tool_choice=choice,
                max_output_tokens=max_completion_tokens or max_tokens or DEFAULT_MAX_TOKENS), model)
        else:
            r = self.owner.openai().chat.completions.create(
                model=model, messages=messages, reasoning_effort=reasoning_effort,
                **({"tools": tools, "tool_choice": tool_choice} if tools else {}), **kw)
        log_usage(model, r.usage.prompt_tokens, r.usage.completion_tokens, self.owner.tag)
        return r


class Client:
    def __init__(self, timeout=300, max_retries=2, tag=None):
        self.timeout, self.max_retries, self.tag = timeout, max_retries, tag
        self.chat = SimpleNamespace(completions=_Completions(self))
        self._openai = None

    def openai(self):
        if self._openai is None:
            from openai import OpenAI
            self._openai = OpenAI(timeout=self.timeout, max_retries=self.max_retries)
        return self._openai


def make_client(timeout=300, max_retries=2, tag=None):
    """`tag` only labels the lines of the usage log."""
    return Client(timeout=timeout, max_retries=max_retries, tag=tag)
