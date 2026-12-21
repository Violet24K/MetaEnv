"""ScienceWorld with an LLM agent and module hooks.

    SCI_OUT=<output directory> python runner.py <tag> --games <split>.json [--module a.py,b.py] [--workers 20]
A game is "<task>/<variation>". One LLM reply = one command = one step; a game ends when the simulator says so
(task completed or failed) or after --max-steps commands. Score = the simulator's final score, 0-100 (negative -> 0).
Output: $SCI_OUT/<tag>/<game>/trace.jsonl, result.json; $SCI_OUT/<tag>/rows.jsonl

Module hooks (all optional; a hook that raises is skipped and counted):
    system_prompt(text, ctx) -> str
    observation(text, ctx) -> str      what the agent reads after a command (and at the start); must contain the original text
    on_action(action, ctx) -> None | str | {"retry": note}
        str: the command to send instead; accepted only if it is one of ctx.valid and close to the LLM's command
        (difflib ratio >= 0.6): a module may repair the form of a command, not choose it. retry: the LLM is asked
        again once with the note.
ctx: task, step, max_steps, valid (commands the simulator accepts now; often several hundred), templates (the command
     forms, e.g. 'pour OBJ in OBJ'), look (the simulator's description of the current room), inventory, history
     [{action, sent, obs}], first_obs, memory. The score is NOT given to modules or to the agent.
"""
import argparse
import difflib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback

OUT = os.environ.get("SCI_OUT") or sys.exit("set SCI_OUT to the directory the games are written to")
PRICES = tuple(float(x) for x in os.environ.get("METAENV_PRICES", "0.10,0.50").split(","))
MAX_OBS = 1200
SYSTEM = ("You are playing a text simulation of a house with several rooms, in which you carry out a small science task. "
          "The first message gives your task and describes where you are. Each turn, reply with exactly one command for the "
          "simulation, as plain text on one line with nothing else. The simulation replies with what happens. It ends when "
          "the task is completed or failed, or after {max_steps} commands.")
HOOKS = ("system_prompt", "observation", "on_action")


class Ctx:
    pass


def load_modules(paths):
    mods = []
    for p in [x for x in paths.split(",") if x]:
        spec = importlib.util.spec_from_file_location("mod_" + re.sub(r"\W", "_", os.path.basename(p)), p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods.append({h: getattr(m, h) for h in HOOKS if callable(getattr(m, h, None))})
    return mods


def clean(reply):
    lines = [l.strip() for l in (reply or "").strip().splitlines() if l.strip()]
    a = lines[-1] if lines else ""
    a = re.sub(r"^(>|command:|action:)\s*", "", a, flags=re.I).strip().strip("`\"'").strip()
    return a[:200]


def play(job):
    game, tag, mod_paths, model, effort, max_steps, simplifications = job
    out = os.path.join(OUT, tag, game.replace("/", "__"))
    if os.path.exists(os.path.join(out, "result.json")):
        return json.load(open(os.path.join(out, "result.json")))
    os.makedirs(out, exist_ok=True)
    from scienceworld import ScienceWorldEnv
    from metaenv.llm import make_client
    t0, usage, hook_errors, error = time.time(), [0, 0, 0], [], None
    score, step, n_invalid, n_retries, n_rewritten, completed, env = 0, 0, 0, 0, 0, False, None
    task, var = game.split("/")
    try:
        mods = load_modules(mod_paths)
        env = ScienceWorldEnv("", envStepLimit=max_steps + 20)
        env.load(task, int(var), simplifications)
        obs, info = env.reset()
        ctx = Ctx()
        ctx.task = info["taskDesc"].replace("Task Description:", "").strip()
        obs = f"Your task: {ctx.task}\n\n{obs}"
        ctx.step, ctx.max_steps, ctx.history, ctx.memory, ctx.first_obs = 0, max_steps, [], {}, obs
        ctx.templates = [a for a in env.get_possible_actions() if a != "reset task"]

        def state(info):
            ctx.valid = [v for v in info["valid"] if v != "reset task"]
            ctx.look, ctx.inventory = info["look"], info["inv"]
        state(info)
        client = make_client(timeout=120, max_retries=4, tag="scienceworld")

        def hook(name, value, orig, limit):
            for m in mods:
                if m.get(name):
                    try:
                        r = m[name](value, ctx)
                        if not isinstance(r, str):
                            continue
                        if name == "observation" and (orig not in r or len(r) - len(value) > limit):
                            hook_errors.append(f"{name}: result dropped (original text missing or more than {limit} characters added)")
                            continue
                        value = r
                    except Exception:  # pylint: disable=broad-exception-caught
                        hook_errors.append(f"{name}: {traceback.format_exc()[-400:]}")
            return value

        def ask(msgs):
            r = client.chat.completions.create(model=model, reasoning_effort=effort, messages=msgs)
            usage[0] += r.usage.prompt_tokens
            usage[1] += r.usage.completion_tokens
            usage[2] += 1
            return r.choices[0].message.content or ""

        system = hook("system_prompt", SYSTEM.format(max_steps=max_steps), "", 0)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": hook("observation", obs, obs, MAX_OBS)}]
        open(os.path.join(out, "system.txt"), "w").write(system)
        trace = open(os.path.join(out, "trace.jsonl"), "w")
        trace.write(json.dumps({"step": 0, "obs": obs, "seen": msgs[1]["content"], "valid": ctx.valid, "look": ctx.look, "inventory": ctx.inventory,
                                "templates": ctx.templates}) + "\n")
        done = False
        while step < max_steps and not done:
            step += 1
            ctx.step = step
            reply = ask(msgs)
            action, sent, note, first = clean(reply), None, None, None
            for m in mods:
                if not m.get("on_action"):
                    continue
                try:
                    r = m["on_action"](action, ctx)
                except Exception:  # pylint: disable=broad-exception-caught
                    hook_errors.append(f"on_action: {traceback.format_exc()[-400:]}")
                    continue
                if isinstance(r, dict) and r.get("retry") and note is None:
                    note, first = str(r["retry"])[:1500], action
                    n_retries += 1
                    reply = ask(msgs + [{"role": "user", "content": f"Not sent yet. You were about to send the command: {action}\n{note}\nReply with the one command to send (the same or another)."}])
                    action = clean(reply)
                elif isinstance(r, str) and r != action:
                    if r in ctx.valid and difflib.SequenceMatcher(None, action.lower(), r.lower()).ratio() >= 0.6:
                        sent = r
                    else:
                        hook_errors.append("on_action: rewrite dropped (not valid or not close to the LLM's command)")
            sent = sent or action
            if sent.strip().lower() == "reset task":
                sent = "look around"
            n_rewritten += sent != action
            obs, _, done, info = env.step(sent)
            valid = not obs.startswith("No known action matches")
            n_invalid += not valid
            score = max(0, info["score"])      # a failed task is reported as -100: counted as 0
            completed = bool(done and info["score"] >= 100)
            state(info)
            ctx.history.append({"action": action, "sent": sent, "obs": obs})
            seen = hook("observation", obs, obs, MAX_OBS)
            msgs += [{"role": "assistant", "content": action}, {"role": "user", "content": seen}]
            trace.write(json.dumps({"step": step, "reply": reply, "action": action, "sent": sent, "valid": valid, "obs": obs, "seen": seen,
                                    "retry_note": note, "retry_first": first, "score": info["score"], "done": bool(done), "valid_list": ctx.valid,
                                    "look": ctx.look, "inventory": ctx.inventory}) + "\n")
            trace.flush()
    except Exception:  # pylint: disable=broad-exception-caught
        error = traceback.format_exc()[-800:]
    try:
        if env is not None:
            env.close()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    res = {"tag": tag, "game": game, "type": task, "score": score, "completed": completed, "steps": step,
           "invalid": n_invalid, "retries": n_retries, "rewritten": n_rewritten, "error": error, "calls": usage[2],
           "in_tokens": usage[0], "out_tokens": usage[1], "usd": round(usage[0] / 1e6 * PRICES[0] + usage[1] / 1e6 * PRICES[1], 5),
           "seconds": round(time.time() - t0, 1), "model": model, "effort": effort, "modules": mod_paths,
           "n_hook_errors": len(hook_errors), "hook_errors": hook_errors[:5]}
    if error is None:
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--games", required=True, help="json file with a list of '<task>/<variation>'")
    ap.add_argument("--num", type=int, default=None)
    ap.add_argument("--module", default="")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--simplifications", default="easy", help="the simulator's simplification preset")
    args = ap.parse_args()
    games = json.load(open(args.games))[:args.num]
    mods = ",".join(os.path.abspath(p) for p in args.module.split(",") if p)
    jobs = [(g, args.tag, mods, args.model, args.effort, args.max_steps, args.simplifications) for g in games]
    t0 = time.time()
    with mp.Pool(min(args.workers, len(jobs)), maxtasksperchild=1) as pool:
        rows = list(pool.imap_unordered(play, jobs, chunksize=1))
    for _ in range(3):      # transient errors: play those games again
        bad = {r["game"] for r in rows if r["error"]}
        if not bad:
            break
        time.sleep(20)
        with mp.Pool(min(8, len(bad)), maxtasksperchild=1) as pool:
            rows = [r for r in rows if not r["error"]] + list(pool.imap_unordered(play, [j for j in jobs if j[0] in bad], chunksize=1))
    os.makedirs(os.path.join(OUT, args.tag), exist_ok=True)
    with open(os.path.join(OUT, args.tag, "rows.jsonl"), "w") as f:
        for r in sorted(rows, key=lambda r: r["game"]):
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if not r["error"]]
    n = max(1, len(ok))
    print(f"DONE {args.tag}: score {sum(r['score'] for r in ok) / n:.1f}, completed {sum(r['completed'] for r in ok)}/{len(ok)} ({len(rows) - len(ok)} errors); "
          f"steps {sum(r['steps'] for r in ok) / n:.1f}; invalid {sum(r['invalid'] for r in ok)}; retries {sum(r['retries'] for r in ok)}; "
          f"hook errors {sum(r['n_hook_errors'] for r in ok)}; ${sum(r['usd'] for r in rows):.2f}; {time.time() - t0:.0f}s")
    for r in rows:
        if r["error"]:
            print("ERROR", r["game"], r["error"][-300:])


if __name__ == "__main__":
    main()
