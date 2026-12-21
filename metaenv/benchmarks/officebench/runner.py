"""Run the OfficeBench agent (upstream prompts, loop and apps) with our LLM client, several tasks in parallel.

Upstream (zlwang-cs/OfficeBench, --source) is used unmodified: the environment (utils/env.py), the policy and its
prompts (utils/policies.py) and the apps. This script replaces only agent_interact.py and evaluation.py, with these
differences:

- the model is called through metaenv.llm (the OpenAI API) with a reasoning effort; upstream's temperature=0 /
  max_tokens=1024 do not apply to reasoning models;
- the `llm` app is answered on the host by the same model (upstream calls gpt-3.5-turbo from inside the
  container with an API key copied into the image; our image holds no key);
- one container per worker; outputs in <out>/<tag>/<task>/<subtask>/ instead of the source tree, resumable;
- token usage and estimated cost are recorded; --budget stops the run.

Modules (--module a.py,b.py; none = the upstream agent). A module is a Python file that defines any of these
hooks into the step loop; several modules are applied in the order given:

    action_prompt(prompt, ctx) -> str            rewrite the prompt of this step
    on_reply(reply, ctx) -> None | str | {"retry": text}
                                                 the model's raw reply, before it is parsed. A str replaces the reply;
                                                 {"retry": text} asks the model again with `text` appended to the
                                                 prompt (at most 2 times per step, without using a step)
    before_action(action: dict, ctx) -> None | dict | str
                                                 a dict is executed instead; a str means the module handled the
                                                 action itself and is shown to the agent as the observation
    after_action(action, observation, ctx) -> None | str
                                                 a str replaces the observation kept in the history

ctx: task, step (1-based), max_steps, history (list of (action, observation) so far), current_app, apps (app ->
{action name -> its one-line documentation}), memory (dict for the episode), run(command) -> output of a shell
command in the task container. A hook that raises is skipped for that call.

    python runner.py --source SRC --out OUT --tag base --workers 8                 # all 300 subtasks
    python runner.py --source SRC --out OUT --tag smoke --tasks 1-1,2-5 --workers 2
    python runner.py --source SRC --out OUT --tag base --report                    # results only
    python runner.py --source SRC --out OUT --tag base --reeval                    # run the checks again on stored outputs
"""

import argparse
import ast
import glob
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = OUT = LOGS = None  # set in main() from --source / --out


def out_dir_of(args, task_id, sub):
    return os.path.join(OUT, args.tag, task_id, sub)


def subtasks(only=None):
    rows = []
    for p in glob.glob(os.path.join(SRC, "tasks", "*", "subtasks", "*.json")):
        task_id, sub = p.split(os.sep)[-3], os.path.basename(p)[:-5]
        if only is not None and task_id not in only:
            continue
        rows.append((task_id, sub))
    return sorted(rows, key=lambda x: tuple(map(int, x[0].split("-"))) + (int(x[1]),))


class HostLLM:
    """Stands in for upstream utils.llm.ChatGPT: generate(prompt) -> text."""

    def __init__(self, model, effort, system, usage):
        from metaenv.llm import make_client
        self.client, self.model, self.effort, self.system, self.usage = make_client(timeout=300, max_retries=3, tag="officebench"), model, effort, system, usage

    def generate(self, prompt, system=None):
        r = self.client.chat.completions.create(
            model=self.model, reasoning_effort=self.effort,
            messages=[{"role": "system", "content": system or self.system}, {"role": "user", "content": prompt}])
        self.usage["calls"] += 1
        self.usage["in"] += r.usage.prompt_tokens
        self.usage["out"] += r.usage.completion_tokens
        return r.choices[0].message.content or ""


MAX_RETRIES = 2
HOOKS = ("action_prompt", "on_reply", "before_action", "after_action")


def load_modules(paths):
    mods = []
    for p in [x for x in (paths or "").split(",") if x]:
        ns = {"__name__": "ob_module"}
        exec(compile(open(p).read(), p, "exec"), ns)  # pylint: disable=exec-used
        mods.append(ns)
    return mods


class Ctx:
    def __init__(self, env, max_steps, apps):
        self._env, self.max_steps, self.apps, self.memory, self.step = env, max_steps, apps, {}, 0

    task = property(lambda self: self._env.task)
    history = property(lambda self: self._env.history)
    current_app = property(lambda self: self._env.current_app)

    def run(self, command):
        return self._env.container.exec_run(["/bin/bash", "-c", str(command)]).output.decode("utf-8", "replace")[:20000]


def module_loop(env, policy, mods, args, trace):
    """The step loop of upstream's LLMPolicy.forward + env.step, with the module hooks in between."""
    import apps as ob_apps
    ctx = Ctx(env, args.max_iter, {a: {n: getattr(m, "DEMO", "") for n, m in acts.items()}
                                   for a, acts in ob_apps.AVAILABLE_ACTIONS.items()})
    errors, window, done, n_iter = [], [], False, 0

    def call(hook, *a):
        """Results of the hook in each module that defines it (exceptions are recorded and skipped)."""
        for m in mods:
            if callable(m.get(hook)):
                try:
                    yield m[hook](*a)
                except Exception as e:  # pylint: disable=broad-exception-caught
                    errors.append(f"{hook}: {type(e).__name__}: {e}"[:200])

    while not done and n_iter < args.max_iter:
        n_iter += 1
        ctx.step = n_iter
        prompt = policy.build_prompt(env)
        for m in mods:
            if callable(m.get("action_prompt")):
                try:
                    r = m["action_prompt"](prompt, ctx)
                    prompt = r if isinstance(r, str) and r else prompt
                except Exception as e:  # pylint: disable=broad-exception-caught
                    errors.append(f"action_prompt: {type(e).__name__}: {e}"[:200])
        reply = raw = policy.llm.generate(prompt)
        retries = 0
        while True:
            verdict = next((r for r in call("on_reply", reply, ctx) if r is not None), None)
            if isinstance(verdict, dict) and verdict.get("retry") and retries < MAX_RETRIES:
                retries += 1
                reply = policy.llm.generate(prompt + "\n" + str(verdict["retry"]))
                continue
            if isinstance(verdict, str):
                reply = verdict
            break
        policy.llm_history.append((policy.system_message, prompt, reply))
        action = policy.proc_action(reply) or reply
        window = (window + [action])[-policy.action_window_size:]
        if len(window) >= policy.action_window_size and all(a == window[0] for a in window):
            action = repr({"app": "system", "action": "got_stuck"})
        handled = None
        try:
            parsed = ast.literal_eval(action)
        except Exception:  # pylint: disable=broad-exception-caught
            parsed = None
        if isinstance(parsed, dict):
            for r in call("before_action", dict(parsed), ctx):
                if isinstance(r, dict):
                    parsed, action = r, repr(r)
                elif isinstance(r, str):
                    handled = r
                    break
        if handled is not None:
            env.history.append((parsed, handled))
        else:
            _, _, done, _ = env.step(action)
            if env.history:
                a0, o0 = env.history[-1]
                for r in call("after_action", a0, o0, ctx):
                    if isinstance(r, str):
                        o0 = r
                env.history[-1] = (a0, o0)
        trace.append({"step": n_iter, "raw_reply": raw, "retries": retries, "reply": reply, "action": action,
                      "handled_by_module": handled is not None, "prompt_chars": len(prompt)})
    return n_iter, done, errors


def run_one(task_id, sub, args, container):
    from utils.env import OfficeAgentEnv
    from utils.policies import LLMPolicy
    from metaenv.llm import usd
    from metaenv.benchmarks.officebench.checks import outcomes

    class Env(OfficeAgentEnv):
        llm = None

        def exec_action(self, action_string):
            try:
                a = self._minor_action_fix(ast.literal_eval(action_string))
                if a.get("app") == "llm" and a.get("action") != "switch_app":
                    self.observation = self.llm.generate(str(a["prompt"]), system="You are a helpful assistant.")
                    self.info["action_executed"] = True
                    self.history.append((a, self.observation))
                    return
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            super().exec_action(action_string)

    out_dir = out_dir_of(args, task_id, sub)
    config = json.load(open(os.path.join("tasks", task_id, "subtasks", f"{sub}.json")))
    usage = {"calls": 0, "in": 0, "out": 0}
    t0 = time.time()
    env = Env(image_name=args.image, container_name=container, task=config["task"], verbose=False)
    env.reset()
    env.prepare_docker_env(testbed_dir=f"tasks/{task_id}/testbed/", app_dir="apps/")
    policy = LLMPolicy(model_name="gpt-host", key="unused", env=env, config=config, debug_mode=False)
    policy.llm = env.llm = HostLLM(args.model, args.effort, policy.system_message, usage)
    n_iter, done, error, trace, hook_errors = 0, False, None, [], []
    mods = load_modules(args.module)
    try:
        if mods:
            n_iter, done, hook_errors = module_loop(env, policy, mods, args, trace)
        else:
            while not done and n_iter < args.max_iter:
                n_iter += 1
                _, _, done, _ = env.step(policy.forward(env))
    except Exception:  # pylint: disable=broad-exception-caught
        error = traceback.format_exc()[-1500:]
        n_iter = max(n_iter, len(trace) + 1 if mods else n_iter)
    os.makedirs(out_dir, exist_ok=True)
    if mods:
        json.dump(trace, open(os.path.join(out_dir, "trace.json"), "w"), indent=1)
    env.cache_docker_status(local_cache_dir=out_dir)
    env.dump_history(out_dir)
    policy.dump_history(out_dir)
    res = {"task_id": task_id, "subtask_id": sub}
    res.update(outcomes(config, os.path.join(out_dir, "testbed")))
    res.update({"n_iter": n_iter,
                "finished": done, "error": error, "usage": usage, "usd": usd(usage["in"], usage["out"]),
                "seconds": round(time.time() - t0, 1), "model": args.model, "effort": args.effort,
                "modules": args.module, "hook_errors": hook_errors[:20], "n_hook_errors": len(hook_errors),
                "retries": sum(t["retries"] for t in trace)})
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    return res


def worker(k, queue, args, spent):
    os.chdir(SRC)
    sys.path.insert(0, SRC)
    import types
    sys.modules.setdefault("google", types.ModuleType("google"))  # utils/llm.py imports the Gemini SDK; not used here
    sys.modules.setdefault("google.generativeai", types.ModuleType("google.generativeai"))
    log = open(os.path.join(LOGS, f"{args.tag}_worker_{k}.log"), "a")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    container = f"{args.container_prefix}-{args.tag}-w{k}"
    while True:
        try:
            task_id, sub = queue.get(timeout=3)
        except Exception:  # pylint: disable=broad-exception-caught
            break
        if spent.value >= args.budget:
            break
        try:
            res = run_one(task_id, sub, args, container)
            with spent.get_lock():
                spent.value += res["usd"]
        except Exception:  # pylint: disable=broad-exception-caught
            print("TASK FAILED TO RUN", task_id, sub, traceback.format_exc(), flush=True)
    import docker
    try:
        docker.from_env().containers.get(container).remove(force=True)
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def report(args):
    rows = [json.load(open(p)) for p in glob.glob(out_dir_of(args, "*", "*") + "/result.json")]
    if args.only is not None:
        rows = [r for r in rows if r["task_id"] in args.only]
    total = len(subtasks(args.only))
    print(f"{args.tag}: {len(rows)} of {total} subtasks have results; estimated ${sum(r['usd'] for r in rows):.2f}, "
          f"{sum(r['usage']['calls'] for r in rows)} model calls")
    for n in "123":
        g = [r for r in rows if r["task_id"].startswith(n + "-")]
        if g:
            print(f"  {n} app(s): {sum(r['is_pass'] for r in g)}/{len(g)} = {100 * sum(r['is_pass'] for r in g) / len(g):.1f}%")
    if rows:
        print(f"  overall: {sum(r['is_pass'] for r in rows)}/{len(rows)} = {100 * sum(r['is_pass'] for r in rows) / len(rows):.1f}%"
              f"; steps/task {sum(r['n_iter'] for r in rows) / len(rows):.1f}; not finished within the step limit "
              f"{sum(not r['finished'] for r in rows)}; run errors {sum(bool(r['error']) for r in rows)}")


def main():
    global SRC, OUT, LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="the OfficeBench source tree (scripts/setup/officebench.sh)")
    ap.add_argument("--out", required=True, help="directory for the episodes: <out>/<tag>/<task>/<subtask>/")
    ap.add_argument("--folds", default="", help="folds file (needed with --fold)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--image", default="metaenv-officebench:1.0")
    ap.add_argument("--container-prefix", default="metaenv-officebench", help="containers are named <prefix>-<tag>-w<k>")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", default="", help="comma-separated task ids, e.g. 1-1,2-5 (default: all)")
    ap.add_argument("--fold", default="", choices=["", "A", "B"], help="only the tasks of this fold (--folds)")
    ap.add_argument("--module", default="", help="comma-separated module files (hooks; see the docstring)")
    ap.add_argument("--budget", type=float, default=5.0, help="stop starting tasks once this many USD are spent")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--reeval", action="store_true")
    args = ap.parse_args()
    SRC, OUT = os.path.realpath(args.source), os.path.abspath(args.out)
    LOGS = os.path.join(OUT, "logs")
    args.module = ",".join(os.path.abspath(x) for x in args.module.split(",") if x)
    only = set(args.tasks.split(",")) if args.tasks else None
    if args.fold:
        fold = set(json.load(open(args.folds))[args.fold]["tasks"])
        only = fold & only if only is not None else fold
    args.only = only
    if args.reeval:
        os.chdir(SRC)
        sys.path.insert(0, SRC)
        from metaenv.benchmarks.officebench.checks import outcomes
        for p in glob.glob(out_dir_of(args, "*", "*") + "/result.json"):
            r = json.load(open(p))
            config = json.load(open(os.path.join("tasks", r["task_id"], "subtasks", f"{r['subtask_id']}.json")))
            r.update(outcomes(config, os.path.join(os.path.dirname(p), "testbed")))
            json.dump(r, open(p, "w"), indent=1)
    elif not args.report:
        os.makedirs(LOGS, exist_ok=True)
        todo = [x for x in subtasks(args.only)
                if not os.path.exists(os.path.join(out_dir_of(args, x[0], x[1]), "result.json"))]
        queue = mp.Queue()
        for x in todo:
            queue.put(x)
        spent = mp.Value("d", 0.0)
        procs = [mp.Process(target=worker, args=(k, queue, args, spent)) for k in range(min(args.workers, len(todo)))]
        for p in procs:
            p.start()
            time.sleep(0.5)
        for p in procs:
            p.join()
    report(args)


if __name__ == "__main__":
    main()
