"""SimuHome with the official ReAct agent and evaluators, with optional module hooks (the MetaEnv adapter).

    python runner.py <tag> --episodes <split.json> [--module l1.py,l2.py] [--workers 16] [--budget 2.2]

Environment: SH_SRC = the SimuHome clone at the pinned commit, SH_OUT = where runs are written
(<SH_OUT>/<tag>/rows.jsonl and <SH_OUT>/<tag>/episodes/<episode>.json). `metaenv.benchmarks.simuhome.pipeline` sets both.

The agent (src.agents.strategies.react_agent.ReActAgent), its prompt and one-shot example, the tools, the 20-step limit,
the simulator and the evaluators (src.pipelines.episode_evaluation) are the ones of the pinned SimuHome commit, called
through its own `run_single_config`. Only the model object is ours. What differs from `simuhome eval-start`:

1. Model route: `metaenv.llm.make_client`, gpt-6-luna with reasoning effort low for the agent.
   The official provider sends temperature 0 and a seed; the reasoning models refuse a temperature, so neither is sent.
2. Judge panel: three calls, as upstream, to JUDGE_MODEL (gpt-6-luna, effort low) instead of gpt-5-mini; cheaper, and the
   same for every condition.
3. One simulator process per worker on its own port (upstream: one per model), so episodes run in parallel.
4. An agent that runs out of steps, repeats invalid output three times or exceeds the workflow polling budget raises
   AgentExecutionError upstream, which is filed as an infrastructure error and retried. Here it is a failed episode
   (score 0, no retry). Network / API errors are retried up to MAX_TRIES times and then counted as failures.
5. EPISODE_TIMEOUT seconds per episode.

Module hooks (all optional; a module sees only what the agent itself receives: the query, the user location, the current
time, the tool names and the thought / action / observation history of this episode):

    prompt(text, ctx) -> text       `text` is the last user message of this call (the task, or the latest observation);
                                    the module may only append to it, at most MAX_ADD characters. Not kept in the history.
    on_action(action, ctx) -> None | {"retry": note}
                                    `action` is the parsed reply {"thought", "action", "action_input"}; a retry sends the
                                    note back once and takes the new reply. It costs a model call, not a step.

ctx: query, user_location, current_time, tools, step (replies so far), max_steps, history [{thought, action,
action_input, observation}], memory (dict kept for the episode).

Settings read from the environment (defaults = the paper's): SH_JUDGE, SH_JUDGE_EFFORT, SH_MAX_STEPS, SH_MAX_TRIES,
SH_EPISODE_TIMEOUT, SH_MAX_ADD, SH_SIM_HOST, SH_SIM_PORT_BASE (0 = a free port chosen by the system for each worker;
otherwise worker k uses port SH_SIM_PORT_BASE + k).
"""
import argparse, importlib.util, json, multiprocessing as mp, os, signal, socket, subprocess, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("SH_SRC") or sys.exit("set SH_SRC to the SimuHome clone (scripts/setup/simuhome.sh)")
OUT = os.environ.get("SH_OUT") or sys.exit("set SH_OUT to the directory for run outputs")
sys.path.insert(0, SRC)

PRICES = tuple(float(x) for x in os.environ.get("METAENV_PRICES", "0.10,0.50").split(","))  # USD per 1M input / output tokens: an estimate, not the bill
JUDGE_MODEL = os.environ.get("SH_JUDGE", "gpt-6-luna")
JUDGE_EFFORT = os.environ.get("SH_JUDGE_EFFORT", "low")
MAX_STEPS = int(os.environ.get("SH_MAX_STEPS", 20))
MAX_TRIES = int(os.environ.get("SH_MAX_TRIES", 3))
EPISODE_TIMEOUT = int(os.environ.get("SH_EPISODE_TIMEOUT", 600))
MAX_ADD = int(os.environ.get("SH_MAX_ADD", 4500))  # both layers together (1800 + 2500 in optimizer.py)
SIM_HOST = os.environ.get("SH_SIM_HOST", "127.0.0.1")  # where the workers reach their simulator
SIM_PORT_BASE = int(os.environ.get("SH_SIM_PORT_BASE", 0))
MAX_RETRY_NOTES = 6  # per episode
HOOKS = ("prompt", "on_action")
N_PREFIX = 13  # system prompt + the 12 messages of the official one-shot example


class Ctx:
    pass


def load_modules(paths):
    mods = []
    for p in [x for x in (paths or "").split(",") if x]:
        spec = importlib.util.spec_from_file_location("mod_" + os.path.basename(p).replace(".", "_"), p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods.append({h: getattr(m, h) for h in HOOKS if callable(getattr(m, h, None))})
    return mods


def parse_reply(text):
    """The agent's own parser, without its side effects: (dict or None)."""
    try:
        t = text.strip()
        a, b = t.find("{"), t.rfind("}")
        d = json.loads(t[a:b + 1])
        ai = d.get("action_input") or {}
        if isinstance(ai, str):
            ai = json.loads(ai) if ai else {}
        if not isinstance(d.get("action"), str) or not isinstance(ai, dict):
            return None
        return {"thought": d.get("thought", ""), "action": d["action"], "action_input": ai}
    except Exception:
        return None


class Model:
    """LLMProvider for the SimuHome agent and judges: generate(messages, response_format) -> str."""

    def __init__(self, model, effort, mods=None):
        from metaenv.llm import make_client
        self.model, self.effort, self.mods = model, effort, mods or []
        self.client = make_client(timeout=120, max_retries=2, tag="simuhome")
        self.reset(None)

    def reset(self, episode):
        self.episode, self.calls, self.memory = episode, [], {}
        self.log, self.hook_errors, self.retries, self.added = [], [], 0, 0

    def _create(self, messages, response_format):
        t = time.time()
        kw = {"response_format": response_format} if response_format else {}
        r = self.client.chat.completions.create(model=self.model, messages=messages, reasoning_effort=self.effort,
                                                max_completion_tokens=8000, **kw)
        u = r.usage
        self.calls.append({"in": u.prompt_tokens, "out": u.completion_tokens, "seconds": round(time.time() - t, 2)})
        return r.choices[0].message.content or ""

    def _ctx(self, msgs):
        c = Ctx()
        ep = self.episode or {}
        c.query, c.user_location, c.current_time = ep.get("query"), ep.get("user_location"), ep.get("current_time")
        c.tools, c.max_steps, c.memory = list(ep.get("tools") or []), MAX_STEPS, self.memory
        hist, tail = [], msgs[N_PREFIX + 1:]
        for i in range(0, len(tail) - 1, 2):
            a = parse_reply(tail[i]["content"]) or {"thought": "", "action": None, "action_input": {}}
            obs = tail[i + 1]["content"]
            if obs.startswith("observation:"):
                obs = obs[len("observation:"):].strip()
            try:
                obs = json.loads(obs)
            except Exception:
                pass
            hist.append({**a, "observation": obs})
        c.history, c.step = hist, len(hist)
        return c

    def generate(self, messages, response_format=None):
        msgs = [{"role": m.role, "content": m.content} for m in messages]
        if not self.mods or self.episode is None or len(msgs) <= N_PREFIX:
            return self._create(msgs, response_format)
        ctx = self._ctx(msgs)
        base = msgs[-1]["content"]
        text = base
        for m in self.mods:
            if "prompt" in m:
                try:
                    new = m["prompt"](text, ctx)
                    if isinstance(new, str) and new.startswith(text):
                        text = new
                    elif new is not None:
                        self.hook_errors.append("prompt: reply does not start with the original text")
                except Exception as e:
                    self.hook_errors.append("prompt: " + repr(e)[:200])
        if len(text) - len(base) > MAX_ADD:
            text = text[:len(base) + MAX_ADD]
        self.added += len(text) - len(base)
        sent = msgs[:-1] + [{"role": msgs[-1]["role"], "content": text}]
        reply = self._create(sent, response_format)
        entry = {"step": ctx.step, "added": text[len(base):], "first_reply": None, "retry_note": None}
        action = parse_reply(reply)
        if action is not None and self.retries < MAX_RETRY_NOTES:
            for m in self.mods:
                if "on_action" not in m:
                    continue
                try:
                    r = m["on_action"](json.loads(json.dumps(action)), ctx)
                except Exception as e:
                    self.hook_errors.append("on_action: " + repr(e)[:200])
                    continue
                if isinstance(r, dict) and isinstance(r.get("retry"), str) and r["retry"].strip():
                    note = r["retry"][:1000]
                    self.retries += 1
                    entry["first_reply"], entry["retry_note"] = reply, note
                    reply = self._create(sent + [{"role": "assistant", "content": reply},
                                                 {"role": "user", "content": "[note before this action is executed] " + note
                                                  + "\nReply again with ONE JSON object in the same format."}],
                                         response_format)
                    break
        self.log.append(entry)
        return reply

    def usage(self):
        tin, tout = sum(c["in"] for c in self.calls), sum(c["out"] for c in self.calls)
        return {"calls": len(self.calls), "in": tin, "out": tout,
                "usd": round(tin / 1e6 * PRICES[0] + tout / 1e6 * PRICES[1], 5),
                "seconds": round(sum(c["seconds"] for c in self.calls), 1)}


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def start_sim(index=0):
    if SIM_PORT_BASE:
        port = SIM_PORT_BASE + index
    else:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    env = dict(os.environ, SERVER_PORT=str(port))
    p = subprocess.Popen([sys.executable, "-m", "src.simulator.api.app"], cwd=SRC, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import requests
    for _ in range(120):
        try:
            if requests.get(f"http://{SIM_HOST}:{port}/api/__health__", timeout=2).ok:
                return p, f"http://{SIM_HOST}:{port}/api"
        except Exception:
            pass
        time.sleep(0.5)
    p.kill()
    raise RuntimeError("simulator did not start")


def stop_sim(p):
    if p is None:
        return
    try:
        p.terminate()
        p.wait(timeout=5)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def worker(job):
    tag, episodes, model_name, effort, spent, budget, lock, mod_paths, index = job
    os.chdir(SRC)
    from src.pipelines.episode_evaluation.runner import run_single_config
    from src.agents.strategies.base import AgentExecutionError
    from src.agents.tools import TOOL_REGISTRY
    mods = load_modules(mod_paths)
    agent = Model(model_name, effort, mods)
    judge = Model(JUDGE_MODEL, JUDGE_EFFORT)
    out_dir = os.path.join(OUT, tag)
    os.makedirs(os.path.join(out_dir, "episodes"), exist_ok=True)
    signal.signal(signal.SIGALRM, _alarm)
    sim, base = None, None
    rows = []
    for ep in episodes:
        with lock:
            over = budget and spent.value >= budget
        if over:
            rows.append({"file": ep["file"], "group": ep["group"], "home": ep["home"], "status": "not_run_budget"})
            continue
        cfg = os.path.join(SRC, "data", "benchmark", ep["file"])
        e = json.load(open(cfg))
        info = {"query": e["query"], "user_location": e.get("user_location"),
                "current_time": e["initial_home_config"].get("base_time"), "tools": sorted(TOOL_REGISTRY)}
        t0, record, end, error, tries, usd_lost = time.time(), None, "ok", None, 0, 0.0
        while tries < MAX_TRIES:
            tries += 1
            agent.reset(info)
            judge.reset(None)
            try:
                if sim is None or sim.poll() is not None:
                    sim, base = start_sim(index)
                signal.alarm(EPISODE_TIMEOUT)
                record = run_single_config(cfg_path=cfg, base_url=base, timeout=60.0, max_steps=MAX_STEPS,
                                           agent_strategy="react", main_llm=agent, judge_llms=[judge, judge, judge])
                signal.alarm(0)
                end, error = "ok", None
                break
            except AgentExecutionError as ex:
                signal.alarm(0)
                end, error = "agent_error", str(ex)[:300]
                break
            except Timeout:
                end, error = "timeout", f"{EPISODE_TIMEOUT}s"
                stop_sim(sim)
                sim = None
                break
            except Exception as ex:
                signal.alarm(0)
                end, error = "infra_error", (repr(ex) + " | " + traceback.format_exc()[-400:])[:800]
                usd_lost += agent.usage()["usd"] + judge.usage()["usd"]
                stop_sim(sim)
                sim = None
                time.sleep(3)
        ua, uj = agent.usage(), judge.usage()
        ev = (record or {}).get("evaluation_result") or {}
        score = ev.get("score")
        if end == "infra_error":
            usd_lost -= ua["usd"] + uj["usd"]  # the last attempt is counted below
        row = {"file": ep["file"], "group": ep["group"], "home": ep["home"], "status": "run", "end": end, "error": error,
               "tries": tries, "success": 1 if score == 1 else 0, "score": score, "eval_error": ev.get("error_type"),
               "judge": ev.get("judge"), "steps": len((record or {}).get("steps") or []) or len(agent.calls),
               "agent_calls": ua["calls"], "retry_notes": agent.retries, "added_chars": agent.added,
               "n_hook_errors": len(agent.hook_errors), "hook_errors": agent.hook_errors[:5],
               "in_tokens": ua["in"], "out_tokens": ua["out"], "usd_agent": ua["usd"], "usd_judge": uj["usd"],
               "usd": round(ua["usd"] + uj["usd"] + usd_lost, 5), "llm_seconds": ua["seconds"],
               "seconds": round(time.time() - t0, 1), "model": model_name, "effort": effort,
               "modules": [os.path.basename(p) for p in (mod_paths or "").split(",") if p]}
        with lock:
            spent.value += row["usd"]
        if record is not None:
            record["hook_log"] = agent.log
            record["row"] = row
            json.dump(record, open(os.path.join(out_dir, "episodes", ep["file"]), "w"), ensure_ascii=False)
        else:
            json.dump({"row": row, "query": e["query"], "hook_log": agent.log},
                      open(os.path.join(out_dir, "episodes", ep["file"]), "w"), ensure_ascii=False)
        with lock:
            with open(os.path.join(out_dir, "rows.jsonl"), "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        print(f"{ep['file']:38s} {end:11s} score {score} steps {row['steps']:2d} ${row['usd']:.4f} {row['seconds']:.0f}s",
              flush=True)
    stop_sim(sim)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--module", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=1.0, help="USD (estimate); no new episode starts above it")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()
    eps = json.load(open(args.episodes))
    out_dir = os.path.join(OUT, args.tag)
    if os.path.exists(os.path.join(out_dir, "rows.jsonl")):
        sys.exit(f"{out_dir}/rows.jsonl exists; choose another tag")
    os.makedirs(out_dir, exist_ok=True)
    mods = ",".join(os.path.abspath(p) for p in args.module.split(",") if p)
    load_modules(mods)  # fail early
    mgr = mp.Manager()
    spent, lock = mgr.Value("d", 0.0), mgr.Lock()
    n = min(args.workers, len(eps))
    jobs = [(args.tag, eps[k::n], args.model, args.effort, spent, args.budget, lock, mods, k) for k in range(n)]
    t0 = time.time()
    with mp.Pool(n) as pool:
        rows = [r for part in pool.map(worker, jobs) for r in part]
    run = [r for r in rows if r["status"] == "run"]
    ok = sum(r["success"] for r in run)
    print(f"\n{args.tag}: {ok}/{len(run)} = {100 * ok / max(1, len(run)):.1f}%  not run {len(rows) - len(run)}  "
          f"${sum(r['usd'] for r in run):.3f}  wall {time.time() - t0:.0f}s  "
          f"ends {dict((k, sum(1 for r in run if r['end'] == k)) for k in sorted({r['end'] for r in run}))}")
