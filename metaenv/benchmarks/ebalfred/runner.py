"""EB-ALFRED (EmbodiedBench) with the official planner, prompts and environment; the model is called through metaenv.llm.

    EB_OUT=<output root> EB_DISPLAY=<X display number> python runner.py <tag> --episodes <split.json> \
        [--module l1.py,l2.py] [--workers 12] [--budget 1.0]
Episodes: a JSON list of [subset, index]. Output: $EB_OUT/<tag>/rows.jsonl (one row per episode),
$EB_OUT/<tag>/<subset>_<index>/steps.jsonl (one line per planner call), images under $EB_OUT/<tag>/running/.
Episodes that already have a row in rows.jsonl are not run again.

Official and unchanged: EBAlfEnv (scene restored from the ALFRED trial, the high-level skills find / pick up / put down /
drop / open / close / turn on / turn off / slice, 30 steps, at most 10 invalid actions, success = ALFRED goal conditions),
VLMPlanner (alfred_system_prompt, 10 text examples, per-step prompt, JSON reply, json_to_action), the settings in the
evaluator (one 500x500 first-person image per call, no chat history, action history with environment feedback), and the
episode loop of eb_alfred_evaluator.evaluate (a plan is executed skill by skill and stops at the first invalid one).

Compatibility fixes (the same for every run through this file; upstream itself is not patched):
 1. remote_model.py imports anthropic, google.generativeai, lmdeploy and custom_model.py imports torch at module level.
    They are not needed for an OpenAI model and are replaced by empty stubs instead of being installed.
 2. The model is called through metaenv.llm (make_client) with reasoning_effort. The official _call_gpt sends temperature=0
    and max_tokens to any model not named gpt-5*; gpt-6-luna is a reasoning model, so temperature is not sent. The
    response_format (json_schema, vlm_generation_guide) is the official one. max_completion_tokens=4096 (the official
    limit) is handed to the client, but metaenv.llm does not forward it on the chat-completions route (neither did the
    client of the paper's runs), so no output limit is sent; no reply was truncated in the paper's runs.
 3. Bounded retries: MAX_ERRORS consecutive exceptions or EPISODE_TIMEOUT seconds end the episode as a failure with
    status "error" / "timeout" (the official loop sleeps 30 s and retries forever).
 4. X display: AI2-THOR 2.1.0 needs GLX. The display number comes from EB_DISPLAY (an Xvfb started by pipeline.py, or
    any X server you name) instead of the constant '1' with an Xorg started by root.
 5. thor_connector.py loads /usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf (only used to draw on debug images);
    if the file is missing, PIL's default font is used.
 6. A simulator failure restarts the episode from scratch in a new simulator, at most MAX_ENV_TRIES times; after that
    the row has status "env_error".
 7. The official code counts an out-of-range first action id or an unparsable reply as an invalid action and asks again;
    kept. numpy is seeded per episode.
 8. AI2-THOR 2.1.0 keeps its simulator build under ~/.ai2thor. If AI2THOR_HOME is set, that directory is used instead
    (scripts/setup/ebalfred.sh downloads the build there with `python runner.py --fetch-simulator`).
    AI2-THOR takes a shared file lock on the build when it starts, which fails if that directory is on NFS; with
    AI2THOR_HOME set, a failed lock is ignored (the lock only protects the build from another AI2-THOR version
    pruning it, and this directory holds one build).
Logged for analysis only, never shown to the agent or to a module: task progress (goal conditions met), the ALFRED
task type, success.

Module hooks (--module a.py,b.py; all optional; standard library only; a hook that raises is skipped and counted):
    prompt(text, ctx) -> str
        The text sent with the image at each planner call. The result must contain the original text; a module may add
        at most MAX_ADD characters.
    on_plan(plan, ctx) -> None | list | {"retry": note}
        Called with the list of skill ids the LLM returned. A list replaces the plan only if it is a non-empty
        subsequence of it (a module may drop skills, never add or choose one). {"retry": note}: the LLM is asked once
        more at this call, with the note and the same image (one more LLM call).
ctx: instruction, actions (the skill names of this scene; the index is the skill id), step (skills executed so far),
     max_steps (30), invalid (invalid actions so far), max_invalid (10), call (1-based), history (one dict per earlier
     call: reply = the LLM's JSON as a dict, planned, kept, executed = [{action_id, action, ok, feedback}]), memory
     (dict for this episode). A module gets what the agent gets: no object positions, no goal conditions, no progress,
     no success signal, no simulator state.

Settings read from the environment (pipeline.py sets them from configs/ebalfred.yaml; the defaults are the paper's):
EB_MAX_STEPS 30, EB_MAX_INVALID 10, EB_RESOLUTION 500, EB_EPISODE_TIMEOUT 1200, EB_MAX_ERRORS 3, EB_MAX_ENV_TRIES 3,
METAENV_PRICES "0.10,0.50".
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
import traceback
import types
import zlib

OUT = os.environ.get("EB_OUT") or os.path.join(os.getcwd(), "out")
PRICES = tuple(float(x) for x in os.environ.get("METAENV_PRICES", "0.10,0.50").split(","))  # USD per 1M input / output tokens: an estimate, not the bill
MAX_STEPS = int(os.environ.get("EB_MAX_STEPS", 30))            # upstream EBAlfEnv._max_episode_steps
MAX_INVALID = int(os.environ.get("EB_MAX_INVALID", 10))        # upstream EBAlfEnv._max_invalid_actions
RESOLUTION = int(os.environ.get("EB_RESOLUTION", 500))
MAX_ERRORS = int(os.environ.get("EB_MAX_ERRORS", 3))
MAX_ENV_TRIES = int(os.environ.get("EB_MAX_ENV_TRIES", 3))
EPISODE_TIMEOUT = int(os.environ.get("EB_EPISODE_TIMEOUT", 1200))
MAX_COMPLETION_TOKENS = 4096
MAX_ADD = 3000
HOOKS = ("prompt", "on_plan")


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


def is_subsequence(new, old):
    it = iter(old)
    return len(new) > 0 and all(any(x == y for y in it) for x in new)


def stub_unused_imports():
    for name in ("anthropic", "google", "google.generativeai", "lmdeploy", "torch"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["google"].generativeai = sys.modules["google.generativeai"]
    for attr in ("pipeline", "GenerationConfig", "PytorchEngineConfig"):
        setattr(sys.modules["lmdeploy"], attr, None)


class Model:
    """Stands in for embodiedbench.planner.remote_model.RemoteModel (fix 2)."""

    def __init__(self, model, effort):
        from metaenv.llm import make_client
        from embodiedbench.planner.planner_config.generation_guide import vlm_generation_guide
        self.model, self.effort = model, effort
        self.client = make_client(timeout=120, max_retries=2, tag="ebalfred")
        self.response_format = dict(type="json_schema", json_schema=dict(name="embodied_planning", schema=vlm_generation_guide))
        self.calls = []

    def respond(self, messages):
        parts = [c for m in messages if not isinstance(m["content"], str) for c in m["content"]]
        n_img = sum(1 for c in parts if c["type"] == "image_url")
        img_bytes = sum(len(c["image_url"]["url"]) for c in parts if c["type"] == "image_url")
        t = time.time()
        r = self.client.chat.completions.create(model=self.model, messages=messages, reasoning_effort=self.effort,
                                                max_completion_tokens=MAX_COMPLETION_TOKENS, response_format=self.response_format)
        u = r.usage
        det = getattr(u, "completion_tokens_details", None)
        pdet = getattr(u, "prompt_tokens_details", None)
        self.calls.append({"in": u.prompt_tokens, "out": u.completion_tokens,
                           "reasoning": getattr(det, "reasoning_tokens", None),
                           "cached": getattr(pdet, "cached_tokens", None), "images": n_img, "image_b64_chars": img_bytes,
                           "effort": self.effort, "seconds": round(time.time() - t, 2),
                           "finish": r.choices[0].finish_reason})
        return r.choices[0].message.content or ""


def gpu_peak(stop, out):
    while not stop.is_set():
        try:
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout
            for line in q.splitlines():
                pid, mem = [x.strip() for x in line.split(",")]
                if int(pid) in out["pids"]:
                    out["gpu_mib"] = max(out["gpu_mib"], int(mem))
            import psutil
            rss = 0
            for pid in out["pids"]:
                try:
                    rss += psutil.Process(pid).memory_info().rss
                except Exception:
                    pass
            out["rss_mib"] = max(out["rss_mib"], rss // 2 ** 20)
        except Exception:
            pass
        stop.wait(2)


def sim_error(e):
    return isinstance(e, (TimeoutError, BrokenPipeError, ConnectionError)) or "AI2-THOR" in repr(e) or \
        "Error encountered when running action" in repr(e)


def thor_home():
    """Fix 8: keep the AI2-THOR build under $AI2THOR_HOME instead of ~/.ai2thor."""
    home = os.environ.get("AI2THOR_HOME")
    if home:
        import ai2thor.controller
        ai2thor.controller.Controller.base_dir = lambda self: home
        if not getattr(ai2thor.controller.Controller, "_safe_lock", False):
            lock = ai2thor.controller.Controller.lock_release

            def lock_release(self):  # a shared flock on a write-only file fails on NFS; the lock only guards pruning
                try:
                    lock(self)
                except OSError:
                    self.lock_file = None
            ai2thor.controller.Controller.lock_release, ai2thor.controller.Controller._safe_lock = lock_release, True


def setup_imports():
    stub_unused_imports()
    from PIL import ImageFont
    if not getattr(ImageFont, "_safe", False):
        tt = ImageFont.truetype

        def safe(font=None, size=10, *a, **k):
            try:
                return tt(font, size, *a, **k)
            except OSError:
                return ImageFont.load_default()
        ImageFont.truetype, ImageFont._safe = safe, True
    thor_home()
    import embodiedbench.envs.eb_alfred.EBAlfEnv as E
    E.X_DISPLAY = os.environ.get("EB_DISPLAY", "1")
    return E


def kill_env(env):
    if env is None:
        return
    pid = getattr(env.env, "unity_pid", None)  # AI2-THOR 2.1.0 keeps the pid on the controller
    try:
        env.close()
    except Exception:
        pass
    try:
        if pid:
            os.kill(pid, 9)
    except Exception:
        pass


def make_planner(E, vlm_planner, env, subset, model_name):
    import embodiedbench.evaluator.eb_alfred_evaluator as ev
    examples = json.load(open(ev.exploration_example_path if subset == "long_horizon" else ev.example_path))
    return vlm_planner.VLMPlanner(model_name, "remote", env.language_skill_set, ev.system_prompt, examples, n_shot=10,
                                  obs_key="head_rgb", chat_history=0, language_only=0, use_feedback=1, multistep=0, tp=1)


def run_group(job):
    tag, subset, indexes, model_name, effort, spent, budget, lock, mod_paths = job
    mods = load_modules(mod_paths)
    root = os.path.join(OUT, tag)
    os.makedirs(root, exist_ok=True)
    os.chdir(root)  # the env writes images to ./running/eb_alfred/<exp_name>
    E = setup_imports()
    import numpy as np
    import embodiedbench.planner.vlm_planner as vlm_planner
    model = Model(model_name, effort)
    vlm_planner.RemoteModel = lambda *a, **k: model
    rows, env, planner = [], None, None
    for index in indexes:
        with lock:
            over = budget and spent.value >= budget
        if over:
            rows.append({"subset": subset, "index": index, "status": "not_run_budget"})
            continue
        row, env_errors, usd_lost = None, [], 0.0
        for attempt in range(MAX_ENV_TRIES):
            stop = threading.Event()
            try:
                t0 = time.time()
                init_s = 0.0
                if env is None:
                    env = E.EBAlfEnv(eval_set=subset, exp_name=f"{subset}_w{os.getpid()}", selected_indexes=[index], resolution=RESOLUTION)
                    env._max_episode_steps, env._max_invalid_actions = MAX_STEPS, MAX_INVALID  # upstream constants: 30, 10
                    init_s = round(time.time() - t0, 1)
                    planner = make_planner(E, vlm_planner, env, subset, model_name)
                else:  # same simulator, next task of the subset
                    env.dataset = [env._load_dataset(subset)[index]]
                    env.selected_indexes = [index]
                    env.number_of_episodes, env._current_episode_num = 1, 0
                peak = {"pids": [os.getpid()] + ([env.env.unity_pid] if getattr(env.env, "unity_pid", None) else []), "gpu_mib": 0, "rss_mib": 0}
                threading.Thread(target=gpu_peak, args=(stop, peak), daemon=True).start()
                row = episode(env, planner, model, subset, index, root, np, mods)
                row.update(init_seconds=init_s, peak_gpu_mib=peak["gpu_mib"], peak_rss_mib=peak["rss_mib"])
            except Exception as e:
                row = {"subset": subset, "index": index, "status": "env_error", "success": 0.0, "usd": 0.0,
                       "error": repr(e)[:300] + " | " + traceback.format_exc()[-300:]}
            finally:
                stop.set()
            if row["status"] != "env_error":
                break
            kill_env(env)
            env = None
            env_errors.append(row.get("error", ""))
            usd_lost += row.get("usd", 0.0)
        row.update(model=model_name, effort=effort, modules=mod_paths or "", env_restarts=len(env_errors) - (row["status"] == "env_error"),
                   env_errors=env_errors, usd_restarted=round(usd_lost - (row["usd"] if row["status"] == "env_error" else 0), 5))
        with lock:
            spent.value += row["usd"] + row["usd_restarted"]
            with open(os.path.join(root, "rows.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(f"[{subset} {index}] {row.get('task_type')} success={row['success']} progress={row.get('progress')} "
              f"steps={row.get('env_steps')} calls={row.get('planner_calls')} invalid={row.get('invalid_actions')} "
              f"usd={row['usd']} {row.get('seconds')}s {row['status']} end={row.get('end')}", flush=True)
    kill_env(env)
    return rows


def episode(env, planner, model, subset, index, root, np, mods=()):
    np.random.seed(zlib.crc32(f"{subset}/{index}".encode()))
    d = os.path.join(root, f"{subset}_{index}")
    os.makedirs(d, exist_ok=True)
    steps_f = open(os.path.join(d, "steps.jsonl"), "w")
    t0 = time.time()
    obs = env.reset()
    reset_s = round(time.time() - t0, 2)
    img_path = env.save_image(obs)
    instruction = env.episode_language_instruction
    task = env.dataset[0]["task"]
    planner.reset()
    planner.set_actions(env.language_skill_set)
    model.calls = []
    done, errors, status, info, env_error, end = False, 0, "ok", {}, "", ""
    invalid = bad_reply = empty_plan = truncated = 0
    progress = 0.0
    ctx = Ctx()
    ctx.instruction, ctx.actions, ctx.step, ctx.max_steps = instruction, list(env.language_skill_set), 0, env._max_episode_steps
    ctx.invalid, ctx.max_invalid, ctx.call, ctx.history, ctx.memory = 0, env._max_invalid_actions, 0, [], {}
    hook_errors, retry, n_retries, n_filtered, seen = [], {"note": None, "plan": None}, 0, 0, {}
    if not hasattr(planner, "_official_process_prompt"):
        planner._official_process_prompt = planner.process_prompt

    def process_prompt(user_instruction, prev_act_feedback=[]):
        base = planner._official_process_prompt(user_instruction, prev_act_feedback=prev_act_feedback)
        text = base
        for m in mods:
            if m.get("prompt"):
                try:
                    r = m["prompt"](text, ctx)
                    if not isinstance(r, str) or r == text:
                        continue
                    if text not in r or len(r) - len(text) > MAX_ADD:
                        hook_errors.append(f"prompt: result dropped (original text missing or more than {MAX_ADD} characters added)")
                        continue
                    text = r
                except Exception:
                    hook_errors.append("prompt: " + traceback.format_exc()[-400:])
        if retry["note"]:
            text += (f"\n\nNOT EXECUTED YET. You proposed the plan {retry['plan']}.\n{retry['note']}\n"
                     "Give the plan to execute (the same or another), in the same JSON format.")
        seen["base"], seen["text"] = base, text
        return text
    planner.process_prompt = process_prompt
    # the loop below is eb_alfred_evaluator.evaluate, with the bounds of fix 3 and the logging added
    while not done:
        if time.time() - t0 > EPISODE_TIMEOUT:
            status = "timeout"
            break
        try:
            n_before = len(model.calls)
            ctx.call += 1
            action, reasoning = planner.act(img_path, instruction)
            added = seen["text"][len(seen["base"]):] if seen["text"].startswith(seen["base"]) else seen["text"]
            first_plan, note, llm_plan = None, None, None
            if type(action) == list:
                for m in mods:
                    if not m.get("on_plan"):
                        continue
                    try:
                        r = m["on_plan"](list(action), ctx)
                    except Exception:
                        hook_errors.append("on_plan: " + traceback.format_exc()[-400:])
                        continue
                    if isinstance(r, dict) and r.get("retry") and note is None:
                        note, first_plan = str(r["retry"])[:1500], list(action)
                        n_retries += 1
                        retry["note"] = note
                        retry["plan"] = [f"{a}: {ctx.actions[a]}" for a in action]
                        try:
                            a2, r2 = planner.act(img_path, instruction)
                        finally:
                            retry["note"] = None
                        if type(a2) == list:
                            action, reasoning = a2, r2
                    elif isinstance(r, list) and r != action:
                        if is_subsequence(r, action):
                            llm_plan = llm_plan or list(action)
                            action = list(r)
                            n_filtered += 1
                        else:
                            hook_errors.append("on_plan: result dropped (not a non-empty subsequence of the LLM's plan)")
            call = model.calls[-1] if len(model.calls) > n_before else {}
            truncated += call.get("finish") == "length"
            executed = []
            if action == -2:  # empty plan: the official loop stops the episode here
                empty_plan, end = 1, "empty_plan"
                steps_f.write(json.dumps({"call": ctx.call, "planned": [], "executed": [], "added": added, "reply": reasoning, "usage": call}) + "\n")
                break
            if action == -1:
                bad_reply += 1
                env._cur_invalid_actions += 1
                steps_f.write(json.dumps({"call": ctx.call, "planned": None, "executed": [], "added": added, "reply": reasoning, "usage": call}) + "\n")
                ctx.invalid = env._cur_invalid_actions
                ctx.history.append({"reply": {}, "planned": None, "kept": None, "executed": []})
                if env._cur_invalid_actions >= env._max_invalid_actions:
                    end = "max_invalid"
                    break
                continue
            plan = action if type(action) == list else [action]
            for a in plan[:min(env._max_episode_steps - env._current_step, len(plan))]:
                obs, reward, done, info = env.step(a, reasoning=reasoning)
                planner.update_info(info)
                img_path = env.save_image(obs)
                progress = info["task_progress"]
                executed.append({"action_id": a, "action": env.language_skill_set[a], "ok": bool(info["last_action_success"]),
                                 "feedback": info["env_feedback"], "progress": round(progress, 2),
                                 "image": os.path.relpath(img_path, root)})
                invalid += not info["last_action_success"]
                if done or not info["last_action_success"]:
                    break
            try:
                reply = json.loads(reasoning)
            except Exception:
                reply = {}
            ctx.step, ctx.invalid = env._current_step, env._cur_invalid_actions
            ctx.history.append({"reply": reply, "planned": llm_plan or plan, "kept": plan,
                                "executed": [{k: e[k] for k in ("action_id", "action", "ok", "feedback")} for e in executed]})
            steps_f.write(json.dumps({"call": ctx.call, "planned": llm_plan or plan, "kept": plan,
                                      "planned_names": [env.language_skill_set[a] for a in (llm_plan or plan)],
                                      "retry_note": note, "retry_first": first_plan, "added": added,
                                      "executed": executed, "reply": reasoning, "usage": call}) + "\n")
            steps_f.flush()
            errors = 0
        except Exception as e:
            errors += 1
            steps_f.write(json.dumps({"error": repr(e)[:500], "trace": traceback.format_exc()[-800:]}) + "\n")
            steps_f.flush()
            if sim_error(e) or "thor" in traceback.format_exc().lower():
                status, env_error = "env_error", repr(e)[:300]
                break
            if errors >= MAX_ERRORS:
                status = "error"
                break
            time.sleep(1)
    steps_f.close()
    planner.process_prompt = planner._official_process_prompt
    success = float(info.get("task_success", 0.0)) if status == "ok" else 0.0
    if not end and status == "ok":
        end = "success" if success else "max_invalid" if env._cur_invalid_actions >= env._max_invalid_actions else "max_steps"
    tin, tout = sum(c["in"] for c in model.calls), sum(c["out"] for c in model.calls)
    return {"subset": subset, "index": index, "task": task, "task_type": task.split("-")[0],
            "scene": int(task.split("/")[0].split("-")[-1]), "instruction": instruction, "status": status, "error": env_error,
            "end": end, "retries": n_retries, "plans_filtered": n_filtered,
            "n_hook_errors": len(hook_errors), "hook_errors": hook_errors[:5], "success": success, "progress": round(progress, 2), "env_steps": env._current_step,
            "planner_calls": len(model.calls), "n_actions_available": len(env.language_skill_set),
            "actions": list(env.language_skill_set),
            "json_errors": planner.output_json_error, "bad_replies": bad_reply, "empty_plan": empty_plan,
            "invalid_actions": int(invalid), "truncated_replies": int(truncated),
            "in_tokens": tin, "out_tokens": tout,
            "reasoning_tokens": sum(c["reasoning"] or 0 for c in model.calls),
            "cached_tokens": sum(c["cached"] or 0 for c in model.calls),
            "images_sent": sum(c["images"] for c in model.calls),
            "usd": round(tin / 1e6 * PRICES[0] + tout / 1e6 * PRICES[1], 5),
            "llm_seconds": round(sum(c["seconds"] for c in model.calls), 1),
            "reset_seconds": reset_s, "seconds": round(time.time() - t0, 1)}


def fetch_simulator():
    """Download the AI2-THOR 2.1.0 build (thor-201909061227-Linux64, 390 MB) into $AI2THOR_HOME; no display needed."""
    thor_home()
    import ai2thor.controller
    c = ai2thor.controller.Controller()
    c.download_binary()
    print("AI2-THOR build:", c.executable_path())


if __name__ == "__main__":
    if sys.argv[1:] == ["--fetch-simulator"]:
        fetch_simulator()
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--module", default="")
    ap.add_argument("--budget", type=float, default=1.0, help="USD (estimate); no new episode starts above it")
    args = ap.parse_args()
    eps = json.load(open(args.episodes))
    root = os.path.join(OUT, args.tag)
    done = set()
    if os.path.exists(os.path.join(root, "rows.jsonl")):
        done = {(r["subset"], r["index"]) for r in map(json.loads, open(os.path.join(root, "rows.jsonl")))}
    groups = {}
    for s, i in eps:
        if (s, i) not in done:
            groups.setdefault(s, []).append(i)
    m = mp.Manager()
    spent, lock = m.Value("d", 0.0), m.Lock()
    mods = ",".join(os.path.abspath(p) for p in args.module.split(",") if p)
    per = max(1, -(-args.workers // max(1, len(groups))))
    jobs = [(args.tag, s, idx[k::per], args.model, args.effort, spent, args.budget, lock, mods)
            for s, idx in groups.items() for k in range(per) if idx[k::per]]
    t0 = time.time()
    with mp.get_context("spawn").Pool(max(1, min(args.workers, len(jobs) or 1))) as pool:
        rows = [r for g in pool.map(run_group, jobs, chunksize=1) for r in g]
    ran = [r for r in rows if "success" in r]
    if ran:
        print(f"{args.tag}: {sum(r['success'] for r in ran):.0f}/{len(ran)} success, usd {sum(r['usd'] for r in ran):.3f}, "
              f"wall {time.time() - t0:.0f}s, not run {len(rows) - len(ran)}")
