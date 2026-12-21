"""The WebHarbor task agent on host-run sites, with a hard spending cap.

Agent loop follows upstream agent_demo/agent.py (same prompt, action space, and
trajectory format so the upstream verifiers apply). Differences:
  * screenshots are saved for the verifiers but sent to the model only with --vision;
  * reasoning effort is configurable and token usage is logged per step;
  * a cumulative cost ledger aborts new LLM calls once --budget is reached;
  * one added rule: stay on the given website (the upstream prompt lets agents leave
    the local mirror for the live site, which this host can reach);
  * optional agent-side adapter (--adapter, see adapters/): extra actions, a site map,
    and adapter action results shown to the model; raw actions stay available.
    `--adapter none` is the unadapted agent;
  * optional site replicas (--shards) so one site's tasks run in parallel;
  * format retries (--format-retries, default 2): a reply with no parsable JSON action (prose, an empty
    reply, broken JSON) is answered with FORMAT_REMINDER and asked again, instead of ending the task.
    Upstream ends the task on the first such reply. gpt-6-luna often writes its final answer as prose,
    which then lost the answer. Retries are paid and counted in the trajectory (format_retries).

Each task: reset site DB -> start site -> run agent -> snapshot DB -> stop -> verify (upstream's deterministic,
state-based verifier of the task). Sites run in parallel; tasks on the same site run sequentially per replica.

Output: <run>/runs/<tag>/<model>_<effort>_<adapter>/summary.json and, per task, trajectory.json and verdict.json.

    python runner.py --sites gov_uk --per-site 0 --model gpt-6-luna --adapter none --shards 3 --replica-offset 1 \
        --budget 0.6 --tag base_gov_uk_r0
"""

import argparse
import asyncio
import fcntl
import multiprocessing as mp
import os
import signal
import json
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metaenv.llm import make_client, usd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

SOURCE = paths.SOURCE
sys.path.insert(0, str(SOURCE / "agent_demo"))

# A task subprocess gets its own temp directory (METAENV_TASK_TMP, set by run_agent_isolated), removed with the task.
# Set before browser_use is imported: it creates its download and profile directories under the temp directory.
if os.environ.get("METAENV_TASK_TMP"):
    os.environ["TMPDIR"] = tempfile.tempdir = os.environ["METAENV_TASK_TMP"]

import adapters  # noqa: E402
import sites  # noqa: E402
from agent import SYSTEM_PROMPT, execute, parse_action_json, save_screenshot_b64  # noqa: E402
from browser_use import Browser, Tools  # noqa: E402

SITE_RULE = ("- Only operate within the given website (the START URL's host). Never navigate to "
             "any other domain, including the real-world version of this site.\n")
SYSTEM_PROMPT = SYSTEM_PROMPT + SITE_RULE
FORMAT_REMINDER = ("Your last reply was not a valid action. Reply with EXACTLY one JSON object and nothing else: "
                   '{"thought": "...", "action": "<name>", "params": {...}}. If you already have the final answer, '
                   'use the done action and put the answer in params.text.')
TEXT_ONLY_PROMPT = SYSTEM_PROMPT.replace(
    "  2. a screenshot of the same page.\n", "").replace("Each turn you receive:\n  1. a DOM", "Each turn you receive a DOM")


class Ledger:
    """Cumulative spend in a JSON file, shared safely by threads and task subprocesses (flock)."""

    def __init__(self, path, budget):
        self.path, self.budget = Path(path), budget
        self.lock_path = self.path.with_suffix(".lock")

    def _locked(self, update=0.0):
        with open(self.lock_path, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            spent = json.loads(self.path.read_text())["spent"] if self.path.exists() else 0.0
            if update:
                spent += update
                self.path.write_text(json.dumps({"spent": spent}))
            return spent

    @property
    def spent(self):
        return self._locked()

    def add(self, model, usage):
        cost = usd(usage.prompt_tokens, usage.completion_tokens)  # metaenv.llm price table (METAENV_PRICES)
        self._locked(cost)
        return cost

    def exhausted(self):
        return self._locked() >= self.budget


def build_messages(task, start_url, state, history, vision, system, last_result=None, collected=None,
                   dom_char_limit=12000, history_window=5, result_char_limit=10000, collected_char_limit=2500):
    dom = state.dom_state.llm_representation()
    if len(dom) > dom_char_limit:
        dom = dom[:dom_char_limit] + f"\n... (truncated, full length {len(dom)})"
    hist = "\n".join(
        f"  step {h['step']}: action={h['action']} params={h.get('params', {})} thought={h['thought'][:120]}"
        for h in history[-history_window:]) or "  (none)"
    result = ""
    if last_result is not None:
        if len(last_result) > result_char_limit:
            last_result = last_result[:result_char_limit] + "\n... (result truncated)"
        result = f"LAST ACTION RESULT:\n{last_result}\n\n"
    if collected:
        # earlier adapter results stay visible (each clipped), so information already
        # gathered is not lost when the agent moves to another page
        items = [f"[step {c['step']}] {c['action']} {json.dumps(c['params'])}:\n"
                 + (c["text"][:collected_char_limit] + ("\n... (clipped)" if len(c["text"]) > collected_char_limit else ""))
                 for c in collected]
        result = "INFORMATION COLLECTED BY EARLIER ADAPTER ACTIONS:\n" + "\n\n".join(items) + "\n\n" + result
    text = (f"TASK:\n{task}\n\nSTART URL: {start_url}\nCURRENT URL: {state.url}\nPAGE TITLE: {state.title}\n\n"
            f"{result}DOM:\n{dom}\n\nPREVIOUS ACTIONS:\n{hist}\n\nRespond with one JSON action.")
    content = [{"type": "text", "text": text}]
    if vision:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{state.screenshot}"}})
    return [{"role": "system", "content": system},
            {"role": "user", "content": content}]


async def run_agent(client, ledger, row, out, model, effort, max_steps, vision, adapter=None, format_retries=2):
    shots = out / "screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    traj = {"task": row["ques"], "task_id": row["id"], "start_url": row["web"], "model": model,
            "effort": effort, "vision": vision, "max_steps": max_steps,
            "adapter": adapter.name if adapter else None, "steps": [],
            "terminated": False, "termination_reason": None, "final_answer": None,
            "judge_rubric": row.get("judge_rubric", ""), "verifier_path": row.get("verifier_path", ""),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}, "format_retries": 0}
    browser = Browser(headless=True)
    await browser.start()
    tools = Tools()
    try:
        await browser.navigate_to(row["web"])
        system = SYSTEM_PROMPT if vision else TEXT_ONLY_PROMPT
        ctx = {"base_url": row["web"]}
        if adapter:
            site_map = await adapter.discover(browser, row["web"])
            system = system + "\n" + adapter.prompt() + "\n" + site_map + "\n"
            traj["adapter_system_prompt"] = system
        last_result, collected = None, []
        state = await browser.get_browser_state_summary(include_screenshot=True)
        save_screenshot_b64(state.screenshot, shots / "step_000.png")
        for i in range(max_steps):
            if ledger.exhausted():
                traj["termination_reason"] = "budget_exhausted"
                break
            dom = state.dom_state.llm_representation()
            msgs = build_messages(row["ques"], row["web"], state, traj["steps"], vision, system, last_result,
                                  [c for c in collected if c["text"] is not last_result]
                                  if getattr(adapter, "persist_results", False) else None)
            for attempt in range(format_retries + 1):
                resp = client.chat.completions.create(model=model, reasoning_effort=effort, messages=msgs)
                cost = ledger.add(model, resp.usage)
                traj["usage"]["prompt_tokens"] += resp.usage.prompt_tokens
                traj["usage"]["completion_tokens"] += resp.usage.completion_tokens
                traj["usage"]["cost_usd"] += cost
                raw = resp.choices[0].message.content or ""
                try:
                    action, err = parse_action_json(raw), None
                    if not isinstance(action, dict):
                        raise ValueError(f"not a JSON object: {raw[:200]!r}")
                    break
                except Exception as e:
                    err = e
                    if attempt < format_retries and not ledger.exhausted():
                        traj["format_retries"] += 1
                        msgs = msgs + [{"role": "assistant", "content": raw or "(empty reply)"},
                                       {"role": "user", "content": FORMAT_REMINDER}]
                    else:
                        break
            if err is not None:
                traj.update(terminated=True, termination_reason=f"parse_error: {err}", raw_reply=raw)
                break
            name, params = action.get("action", ""), action.get("params", {}) or {}
            step = {"step": i, "url": state.url, "title": state.title, "page_text": dom,
                    "thought": action.get("thought", ""), "action": name, "params": params,
                    "observed_text": dom, "observed_text_before": dom,
                    "screenshot_before": f"step_{i:03d}.png", "screenshot_after": f"step_{i + 1:03d}.png"}
            traj["steps"].append(step)
            if name == "done":
                traj.update(terminated=True, termination_reason="agent_done",
                            final_answer=params.get("text", ""),
                            success_self_report=bool(params.get("success", False)))
                final = await browser.get_browser_state_summary(include_screenshot=True)
                traj["final_url"] = final.url
                traj["final_observed_text"] = final.dom_state.llm_representation()
                step["observed_text_after"], step["url_after"] = traj["final_observed_text"], final.url
                save_screenshot_b64(final.screenshot, shots / f"step_{i + 1:03d}.png")
                break
            last_result = None
            if adapter and name in adapter.actions:
                try:
                    last_result = await adapter.actions[name](browser, params, ctx)
                    step["action_result"] = {"adapter": True, "error": None, "text": last_result[:3000]}
                    if not last_result.startswith("ERROR"):
                        collected.append({"step": i, "action": name, "params": params, "text": last_result})
                except Exception as e:
                    last_result = f"ERROR: adapter action {name} failed: {type(e).__name__}: {e}"
                    step["action_result"] = {"adapter": True, "error": last_result}
            else:
                try:
                    result = await execute(tools, browser, name, params)
                    step["action_result"] = {"error": getattr(result, "error", None),
                                             "extracted_content": (getattr(result, "extracted_content", None) or "")[:500]}
                except Exception as e:
                    step["action_result"] = {"error": f"{type(e).__name__}: {e}"}
            state = await browser.get_browser_state_summary(include_screenshot=True)
            step["observed_text_after"], step["url_after"] = state.dom_state.llm_representation(), state.url
            save_screenshot_b64(state.screenshot, shots / f"step_{i + 1:03d}.png")
        else:
            traj["termination_reason"] = "max_steps"
    finally:
        await browser.stop()
    (out / "trajectory.json").write_text(json.dumps(traj, indent=2))
    return traj


def snapshot_db(src, dst):
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as a, sqlite3.connect(dst) as b:
        a.backup(b)


def verify(row, out):
    vp = SOURCE / row["verifier_path"]
    base = [sys.executable, str(vp), "--run_dir", str(out)]
    for cmd in (base + ["--initial_db", str(out / "initial.db"), "--after_db", str(out / "after.db")], base):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=SOURCE, timeout=300)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
        except (json.JSONDecodeError, IndexError):
            try:
                return json.loads(r.stdout)
            except json.JSONDecodeError:
                last = {"pass": False, "reason": f"verifier error rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}"}
    return last


MIN_FREE_GB = float(os.environ.get("METAENV_MIN_FREE_GB", "20"))


def wait_for_space(path, max_wait=1800):
    """Do not start a task on a nearly full disk: wait for space, then fail loudly. A task that runs out of space
    half-way is scored 0 and looks like an agent failure (2026-11-12)."""
    t0 = time.time()
    while shutil.disk_usage(path).free / 2**30 < MIN_FREE_GB:
        if time.time() - t0 > max_wait:
            raise RuntimeError(f"less than {MIN_FREE_GB:.0f} GB free on the disk of {path}")
        print(f"waiting: less than {MIN_FREE_GB:.0f} GB free on the disk of {path}", file=sys.stderr, flush=True)
        time.sleep(60)


_SPAWN_LOCK = threading.Lock()


def _agent_child(row, out, args, ledger_path):
    """Runs one agent episode in its own process group so a hang can be killed with its browser."""
    os.setsid()
    client = make_client(timeout=120, max_retries=2, tag="task-agent")
    ledger = Ledger(ledger_path, args.budget)
    asyncio.run(run_agent(client, ledger, row, out, args.model, args.effort, args.max_steps, args.vision,
                          adapters.load(args.adapter), args.format_retries))


def run_agent_isolated(row, out, args, ledger):
    """Agent episode in a subprocess with a hard wall-clock limit. Returns the trajectory dict."""
    # A short path: Chrome puts unix sockets under TMPDIR, and socket paths are limited to ~100 characters.
    tmp = tempfile.mkdtemp(prefix="metaenv-")
    try:
        return _run_agent_isolated(row, out, args, ledger, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_agent_isolated(row, out, args, ledger, tmp):
    proc = mp.get_context("spawn").Process(target=_agent_child, args=(row, out, args, str(ledger.path)))
    with _SPAWN_LOCK:  # the child copies os.environ when it starts; site threads start tasks concurrently
        os.environ["METAENV_TASK_TMP"] = tmp
        try:
            proc.start()
        finally:
            del os.environ["METAENV_TASK_TMP"]
    proc.join(args.task_timeout)
    if proc.is_alive():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.join(10)
        return {"termination_reason": f"agent_crash: TimeoutError: exceeded {args.task_timeout}s", "steps": [], "usage": {}}
    if (out / "trajectory.json").exists():
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # stray browser processes, if any
        except ProcessLookupError:
            pass
        return json.loads((out / "trajectory.json").read_text())
    return {"termination_reason": f"agent_crash: child exit code {proc.exitcode}", "steps": [], "usage": {}}


def run_task(site, row, args, client, ledger, out_root, replica=0):
    out = out_root / row["id"].replace(" ", "_")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    sites.start(site, replica)
    row = {**row, "web": sites.url(site, replica)}
    shutil.copy(sites.seed_db(site), out / "initial.db")
    t0 = time.time()
    traj = run_agent_isolated(row, out, args, ledger)
    snapshot_db(sites.instance_db(site, replica), out / "after.db")
    sites.stop(site, replica)
    verdict = verify(row, out) if (out / "trajectory.json").exists() else {"pass": False, "reason": "no trajectory"}
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    if not os.environ.get("KEEP_TASK_ARTIFACTS"):
        # Read once, by the verifier above: the two DB snapshots (initial.db is a copy of the site's seed DB) and
        # the per-step screenshots (the agent is text-only; verifiers only check that they decode). Kept, they
        # were 100 GB of the 106 GB under outputs/ (2026-11-20). trajectory.json and verdict.json stay.
        (out / "initial.db").unlink(missing_ok=True)
        (out / "after.db").unlink(missing_ok=True)
        shutil.rmtree(out / "screenshots", ignore_errors=True)
    res = {"task_id": row["id"], "site": site, "pass": bool(verdict.get("pass")),
           "reason": str(verdict.get("reason", ""))[:300], "steps": len(traj.get("steps", [])),
           "termination": traj.get("termination_reason"), "usage": traj.get("usage", {}),
           "seconds": round(time.time() - t0, 1)}
    return res


def run_site(site, rows, args, client, ledger, out_root, replica=0):
    results = []
    for row in rows:
        for attempt in range(2):
            try:
                wait_for_space(out_root)
                res = run_task(site, row, args, client, ledger, out_root, replica)
            except Exception as e:
                sites.stop(site, replica)
                res = {"task_id": row["id"], "site": site, "pass": False, "reason": f"harness_error: {type(e).__name__}: {e}",
                       "steps": 0, "termination": "harness_error", "usage": {}, "seconds": 0}
            # A crash before the first agent step (browser start, full disk, site did not come up) says nothing
            # about the agent: run the task once more. Scored as 0, such tasks biased whole conditions (2026-11-12).
            infra = res["termination"] == "harness_error" or (
                str(res["termination"]).startswith("agent_crash") and not res["steps"]
                and "TimeoutError" not in str(res["termination"]))
            if not infra:
                break
            res["infra_retry"] = attempt
        print(json.dumps(res), flush=True)
        results.append(res)
    sites.remove_replica(site, replica)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--per-site", type=int, default=0, help="tasks sampled per site; 0 = all")
    ap.add_argument("--task-ids", nargs="*", help="explicit task ids (overrides --per-site)")
    ap.add_argument("--adapter", default="none", help="none | generic | auto.<tag> (a generated adapter)")
    ap.add_argument("--shards", type=int, default=1, help="parallel replicas per site")
    ap.add_argument("--task-timeout", type=float, default=900, help="wall-clock seconds per task")
    ap.add_argument("--replica-offset", type=int, default=0, help="first replica index (keep concurrent runs apart)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--format-retries", type=int, default=2,
                    help="re-asks after a reply with no parsable JSON action (0 = upstream behavior: end the task)")
    ap.add_argument("--budget", type=float, default=5.0, help="USD cap shared across runs via the ledger")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    client = make_client(tag="task-agent")
    (paths.OUT / "ledgers").mkdir(parents=True, exist_ok=True)
    ledger = Ledger(paths.OUT / "ledgers" / f"ledger_{args.tag}.json", args.budget)
    out_root = paths.RUNS / args.tag / f"{args.model}_{args.effort}_{args.adapter}"
    out_root.mkdir(parents=True, exist_ok=True)

    plan = {}
    for site in args.sites:
        rows = [json.loads(l) for l in (SOURCE / "sites" / site / "tasks.jsonl").read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r.get("verifier_path")]
        if args.task_ids:
            rows = [r for r in rows if r["id"] in set(args.task_ids)]
        elif args.per_site:
            rows = random.Random(f"{args.seed}-{site}").sample(rows, min(args.per_site, len(rows)))
        plan[site] = rows
    print(f"budget spent so far: ${ledger.spent:.3f} / ${args.budget}", file=sys.stderr)

    jobs = [(s, rows[k::args.shards], args.replica_offset + k) for s, rows in plan.items() for k in range(args.shards)]
    jobs = [j for j in jobs if j[1]]
    with ThreadPoolExecutor(len(jobs)) as ex:
        futures = [ex.submit(run_site, s, rows, args, client, ledger, out_root, rep) for s, rows, rep in jobs]
        results = [r for f in futures for r in f.result()]

    n = len(results)
    summary = {"model": args.model, "effort": args.effort, "adapter": args.adapter, "vision": args.vision,
               "max_steps": args.max_steps, "format_retries": args.format_retries,
               "n_tasks": n, "success_rate": sum(r["pass"] for r in results) / n,
               "cost_usd": sum(r["usage"].get("cost_usd", 0) for r in results),
               "avg_steps": sum(r["steps"] for r in results) / n,
               "terminations": {t: sum(r["termination"] == t for r in results) for t in {r["termination"] for r in results}},
               "ledger_total_usd": ledger.spent}
    (out_root / "summary.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
