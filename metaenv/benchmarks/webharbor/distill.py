"""Experience records from SOURCE-fold sites (tasks and verifier outcomes visible), for transfer to target sites.

On a source site the tasks and their check results are visible. On a target site the optimizer may explore, but
never sees the real tasks or any score. What a source site can give a target site is therefore what the target
site's optimizer cannot find out by itself:
  - which kinds of tasks users bring to this kind of site,
  - where the fixed agent fails on them and why (from check results),
  - which adapter changes helped, which did not, and what was still missing.

One record per source site, written by an LLM analyst from data that already exists (no new agent runs):
the tasks, the unadapted run and the run with the site's no-experience adapter (trajectories + check results).

    python distill.py --sites megabus ryanair ... --out <run>/experience/records --model gpt-6-luna   # one <site>.json each
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metaenv.llm import make_client

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import results as analyze  # noqa: E402
from paths import EPISODES, OUT, SOURCE, SPLITS  # noqa: E402

DOMAINS = json.loads((SPLITS / "site_domains.json").read_text())


def episode_path(site):
    """The no-experience episode of a site (explorer.py without --experience-text)."""
    return EPISODES / f"{site}_noexp" / "episode.json"

INFRA = re.compile(r"^(trajectory_|all_urls|screenshots|final_answer_nonempty|seed_|task_id|start_url|db_state$)")

SYSTEM = """You analyse how a fixed AI web agent performed on one website, to produce an experience record that
will later help someone adapt OTHER, similar websites for the same agent without seeing those websites' tasks.

The agent: an LLM that each turn sees the DOM text of the visible viewport and picks one browser action (click,
input, scroll, navigate, ...), at most 15 steps per task, then gives a final answer. An "adapter" adds typed actions
(e.g. a search that applies filters through the site's own URL parameters) and guidance text to the agent's prompt.

You are given, for one website: what an explorer wrote about the site, the tasks users gave, and for each task the
verifier's check results for the unadapted agent and for the agent with this site's adapter, with short
trajectories. Checks named answer_* test the final answer; visited_*/nav_* test that required pages were opened;
others test the site's stored state (cart, bookings, saved items).

Write the record as JSON with exactly these keys:
- "site_type": one sentence: what kind of website this is and its main workflows, in terms that would also describe
  similar websites (no brand names).
- "workflow_patterns": list of short generic pattern names present on this site, e.g. "keyword search + sidebar
  filters", "date-based availability search", "multi-step booking form", "cart/basket", "account-only pages",
  "long reference pages", "comparison across detail pages", "calculator/quote form".
- "task_families": list of {"family": generic name, "what_users_ask": one sentence without site-specific values,
  "share": fraction of the tasks, "example": one task shortened}.
- "what_the_checks_require": list of concrete requirements that decided pass/fail and that an agent could not guess
  from the task text alone (e.g. "the answer must state the price including the booking fee", "the item must be
  left in the cart", "the filtered results page must actually be opened"). Generic wording, no site-specific values.
- "failure_modes": list of {"failure": what the agent did wrong, "why": cause in the site or the agent, "families":
  which task families, "frequency": share of failed tasks, "fixed_by_adapter": true/false/"partly"}.
- "adapter_effect": {"helped": [what in the adapter helped and on which families], "did_not_help": [...],
  "unused": [actions the agent rarely called and why], "still_missing": [what an adapter for this site should
  have had: actions or guidance, each tied to a failure mode]}.
- "lessons": list of {"applies_when": the site/workflow condition under which this lesson transfers, "do": a concrete
  recommendation for the adapter (an action to build, or a sentence of guidance to put in the agent's prompt),
  "evidence": which tasks/families support it, "expected_value": "high" | "medium" | "low"}.
  Lessons must be specific and actionable, grounded in the check results, and phrased for a DIFFERENT website of
  the same kind. Do not include values, names or answers from this website.
Output only the JSON object."""


def domain_of(site):
    for key, d in DOMAINS.items():
        if not key.startswith("_") and isinstance(d, dict) and site in d.get("sites", []):
            return key
    return "other"


def traj_line(run_dir, tid, adapter_actions, max_steps=15):
    p = Path(run_dir) / tid.replace(" ", "_") / "trajectory.json"
    if not p.exists():
        return "(no trajectory)"
    t = json.loads(p.read_text())
    parts = []
    for s in t.get("steps", [])[:max_steps]:
        url = "/" + s.get("url", "").split("//", 1)[-1].split("/", 1)[-1][:50]
        a = s["action"]
        if a in adapter_actions:
            a = f"ADAPTER:{a}({json.dumps(s.get('params', {}))[:80]})"
        elif a in ("input", "navigate"):
            a = f"{a}({str(s.get('params', {}).get('text') or s.get('params', {}).get('url') or '')[:40]})"
        parts.append(f"{a}@{url}")
    return " > ".join(parts) + f" || end: {t.get('termination_reason')}; answer: {str(t.get('final_answer'))[:160]!r}"


def checks_line(r):
    shown = [(n, ok) for n, ok in r["checks"] if not INFRA.match(n)]
    return ", ".join(f"{n}={'ok' if ok else 'FAIL'}" for n, ok in shown) or "(no task checks)"


def fail_evidence(run_dir, tid, limit=2):
    p = Path(run_dir) / tid.replace(" ", "_") / "verdict.json"
    if not p.exists():
        return ""
    out = []
    for e in json.loads(p.read_text()).get("evidence", []):
        m = re.match(r"\[FAIL\] ([\w-]+): (.*)", str(e), re.S)
        if m and not INFRA.match(m.group(1)):
            out.append(f"{m.group(1)}: {m.group(2)[:140]}")
    return " | ".join(out[:limit])


def site_input(site):
    ep = json.loads(episode_path(site).read_text())
    ev = ep["eval"]
    base_dir, run_dir = OUT / ev["base_runs"][0], OUT / ev["runs"][0]
    base, run = analyze.load(base_dir), analyze.load(run_dir)
    gate = ep.get("gate") or []
    acts = (set(gate[-1]["actions"]) - set(gate[-1]["failing"])) if gate else set()
    rows = [json.loads(l) for l in (SOURCE / "sites" / site / "tasks.jsonl").read_text().splitlines() if l.strip()]
    blocks = []
    for r in rows:
        tid = r["id"]
        b, a = base.get(tid), run.get(tid)
        if not b or not a:
            continue
        blocks.append(
            f"### {tid}\nTASK: {r['ques'][:400]}\n"
            f"UNADAPTED: checks passed {b['check_frac']:.2f}, {b['steps']} steps. {checks_line(b)}\n"
            f"  failed because: {fail_evidence(base_dir, tid) or '-'}\n  trajectory: {traj_line(base_dir, tid, acts)}\n"
            f"WITH ADAPTER: checks passed {a['check_frac']:.2f}, {a['steps']} steps. {checks_line(a)}\n"
            f"  failed because: {fail_evidence(run_dir, tid) or '-'}\n  trajectory: {traj_line(run_dir, tid, acts | {'read_page'})}"[:6000])  # a single task with huge params must not crowd out the others
    head = (f"WEBSITE: {site} (domain: {domain_of(site)})\n\nEXPLORER'S NOTES (written without seeing tasks):\n"
            f"{ep.get('diagnosis', '')[:1500]}\n\nADAPTER BUILT FOR THIS SITE (besides a generic read_page action and a "
            f"site map): {ep.get('intent', '')[:800]}\nActions: {sorted(acts)}\n"
            f"OVERALL: unadapted check pass rate {ev['base_check']:.3f} -> with adapter {ev['check']:.3f} "
            f"({len(blocks)} tasks)\n")
    return head + "\n" + "\n\n".join(blocks)


def parse_json(text):
    i, j = text.find("{"), text.rfind("}")
    return json.loads(text[i:j + 1])


def distill(client, site, out_dir, model, effort):
    f = out_dir / f"{site}.json"
    if f.exists():
        return site, "cached"
    prompt = site_input(site)
    for attempt in range(3):
        r = client.chat.completions.create(model=model, reasoning_effort=effort, max_completion_tokens=24000,
                                           messages=[{"role": "system", "content": SYSTEM},
                                                     {"role": "user", "content": prompt[:120000]}])
        try:
            rec = parse_json(r.choices[0].message.content or "")
            break
        except (ValueError, json.JSONDecodeError):
            rec = None
    if rec is None:
        return site, "FAILED to parse"
    ep = json.loads(episode_path(site).read_text())
    rec.update(site=site, domain=domain_of(site), base_check=ep["eval"]["base_check"], adapter_check=ep["eval"]["check"],
               n_tasks=ep["eval"]["n_tasks"])
    f.write_text(json.dumps(rec, indent=1))
    return site, f"ok ({len(prompt)} chars in, {len(rec.get('lessons', []))} lessons)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = make_client(timeout=600, max_retries=2, tag="distill")
    with ThreadPoolExecutor(args.parallel) as ex:
        for site, msg in ex.map(lambda s: distill(client, s, out_dir, args.model, args.effort), args.sites):
            print(f"{site:28s} {msg}", flush=True)


if __name__ == "__main__":
    main()
