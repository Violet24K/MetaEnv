"""Turn source-site experience records (distill.py) into the experience text a TARGET site's optimizer gets.

The target site's tasks are never used here. The target is described only by its task-free profile: what an
optimizer wrote after exploring it (diagnosis + intent of its no-experience episode).

An LLM reads the target profile and all source records, decides which source sites are related (at most 6) and
which of their lessons apply, and writes a brief for this target (Layer 2: environment-specific experience).

    python brief.py --targets amazon ... --train megabus ... --records <run>/experience/records \\
        --out <run>/experience/briefs --model gpt-6-luna
Writes <out>/<target>.txt (the text) and <out>/<target>.json (what was selected, for analysis).
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metaenv.llm import make_client

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import distill  # noqa: E402

HEADER = """EXPERIENCE FROM TRAINING WEBSITES
On other websites the real user tasks and the verifier's check results were visible, so it is known there what
users asked, where the same fixed agent failed, and what an adapter changed. On THIS website you cannot see tasks
or results. Use the experience as a prior for what users will ask here and where the agent will fail; confirm by
exploring which parts apply to this website, then build the adapter (actions and guidance text) accordingly.
Other websites have their own pages and parameters: transfer the kind of task, failure and fix, not the details."""


def profile(ep):
    """Task-free profile of a site: what its no-experience optimizer wrote after exploring it."""
    txt = f"Diagnosis: {ep.get('diagnosis', '')}\nIntent: {ep.get('intent', '')}"
    return txt[:6000]


def target_profile(site):
    return profile(json.loads(distill.episode_path(site).read_text()))


def fmt_record(rec, name=None, full=True):
    """Text of one record. Site names are not shown (name=None): what transfers is the kind of site."""
    L = [f"## Training website{(' ' + name) if name else ''}: {rec.get('site_type', '')}",
         f"Workflow patterns: {', '.join(rec.get('workflow_patterns', []))}",
         f"Agent's check pass rate there: {rec['base_check']:.2f} unadapted -> {rec['adapter_check']:.2f} with its adapter",
         "What users asked:"]
    for f in rec.get("task_families", []):
        L.append(f"- {f.get('family')} ({f.get('share')}): {f.get('what_users_ask')}")
    L.append("What the checks required (not obvious from the task text):")
    L += [f"- {x}" for x in rec.get("what_the_checks_require", [])]
    L.append("Where the agent failed:")
    for f in rec.get("failure_modes", []):
        L.append(f"- {f.get('failure')} Why: {f.get('why')} (fixed by that site's adapter: {f.get('fixed_by_adapter')})")
    if full:
        ae = rec.get("adapter_effect", {})
        for key, title in (("helped", "Adapter parts that helped"), ("did_not_help", "Did not help"),
                           ("unused", "Unused"), ("still_missing", "Still missing there")):
            if ae.get(key):
                L.append(f"{title}: " + " | ".join(str(x) for x in ae[key]))
    L.append("Lessons:")
    for l in rec.get("lessons", []):
        L.append(f"- [{l.get('expected_value')}] When {l.get('applies_when')}: {l.get('do')}")
    return "\n".join(L)


BRIEF_SYSTEM = """You prepare a brief for an engineer who will adapt ONE new website (the target) for a fixed AI
web agent by writing an agent-side adapter (typed actions plus guidance text in the agent's prompt). The target's
real user tasks are NOT visible. You are given the engineer's task-free notes on the target, and experience records
from training websites where tasks and verifier results were visible.

Decide which training websites are related to the target (same kind of site or shared workflow patterns), and
which of their findings are likely to hold on the target. Then output JSON with exactly these keys:
- "related": list of {"site": training site id, "relatedness": 0-1, "shared": which workflow patterns or task
  kinds it shares with the target} for the related sites only (at most 6, most related first).
- "expected_tasks": list of {"family": ..., "what_users_will_ask": one sentence phrased for the target,
  "from": [training site ids]} : the task kinds users will most likely bring to the target.
- "requirements": list of sentences: what correct completion will probably require beyond the task text.
- "likely_failures": list of {"failure": ..., "from": [site ids]} for the target.
- "recommend": list of {"what": an adapter action to build or a guidance sentence for the agent's prompt, phrased
  for the target, "why": the failure it prevents, "priority": 1-5 (1 = most valuable), "from": [site ids]}.
- "not_worth_it": list of sentences: things that looked attractive but did not help on related sites.
Use only findings supported by the records; prefer findings seen on several related sites. If no training site is
really related, say so in "related" (empty list) and keep only lessons that held across unrelated sites.
Output only the JSON object."""


def llm_json(client, system, user, model, effort):
    for _ in range(3):
        r = client.chat.completions.create(model=model, reasoning_effort=effort, max_completion_tokens=24000,
                                           messages=[{"role": "system", "content": system},
                                                     {"role": "user", "content": user}])
        txt = r.choices[0].message.content or ""
        try:
            return json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def fmt_brief(b):
    L = ["## Brief for this website, compiled from the related training websites"]
    if b.get("related"):
        L.append("Related training websites: " + "; ".join(
            f"{r.get('site')} (relatedness {r.get('relatedness')}: {r.get('shared')})" for r in b["related"]))
    else:
        L.append("No training website is closely related; only lessons that held across unrelated sites are listed.")
    L.append("Tasks users will most likely bring here:")
    L += [f"- {t.get('family')}: {t.get('what_users_will_ask')}" for t in b.get("expected_tasks", [])]
    L.append("What correct completion will probably require beyond the task text:")
    L += [f"- {x}" for x in b.get("requirements", [])]
    L.append("Where the agent will probably fail:")
    L += [f"- {x.get('failure')}" for x in b.get("likely_failures", [])]
    L.append("Recommended for the adapter (1 = most valuable):")
    L += [f"- [{x.get('priority')}] {x.get('what')} (prevents: {x.get('why')})"
          for x in sorted(b.get("recommend", []), key=lambda x: x.get("priority", 9))]
    if b.get("not_worth_it"):
        L.append("Not worth building: " + " | ".join(b["not_worth_it"]))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--records", required=True, help="directory of the source records (distill.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = Path(args.records)
    train = [s for s in args.train if (records / f"{s}.json").exists()]
    recs = {s: json.loads((records / f"{s}.json").read_text()) for s in train}
    client = make_client(timeout=600, max_retries=2, tag="brief")

    def one(t):
        f = out / f"{t}.json"
        if not f.exists():
            pool = [s for s in train if s != t]
            user = (f"TARGET WEBSITE (task-free notes of the engineer who explored it):\n{target_profile(t)}\n\n"
                    "TRAINING WEBSITE RECORDS:\n\n" + "\n\n".join(fmt_record(recs[s], name=f"[{s}]") for s in pool))
            b = llm_json(client, BRIEF_SYSTEM, user[:400000], args.model, args.effort)
            if b is None:
                return t, "FAILED"
            f.write_text(json.dumps(dict(b, form="brief"), indent=1))
        b = json.loads(f.read_text())
        (out / f"{t}.txt").write_text(HEADER + "\n\n" + fmt_brief(b))
        return t, "related: " + ", ".join(f"{r.get('site')}({r.get('relatedness')})" for r in b.get("related", []))

    with ThreadPoolExecutor(args.parallel) as ex:
        for t, msg in ex.map(one, args.targets):
            print(f"{t:28s} {msg}", flush=True)


if __name__ == "__main__":
    main()
