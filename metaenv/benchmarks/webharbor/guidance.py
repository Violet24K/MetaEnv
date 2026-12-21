"""Agent-level guidance learned on SOURCE-fold sites, for the agent's prompt on any target site (Layer 1).

On source sites the check results are visible, so it can be measured how the fixed agent loses checks
independently of the site (e.g. tasks that hit the step limit and end without any answer). This script computes
those statistics over the source sites, gives them with the source records' check requirements to an LLM,
and gets a short guidance block (at most 12 lines). The block is site-independent: it uses nothing from a target
site. It reaches the agent through the adapter shell (adapters/generic.py, METAENV_GUIDE_FILE).

    python guidance.py --train megabus ryanair ... --records <run>/experience/records --out <run>/experience --model gpt-6-luna
writes <out>/guidance.txt and <out>/guidance_input.txt (what the LLM was shown).
"""

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

from metaenv.llm import make_client

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import distill  # noqa: E402
import results as analyze  # noqa: E402
from paths import OUT  # noqa: E402

MAX_STEPS = 15

SYSTEM = f"""A fixed AI web agent is run on many websites. Each turn it sees the DOM text of the visible viewport and
picks one action; it may take at most {MAX_STEPS} actions per task (numbered 0..{MAX_STEPS - 1} in its PREVIOUS ACTIONS
list); the last one must be `done` with the final answer, otherwise the task ends with NO answer. The agent's base
prompt does not tell it this limit. A verifier then checks the final answer text, the pages opened and the site's
stored state.

You get statistics and check requirements measured on TRAINING websites, where tasks and check results were
visible. Write guidance that will be appended to the agent's prompt on OTHER websites, whose tasks are unknown.
Rules: at most 12 lines, each one imperative sentence the agent can follow on any website; order by how many
failed checks the line would have prevented according to the statistics; state concrete numbers where the agent
needs them (e.g. the step limit and by which step to answer); no site names or site-specific values; do not
restate things the statistics do not support. Output only the lines, each starting with "- "."""


def kind(n):
    if distill.INFRA.match(n):
        return None
    if n.startswith("answer"):
        return "answer"
    if n.startswith(("visited", "nav")):
        return "navigation"
    return "state"


def stats(sites, which):
    """which: 'base_runs' (unadapted) or 'runs' (with the site's adapter)."""
    term, lost, tot, ex = collections.Counter(), collections.Counter(), collections.Counter(), []
    n = empty_done = 0
    steps_done = []
    for s in sites:
        ep = json.loads(distill.episode_path(s).read_text())
        d = OUT / ep["eval"][which][0]
        for tid, r in analyze.load(d).items():
            t = str(r.get("termination"))
            if t.startswith("agent_crash") or t == "harness_error":
                continue
            n += 1
            term[t] += 1
            if t == "agent_done":
                steps_done.append(r["steps"])
            p = d / tid.replace(" ", "_")
            for name, ok in r["checks"]:
                k = kind(name)
                if not k:
                    continue
                tot[k] += 1
                if not ok:
                    lost[(k, t)] += 1
            if t == "agent_done" and (p / "verdict.json").exists():
                tj = json.loads((p / "trajectory.json").read_text())
                if not str(tj.get("final_answer") or "").strip():
                    empty_done += 1
                for e in json.loads((p / "verdict.json").read_text()).get("evidence", []):
                    m = re.match(r"\[FAIL\] (answer[\w-]*): (.*)", str(e), re.S)
                    if m:
                        ex.append(f"{m.group(1)}: {m.group(2)[:150]}")
    L = [f"{n} tasks on {len(sites)} training websites.",
         "How tasks ended: " + ", ".join(f"{k} {v / n:.0%}" for k, v in term.most_common())
         + f" (max_steps = the {MAX_STEPS}-action limit was reached and NO answer was given).",
         f"Tasks that ended with done used {sum(steps_done) / max(len(steps_done), 1):.1f} actions on average; "
         f"{empty_done} of them gave an empty answer."]
    for k in ("answer", "navigation", "state"):
        f = sum(v for (kk, _), v in lost.items() if kk == k)
        L.append(f"{k} checks: {f / max(tot[k], 1):.0%} failed ({f} of {tot[k]}); of the failed ones "
                 + ", ".join(f"{v / max(f, 1):.0%} in tasks ending {t}" for (kk, t), v in sorted(lost.items(), key=lambda x: -x[1]) if kk == k))
    return "\n".join(L), ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="source-fold sites; statistics come from these only")
    ap.add_argument("--records", required=True, help="directory of the source records (distill.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="high")
    args = ap.parse_args()
    train = args.train
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s0, _ = stats(train, "base_runs")
    s1, ex = stats(train, "runs")
    reqs = []
    for s in train:
        reqs += json.loads((Path(args.records) / f"{s}.json").read_text()).get("what_the_checks_require", [])
    rng = random.Random(0)
    user = ("STATISTICS, agent without adapter:\n" + s0 + "\n\nSTATISTICS, agent with each site's adapter (search/read "
            "actions, a site map):\n" + s1 + "\n\nEXAMPLES of failed answer checks in tasks where the agent did answer "
            "(check name: verifier message):\n" + "\n".join(rng.sample(ex, min(60, len(ex))))
            + "\n\nWHAT THE CHECKS REQUIRED (noted per training website):\n" + "\n".join(f"- {x}" for x in rng.sample(reqs, min(120, len(reqs)))))
    (out / "guidance_input.txt").write_text(user)
    client = make_client(timeout=600, max_retries=2, tag="guide")
    r = client.chat.completions.create(model=args.model, reasoning_effort=args.effort, max_completion_tokens=16000,
                                       messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    lines = [l for l in (r.choices[0].message.content or "").splitlines() if l.strip().startswith("- ")][:12]
    (out / "guidance.txt").write_text("\n".join(lines) + "\n")
    print(s0, "\n\n", s1, "\n\n", "\n".join(lines))


if __name__ == "__main__":
    main()
