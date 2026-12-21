"""Read a task-agent run directory (runner.py) into per-task rows with check results.

A run directory holds summary.json (one row per task) and, per task, trajectory.json and the verifier's
verdict.json. `load` adds to every row the named checks of the verdict and `check_frac`, the fraction of them that
passed: the quantity the paper's WebHarbor metric averages.
"""

import json
import re
from pathlib import Path


def needs_rerun(r):
    """Infrastructure failures (crash before any agent step) and budget cut-offs."""
    term = str(r.get("termination", ""))
    return (term.startswith("agent_crash") and not r.get("steps")) or term == "budget_exhausted" \
        or str(r.get("reason", "")).startswith("harness_error")


def load(spec):
    """`dir` or `dirA+dirB+...`: later dirs replace tasks that need a rerun in earlier ones."""
    parts = str(spec).split("+")
    out = _load_one(parts[0])
    for extra in parts[1:]:
        for tid, r in _load_one(extra).items():
            if tid not in out or needs_rerun(out[tid]):
                out[tid] = r
    return out


# Verifiers of some sites write checks without brackets: "PASS name: ..." (trip_com, spothero) or
# {"check": name, "ok": bool} dicts (mta). They list failures in `reason` and add many integrity checks that
# pass on every run. Those integrity checks are dropped so the
# check fraction measures the task, as with the bracketed verifiers.
_INFRA = re.compile(r"^(seed_|task_id|terminated|final_answer|nonempty_answer|start_url|urls_same_origin|same_origin"
                    r"|screenshots|initial_is_seed|after_schema|table_\w+_untouched|db_tables_changed)")


def _plain_checks(v):
    if v.get("infra_error"):
        return []
    res = {}
    for e in list(v.get("evidence", [])) + str(v.get("reason", "")).split("; "):
        if isinstance(e, dict) and "check" in e and "ok" in e:  # e.g. mta: {"check": name, "ok": bool, "detail": ...}
            if not _INFRA.match(str(e["check"])):
                res[e["check"]] = res.get(e["check"], True) and bool(e["ok"])
            continue
        m = re.match(r"(PASS|FAIL) ([\w-]+)", str(e))
        if m and not _INFRA.match(m.group(2)):
            res[m.group(2)] = res.get(m.group(2), True) and m.group(1) == "PASS"
    return list(res.items())


def _load_one(run_dir):
    run_dir = Path(run_dir)
    out = {}
    for r in json.loads((run_dir / "summary.json").read_text())["results"]:
        v_path = run_dir / r["task_id"].replace(" ", "_") / "verdict.json"
        checks = []
        if v_path.exists():
            v = json.loads(v_path.read_text())
            for e in v.get("evidence", []):
                m = re.match(r"\[(PASS|FAIL)\] ([\w-]+)", str(e))
                if m:
                    checks.append((m.group(2), m.group(1) == "PASS"))
            if not checks:
                checks = _plain_checks(v)
        r["checks"] = checks
        r["check_frac"] = sum(ok for _, ok in checks) / len(checks) if checks else 0.0
        r["crash"] = str(r.get("termination", "")).startswith("agent_crash")
        out[r["task_id"]] = r
    return out


def bad(r):
    """Rows that say nothing about the agent and are left out of scores: crashes other than the per-task
    wall-clock limit, harness errors, and tasks cut off by the spending cap."""
    t = str(r.get("termination", ""))
    return (t.startswith("agent_crash") and "TimeoutError" not in t) or t in ("harness_error", "budget_exhausted")


def score(run_dir, dev):
    res = load(run_dir)
    vals = [res[t]["check_frac"] if t in res else 0.0 for t in dev]
    return sum(vals) / len(dev), {t: round(res[t]["check_frac"], 3) if t in res else None for t in dev}


def avg_score(runs, dev):
    scored = [score(r, dev) for r in runs]
    per = {t: round(sum(x[1][t] or 0 for x in scored) / len(scored), 3) for t in dev}
    return sum(x[0] for x in scored) / len(scored), per


def avg_steps(runs, dev):
    vals = []
    for r in runs:
        res = load(r)
        vals += [res[t]["steps"] for t in dev if t in res]
    return sum(vals) / max(1, len(vals))
