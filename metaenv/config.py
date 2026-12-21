"""Configuration and paths.

Each benchmark has one file, ``configs/<benchmark>.yaml``, whose defaults are the settings of the paper. A top-level
``smoke:`` section holds the overrides applied by ``--smoke`` (a few tasks, the smallest adaptation budget).
``--set a.b=value`` overrides single entries from the command line.

Directories (both git-ignored):
    data: benchmark sources, simulators and datasets   $METAENV_DATA, default <repository>/data
    runs: everything a run generates                    $METAENV_RUNS, default <repository>/runs
"""

import copy
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_dir():
    return os.path.abspath(os.environ.get("METAENV_DATA") or os.path.join(REPO, "data"))


def runs_dir():
    return os.path.abspath(os.environ.get("METAENV_RUNS") or os.path.join(REPO, "runs"))


def load_dotenv(path=None):
    """Export KEY=VALUE lines of <repository>/.env that are not already set. Values are never printed."""
    path = path or os.path.join(REPO, ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip("\"'")
        if v and k not in os.environ:
            os.environ[k] = v


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def set_path(cfg, dotted, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def load(benchmark, path=None, smoke=False, overrides=()):
    path = path or os.path.join(REPO, "configs", f"{benchmark}.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    smoke_over = cfg.pop("smoke", None) or {}
    if smoke:
        cfg = deep_merge(cfg, smoke_over)
    for item in overrides:
        k, v = item.split("=", 1)
        set_path(cfg, k, v)
    cfg["smoke"] = bool(smoke)
    return cfg
