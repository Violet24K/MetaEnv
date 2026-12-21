"""Locations, ports and the optional task subset, all taken from the environment (pipeline.py sets them).

    METAENV_WH_OUT       directory of this run; everything a run generates goes below it (required)
    METAENV_WH_SOURCE    WebHarbor checkout (default: $METAENV_DATA/webharbor/source)
    METAENV_WH_SPLITS    split files (default: <repository>/splits/webharbor)
    METAENV_WH_SCRATCH   site replicas, their server logs and discarded databases (default: $METAENV_WH_OUT/scratch;
                     pipeline.py passes a local directory when the run directory is on a network file
                     system, where SQLite locking and file removal are unreliable)
    METAENV_WH_PORT_BASE           first port of the unreplicated sites (default 40000, as upstream)
    METAENV_WH_REPLICA_PORT_BASE   first port of the site replicas (default 61000, above Linux's ephemeral range)
    METAENV_WH_TASKS_FILE          JSON {site: [task ids]}; restricts every script to these tasks (smoke runs)
"""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def _need(name, default=None):
    v = os.environ.get(name) or default
    if not v:
        raise RuntimeError(f"{name} is not set (python -m metaenv.run sets it; see metaenv/benchmarks/webharbor/paths.py)")
    return Path(v)


OUT = _need("METAENV_WH_OUT")
SOURCE = _need("METAENV_WH_SOURCE", os.path.join(os.environ["METAENV_DATA"], "webharbor", "source")
               if os.environ.get("METAENV_DATA") else None)
SPLITS = _need("METAENV_WH_SPLITS", str(REPO / "splits" / "webharbor"))
SCRATCH = _need("METAENV_WH_SCRATCH", str(OUT / "scratch"))
RUNS = OUT / "runs"            # task-agent runs: runs/<tag>/<model>_<effort>_<adapter>/
EPISODES = OUT / "episodes"    # optimizer episodes: episodes/<tag>/episode.json, transcript.json
GENERATED = OUT / "adapters"   # generated adapter modules: adapters/auto/<tag>.py (imported as adapters.auto.<tag>)
AUTO = GENERATED / "auto"
PORT_BASE = int(os.environ.get("METAENV_WH_PORT_BASE", "40000"))
REPLICA_PORT_BASE = int(os.environ.get("METAENV_WH_REPLICA_PORT_BASE", "61000"))


def all_tasks(site):
    """Task ids of a site, in file order; restricted to METAENV_WH_TASKS_FILE when that is set."""
    lines = (SOURCE / "sites" / site / "tasks.jsonl").read_text().splitlines()
    ids = [json.loads(l)["id"] for l in lines if l.strip()]
    f = os.environ.get("METAENV_WH_TASKS_FILE")
    if f:
        keep = json.loads(Path(f).read_text()).get(site)
        if keep is not None:
            ids = [i for i in ids if i in set(keep)]
    return ids
