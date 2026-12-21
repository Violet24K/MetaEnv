"""Run selected WebHarbor sites directly on the host (no Docker).

This mirrors websyn_start.sh: reset = copy instance_seed/ to instance/; each site
is a Flask app served on 40000 + its index in the upstream SITES list.

    python sites.py start amazon imdb      # reset + start, wait until healthy
    python sites.py stop amazon

A site may also run as a numbered replica (a copy of its directory under
<scratch>/replicas/, served on its own port, see `port`) so several runs of the same
site can proceed in parallel with independent databases. Every script of the MetaEnv pipeline
uses replicas (numbers >= 1), so the checkout itself is never written to by a run.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

SOURCE = paths.SOURCE
SITES_DIR = SOURCE / "sites"
PID_DIR = paths.SCRATCH / "pids"
TRASH = paths.SCRATCH / "trash"
REPLICAS = paths.SCRATCH / "replicas"
_procs = {}


def site_dir(site, replica=0):
    if not replica:
        return SITES_DIR / site
    d = REPLICAS / f"{site}_{replica}"
    # A replica without app.py is the remainder of a removed one: on a network file system, files that a killed
    # server still held open keep the directory alive (remove_replica). It is filled again, not reused as it is.
    if not (d / "app.py").exists():
        REPLICAS.mkdir(parents=True, exist_ok=True)
        # static/ (images, up to 1.3 GB per site) is read-only: no site writes there (uploads go to instance/), so
        # a replica links to it instead of copying.
        shutil.copytree(SITES_DIR / site, d, ignore=shutil.ignore_patterns("instance", "__pycache__", "static"),
                        dirs_exist_ok=True)
        if (SITES_DIR / site / "static").is_dir() and not (d / "static").exists():
            (d / "static").symlink_to(SITES_DIR / site / "static", target_is_directory=True)
    return d


def remove_replica(site, replica):
    """Stop a replica and delete its directory (never the original site, replica 0)."""
    if not replica:
        return
    stop(site, replica)
    d = REPLICAS / f"{site}_{replica}"
    if (d / "static").is_symlink():
        (d / "static").unlink()
    shutil.rmtree(d, ignore_errors=True)


REPLICA_PORT_BASE = paths.REPLICA_PORT_BASE  # default 61000: above Linux's default ephemeral range (32768-60999)


def port(site, replica=0):
    # Replicas must not share the ephemeral range: browsers pick their CDP port
    # from it, and a collision silently connects the agent to the wrong server.
    if not replica:
        return PORTS[site]
    p = REPLICA_PORT_BASE + (replica - 1) * len(PORTS) + (PORTS[site] - paths.PORT_BASE)
    if p > 65535:
        raise ValueError(f"replica {replica} out of port range")
    return p


def site_ports():
    text = (SOURCE / "websyn_start.sh").read_text()
    names = text.split("SITES=(", 1)[1].split(")", 1)[0].split()
    return {name: paths.PORT_BASE + i for i, name in enumerate(names)}


PORTS = site_ports()


def reset(site, replica=0):
    # On NFS, files held open by a just-killed process become .nfs* entries that
    # block rmtree; move the old directory aside instead and clean up best-effort.
    d = site_dir(site, replica)
    if (d / "instance").exists():
        TRASH.mkdir(parents=True, exist_ok=True)
        stale = TRASH / f"{site}_{replica}-{uuid.uuid4().hex}"
        os.rename(d / "instance", stale)
        shutil.rmtree(stale, ignore_errors=True)
    shutil.copytree(d / "instance_seed", d / "instance")


def instance_db(site, replica=0):
    dbs = list((site_dir(site, replica) / "instance").glob("*.db"))
    if len(dbs) != 1:
        raise RuntimeError(f"{site}: expected one instance DB, found {dbs}")
    return dbs[0]


def seed_db(site):
    dbs = list((SITES_DIR / site / "instance_seed").glob("*.db"))
    if len(dbs) != 1:
        raise RuntimeError(f"{site}: expected one seed DB, found {dbs}")
    return dbs[0]


def url(site, replica=0):
    return f"http://localhost:{port(site, replica)}/"


def stop(site, replica=0):
    key = f"{site}_{replica}"
    pid_file = PID_DIR / f"{key}.pid"
    if pid_file.exists():
        try:
            os.killpg(int(pid_file.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass
        pid_file.unlink()
    proc = _procs.pop(key, None)
    if proc is not None:
        proc.wait(timeout=30)


def start(site, replica=0, timeout=60):
    key = f"{site}_{replica}"
    stop(site, replica)
    reset(site, replica)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    log = open(PID_DIR / f"{key}.log", "w")
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    proc = subprocess.Popen(
        [sys.executable, "-c",
         f"from app import app; app.run(host='127.0.0.1', port={port(site, replica)}, "
         "debug=False, use_reloader=False, threaded=True)"],
        cwd=site_dir(site, replica), stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True, env=env,
    )
    _procs[key] = proc
    (PID_DIR / f"{key}.pid").write_text(str(proc.pid))
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{key} exited; see {PID_DIR / f'{key}.log'}")
        try:
            urllib.request.urlopen(url(site, replica), timeout=5)
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"{key} not healthy after {timeout}s")


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    for name in names:
        {"start": start, "stop": stop}[cmd](name)
        print(cmd, name, url(name))
