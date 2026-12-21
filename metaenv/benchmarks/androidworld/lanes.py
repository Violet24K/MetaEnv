"""Run several AndroidWorld runs ("lanes": one fold with one task seed each) side by side.

    python lanes.py <spec.json>

The spec is written by pipeline.py:
    {"n": 5, "cores": 2, "parallel": 6, "stagger": 45, "attempts": 3, "env": {...},
     "lanes": [{"name": "A_s30", "tasks": [...], "seed": 30, "out": "<dir>", "module": "<path or null>"}, ...]}

Each lane runs its task list on `n` emulators with run_parallel.sh. At most `parallel` lanes run at once, each on
its own block of emulator slots, and they start `stagger` seconds apart so that the boots of different lanes do
not overlap. A lane reruns (which resumes) until every task has a result, at most `attempts` times: an emulator
that dies at start loses its shard without an error record. Compared conditions should use the same `n` (the
instance parameters of a task derive from the task list of its shard and the seed) and the same `parallel` (the
host load is then the same).
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def missing(lane):
    """Tasks of the lane without a result. The checkpoints are pickles of android_world classes."""
    src = os.environ.get("AW_SRC") or os.path.join(os.environ["AW_ROOT"], "source")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p))
    r = subprocess.run([sys.executable, os.path.join(HERE, "results.py"), lane["out"], "--missing",
                        ",".join(lane["tasks"])], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        if os.path.isdir(lane["out"]) and any(n.startswith("ckpt_") for n in os.listdir(lane["out"])):
            raise RuntimeError(f"cannot read the checkpoints of {lane['out']}:\n{r.stderr[-800:]}")
        return lane["tasks"]
    return [t for t in r.stdout.strip().split(",") if t]


def run_lane(lane, spec, base):
    os.makedirs(lane["out"], exist_ok=True)
    env = dict(os.environ, **{k: str(v) for k, v in spec.get("env", {}).items()})
    env.update(TASKS=",".join(lane["tasks"]), N=str(spec["n"]), BASE=str(base), CORES=str(spec["cores"]),
               SEED=str(lane["seed"]), OUT=lane["out"])
    env.pop("AW_OS_MODULE", None)
    if lane.get("module"):
        env["AW_OS_MODULE"] = os.path.abspath(lane["module"])
    left = lane["tasks"]
    for _ in range(spec["attempts"]):
        left = missing(lane)
        if not left:
            break
        with open(lane["out"] + ".log", "a") as log:
            subprocess.run(["bash", os.path.join(HERE, "run_parallel.sh")], env=env, stdout=log, stderr=subprocess.STDOUT)
    left = missing(lane)
    print(f"{time.strftime('%H:%M:%S')} lane {lane['name']}: {len(lane['tasks']) - len(left)}/{len(lane['tasks'])} tasks"
          + (f"; missing {','.join(left)}" if left else ""), flush=True)
    return left


def main():
    spec = json.load(open(sys.argv[1]))
    todo = queue.Queue()
    for lane in spec["lanes"]:
        todo.put(lane)
    failed = []

    def worker(w):
        time.sleep(w * spec["stagger"])
        while True:
            try:
                lane = todo.get_nowait()
            except queue.Empty:
                return
            try:
                if run_lane(lane, spec, spec.get("base", 0) + w * spec["n"]):
                    failed.append(lane["name"])
            except Exception as e:  # pylint: disable=broad-exception-caught
                print(f"lane {lane['name']}: {e}", flush=True)
                failed.append(lane["name"])

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(min(spec["parallel"], len(spec["lanes"])))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        sys.exit(f"incomplete lanes: {', '.join(sorted(failed))} (run the stage again to resume)")


if __name__ == "__main__":
    main()
