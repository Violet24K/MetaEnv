"""Remove the per-step screenshots from AndroidWorld checkpoints (ckpt_*/*.pkl.gz) of a run directory.

T3A is text-only and nothing in this repository reads the screenshots, but they are ~95% of each checkpoint
(2 x 7 MB of pixels per step before compression). Everything else (UI element lists, prompts, outputs, summaries,
module results, outcome) is kept. run_parallel.sh calls this at the end of a run.

    python slim.py <run dir> [<run dir> ...]
"""

import glob
import gzip
import os
import pickle
import sys

KEYS = ("before_screenshot", "after_screenshot", "raw_screenshot", "before_screenshot_with_som",
        "after_screenshot_with_som")


def slim(path):
    eps = pickle.load(gzip.open(path))
    changed = False
    for e in eps:
        ed = e.get("episode_data")
        if not isinstance(ed, dict):
            continue
        for k in KEYS:
            v = ed.get(k)
            if isinstance(v, list) and any(x is not None for x in v):
                ed[k] = [None] * len(v)
                changed = True
    if changed:
        tmp = path + ".tmp"
        with gzip.open(tmp, "wb") as f:
            pickle.dump(eps, f)
        os.replace(tmp, path)
    return changed


if __name__ == "__main__":
    before = after = 0
    for d in sys.argv[1:]:
        for p in glob.glob(os.path.join(d, "ckpt_*", "*.pkl.gz")) + glob.glob(os.path.join(d, "infra_failed", "*.pkl.gz")):
            before += os.path.getsize(p)
            slim(p)
            after += os.path.getsize(p)
    print(f"checkpoints: {before / 2**20:.0f} MB -> {after / 2**20:.0f} MB")
