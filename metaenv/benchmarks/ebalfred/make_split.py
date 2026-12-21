"""EB-ALFRED: scene-level development/test split, the trial subset and the smoke subsets.

    python make_split.py <EmbodiedBench checkout> <output directory>

The six official subsets (50 tasks each) share scenes and trials (73 scenes, 130 distinct ALFRED trials for 300 tasks),
and upstream has no train/validation split of them, so the split is by scene, stratified by room type (seed 20261201):
within each room type the scenes are shuffled and the first half (rounded up) is development, the rest test.

Writes scenes.json, dev.json, test.json, then trial48.json (the tasks of the optimizer's live trials; seed 7: per
subset, the development tasks are shuffled and the first 8 taken; sorted), and the smoke subsets (fixed picks, see
splits/ebalfred/README.md). A task is [subset, index into the upstream subset list].
Running it on the pinned upstream commit reproduces the files in splits/ebalfred/ byte for byte.
"""
import json
import os
import random
import sys

SRC, DST = sys.argv[1], sys.argv[2]
d = json.load(open(os.path.join(SRC, "embodiedbench/envs/eb_alfred/data/splits/splits.json")))
scene = lambda t: int(t["task"].split("/")[0].split("-")[-1])
room = lambda n: "kitchen" if n < 100 else "living" if n < 300 else "bedroom" if n < 400 else "bathroom"
rng = random.Random(20261201)
by_room = {}
for s in sorted({scene(t) for v in d.values() for t in v}):
    by_room.setdefault(room(s), []).append(s)
dev, test = [], []
for r, sc in sorted(by_room.items()):
    rng.shuffle(sc)
    dev += sc[: (len(sc) + 1) // 2]; test += sc[(len(sc) + 1) // 2:]
eps = lambda side: [[s, i] for s, v in d.items() for i, t in enumerate(v) if scene(t) in side]
D, T = eps(set(dev)), eps(set(test))
rng = random.Random(7)
trial = []
for s in d:  # 8 per subset
    cand = [e for e in D if e[0] == s]; rng.shuffle(cand)
    trial += sorted(cand[:8])
os.makedirs(DST, exist_ok=True)
out = lambda n, o: json.dump(o, open(os.path.join(DST, n), "w"))
out("scenes.json", {"seed": 20261201, "dev": sorted(dev), "test": sorted(test)})
out("dev.json", D); out("test.json", T); out("trial48.json", trial)
# smoke: one development task that needs several planner calls and one that is solved in one call; two short test tasks
smoke_dev, smoke_trial, smoke_test = [["long_horizon", 33], ["visual_appearance", 48]], [["visual_appearance", 48]], \
    [["visual_appearance", 37], ["visual_appearance", 43]]
assert all(e in D for e in smoke_dev) and all(e in trial for e in smoke_trial) and all(e in T for e in smoke_test)
out("smoke_dev.json", smoke_dev); out("smoke_trial.json", smoke_trial); out("smoke_test.json", smoke_test)
print(len(dev), len(test), "scenes;", len(D), len(T), "tasks;", {s: (sum(e[0] == s for e in D), sum(e[0] == s for e in T)) for s in d})
