"""Home-level split of the 600 SimuHome episodes.

Episodes that share an initial home (the feasible / infeasible pairs and some episodes across query types) stay on the
same side. Homes are shuffled with a fixed seed and assigned so that every one of the 12 groups (query type x case) gets
25 development and 25 test episodes as closely as possible.

    python -m metaenv.benchmarks.simuhome.make_split <SimuHome clone> <output directory>

writes homes.json, dev.json, test.json (300 + 300 episodes), dev_trial.json (5 development episodes per group: the
optimizer's live trials), dev120.json (10 more per group) and dev180.json (dev_trial + dev120: the development
episodes the pipeline plays). Run on the pinned SimuHome commit it reproduces the files in splits/simuhome/ exactly.
"""
import collections, glob, hashlib, json, os, random, sys

SRC, HERE = sys.argv[1], sys.argv[2]
os.makedirs(HERE, exist_ok=True)
SEED = 20261201

eps = []
for f in sorted(glob.glob(os.path.join(SRC, "data", "benchmark", "*.json"))):
    e = json.load(open(f))
    m = e["meta"]
    home = hashlib.md5(json.dumps(e["initial_home_config"]["rooms"], sort_keys=True).encode()).hexdigest()[:10]
    eps.append({"file": os.path.basename(f), "group": m["query_type"] + "_" + m["case"], "home": home})

by_home = collections.defaultdict(list)
for e in eps:
    by_home[e["home"]].append(e)
homes = sorted(by_home)
random.Random(SEED).shuffle(homes)
homes.sort(key=lambda h: -len(by_home[h]))  # large homes first (stable sort keeps the shuffled order inside a size)
count = {"dev": collections.Counter(), "test": collections.Counter()}
side = {}
for h in homes:
    cost = {s: sum(max(0, count[s][e["group"]] + 1 - 25) for e in by_home[h]) for s in ("dev", "test")}
    load = {s: sum(count[s].values()) for s in ("dev", "test")}
    s = min(("dev", "test"), key=lambda s: (cost[s], load[s]))
    side[h] = s
    for e in by_home[h]:
        count[s][e["group"]] += 1
for e in eps:
    e["split"] = side[e["home"]]
dev = [e for e in eps if e["split"] == "dev"]
test = [e for e in eps if e["split"] == "test"]
rng = random.Random(SEED + 1)
trial = []
for g in sorted({e["group"] for e in eps}):
    pool = [e for e in dev if e["group"] == g]
    trial += rng.sample(pool, 5)
rng = random.Random(SEED + 2)
rest = []
for g in sorted({e["group"] for e in eps}):
    pool = [e for e in dev if e["group"] == g and e not in trial]
    rest += rng.sample(pool, 10)
json.dump({"seed": SEED, "homes": side}, open(os.path.join(HERE, "homes.json"), "w"), indent=0)
for name, rows in (("dev", dev), ("test", test), ("dev_trial", trial), ("dev120", rest), ("dev180", trial + rest)):
    json.dump([{"file": e["file"], "group": e["group"], "home": e["home"]} for e in rows],
              open(os.path.join(HERE, name + ".json"), "w"), indent=0)
    print(name, len(rows), dict(sorted(collections.Counter(e["group"] for e in rows).items())))
print("homes", collections.Counter(side.values()), "shared", len(set(e["home"] for e in dev) & set(e["home"] for e in test)))
