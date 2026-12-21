# SimuHome splits

Each file is a JSON list of `{"file", "group", "home"}`: the episode file in upstream's `data/benchmark/`, its group
(`<query type>_<feasible|infeasible>`, 12 groups) and the id of its initial home (first 10 hex digits of the MD5 of
the `initial_home_config.rooms` of the episode, as sorted-key JSON). The 600 episodes start from 355 distinct homes.

| File | Episodes | Homes | Role |
|---|---|---|---|
| `homes.json` | | 355 | seed and the side of every home: 177 development, 178 test |
| `dev.json` | 300 | 177 | development side, 25 per group |
| `test.json` | 300 | 178 | test side, 25 per group; the paper's score is computed on it |
| `dev_trial.json` | 60 | 51 | 5 per group from `dev.json`; the optimizer's live trials (both layers) |
| `dev120.json` | 120 | 99 | 10 more per group from `dev.json`; played with the general module |
| `dev180.json` | 180 | 127 | `dev_trial.json` followed by `dev120.json`; played by the unadapted agent |
| `smoke_dev.json` | 2 | 2 | `--smoke`: collection (one episode of `dev_trial`, one of `dev120`) |
| `smoke_trial.json` | 1 | 1 | `--smoke`: live trials (the first of `smoke_dev`) |
| `smoke_dev_rest.json` | 1 | 1 | `--smoke`: played with the general module (the second of `smoke_dev`) |
| `smoke_test.json` | 2 | 2 | `--smoke`: two test episodes in two homes |

The other 120 episodes of `dev.json` are not played by the pipeline.

## How they were made

`python -m metaenv.benchmarks.simuhome.make_split <SimuHome clone> <output directory>` on the pinned upstream commit
reproduces `homes.json`, `dev.json`, `test.json`, `dev_trial.json`, `dev120.json` and `dev180.json` byte for byte
(`scripts/setup/simuhome.sh` checks this).

- Homes: episodes with the same initial home stay on one side (the feasible / infeasible pairs share a home, and
  so do some episodes of different query types). The sorted home ids are shuffled with `random.Random(20261201)`,
  then ordered by decreasing number of episodes (stable), and assigned one by one to the side where the home adds
  the fewest episodes beyond 25 per group; ties go to the side with fewer episodes so far, then to development.
  No home is on both sides.
- `dev_trial.json`: `random.Random(20261202)`, groups in sorted order, `sample(pool, 5)` from the group's
  development episodes.
- `dev120.json`: `random.Random(20261203)`, groups in sorted order, `sample(pool, 10)` from the group's development
  episodes that are not in `dev_trial.json`.
- The four `smoke_*.json` files were written by hand: short episodes of different homes, chosen from the lists above.
