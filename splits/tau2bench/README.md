# τ²-bench splits

MetaEnv uses **upstream's own train / test split** of each domain, unchanged. Nothing was resampled by us.

| file | content | size |
|---|---|---|
| `airline_train.json`, `airline_test.json` | `train` / `test` of `data/tau2/domains/airline/split_tasks.json` | 30 / 20 |
| `retail_train.json`, `retail_test.json` | `train` / `test` of `data/tau2/domains/retail/split_tasks.json` | 74 / 40 |
| `telecom_train.json`, `telecom_test.json` | `train` / `test` of `data/tau2/domains/telecom/split_tasks.json` | 74 / 40 |
| `smoke_airline_train.json`, `smoke_airline_test.json` | the first two ids of the airline lists (used by `--smoke`) | 2 / 2 |

Source: [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) at commit
`768f3d8fe8528b4f32a5096f9ed008ae50f48ead`. Each file is a JSON list of task ids (strings) in upstream's order. Train
and test are disjoint in every domain; the test set has 100 tasks in total.

How the files were made: `metaenv/benchmarks/tau2bench/export_splits.py --src <checkout> --splits splits/tau2bench` copies
the lists (no seed, no grouping rule: there is no randomness). Rerunning it on the pinned commit reproduces these
files byte for byte; `scripts/setup/tau2bench.sh` runs it with `--check`, and every run of the pipeline compares the
lists with the checkout again before it starts conversations.

How they are used: a full run passes only the split name to upstream (`--split train` / `--split test`), exactly as
the runs of the paper did, so these files are a record and a check. With `subset: smoke` in the configuration (set by
`--smoke`), every run is restricted to `smoke_<domain>_<split>.json`.

The optimizer additionally draws a fixed *trial sample* of training tasks per session (`sample_tasks` in
`metaenv/benchmarks/tau2bench/optimizer.py`, `random.Random(0)`): per domain up to `n_fail` tasks that failed in at least
one of the runs it reads and up to `n_ok` tasks that passed in all of them (8 + 6 for layer 1, 10 + 8 for layer 2).
That sample depends on the outcomes of the training runs and is therefore written to the run directory
(`modules/**/<name>.json`, key `sample`), not kept here.
