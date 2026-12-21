# ScienceWorld splits

A game is `<task>/<variation>`: one of ScienceWorld's 30 task types and the number of one of its variations (other
substances, objects, animals, starting rooms). ScienceWorld 1.2.3 itself divides the variations of every task into
train, dev and test (`get_variations_train()`, `get_variations_dev()`, `get_variations_test()`); our files pick a
few variations of each task from those three upstream lists, by position in the ascending list.

| file | games | drawn from | rule (n = length of the task's upstream list) | used for |
|---|---|---|---|---|
| `trainA60.json` | 60 = 30 × 2 | upstream train | positions 0 and n // 2 | the games the optimizer reads and runs its live trials on |
| `dev60.json` | 60 = 30 × 2 | upstream dev | positions 0 and n − 1 | acceptance of a module (scores only; never shown to the optimizer) |
| `test90.json` | 90 = 30 × 3 | upstream test | positions 0, n // 2 and n − 1 | test, first set |
| `test_b.json` | 85 | upstream test, without the games of `test90.json` | the same three positions among the remaining variations, duplicates dropped | test, second set |

The paper's test set is the union of `test90.json` and `test_b.json`: 175 distinct test variations. `test_b.json`
has 85 games instead of 90 because four tasks have fewer than three test variations left after `test90.json`:
`identify-life-stages-2` (1 left) and `power-component`, `power-component-renewable-vs-nonrenewable-energy` and
`identify-life-stages-1` (2 left each). No two files share a game.

`test_b.json` was made after the first results on `test90.json` had been seen (see
`docs/benchmarks/scienceworld.md`, "What differs from a clean one-shot protocol").

## How the files were made

The four files are the ones used for the paper's runs. They were written by hand-run snippets that were not kept as
a script; no random seed is involved. `metaenv/benchmarks/scienceworld/splits.py` states the positional rule above as
code, and it reproduces all four files exactly from `scienceworld==1.2.3`:

```bash
conda run -n metaenv-scienceworld python metaenv/benchmarks/scienceworld/splits.py --check splits/scienceworld   # compares
conda run -n metaenv-scienceworld python metaenv/benchmarks/scienceworld/splits.py --make <directory>            # regenerates
```

`scripts/setup/scienceworld.sh` runs the `--check`.

## Smoke subset (`--smoke`)

Hand-picked short games, each a subset of the corresponding full file; they are there to exercise every stage in a
few minutes, not to measure anything.

| file | games | subset of |
|---|---|---|
| `smoke_train.json` | `boil/7`, `lifespan-longest-lived/0` | `trainA60.json` |
| `smoke_dev.json` | `find-non-living-thing/150`, `lifespan-longest-lived/62` | `dev60.json` |
| `smoke_test.json` | `lifespan-longest-lived/93` | `test90.json` |
| `smoke_test_b.json` | `find-non-living-thing/263` | `test_b.json` |
