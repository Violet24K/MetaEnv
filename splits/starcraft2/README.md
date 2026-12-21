# StarCraft II splits

A game is `opponent race × map × difficulty × repetition index`; the agent always plays Protoss against the game's
built-in AI (`ai_build = randombuild`). A *game environment* is `opponent race × map × difficulty`. Each file lists
one game per line, tab-separated: `opponent  map  difficulty  repetition`. The game's name in the run directory is
`<opponent>_<map>_<difficulty>_<repetition>`.

The split is by opponent race: **source games are against Zerg, evaluation games are against Terran and
Protoss.** The built-in AI is not seeded, so the repetition index only names a game; it does not fix its course.

| file | games | used by | how it was made |
|---|---|---|---|
| `source_20min.tsv` | 6 | `collect` (tag `base`, unadapted agent) and `collect_l1` (tag `l1`, general module); 20-minute limit | Zerg × {AutomatonLE, KairosJunctionLE} × {Medium, MediumHard, Hard}, repetition 0 |
| `source_30min.tsv` | 12 | `collect_l1` (tag `l1_30`, general module); 30-minute limit | the same 6 environments, repetitions 0 and 1 |
| `test.tsv` | 48 | `evaluate` (both modules); 30-minute limit | see below |
| `test_environments.tsv` | 20 environments | `score` (documentation of the resampling unit; the score code derives the environments from the result rows) | the distinct environments of `test.tsv` with their game counts |
| `smoke_source.tsv` | 1 | `--smoke` source game | Zerg, AutomatonLE, Medium, 0 |
| `smoke_test.tsv` | 1 | `--smoke` evaluation game | Terran, KairosJunctionLE, Medium, 0 |

## The 48 evaluation games

Opponents {Terran, Protoss}, 24 games each, in 20 environments (10 per opponent):

| maps | difficulty | repetitions | games per environment | environments | games |
|---|---|---|---|---|---|
| AutomatonLE, KairosJunctionLE (also used by the source games) | Medium | 0, 1, 2, 3 | 4 | 4 | 16 |
| | MediumHard | 0, 1 | 2 | 4 | 8 |
| | Hard | 0, 1 | 2 | 4 | 8 |
| CyberForestLE, KingsCoveLE (not used by any source game) | Medium | 0, 2, 3 | 3 | 4 | 12 |
| | MediumHard | 0 | 1 | 4 | 4 |

The repetition indices on the two additional maps are 0, 2, 3 (there is no repetition 1): the games were added in
batches (repetition 0: Medium and MediumHard on all four maps; repetition 1: the two source maps, all three
difficulties; repetitions 2 and 3: Medium on all four maps), and the files keep the original indices.

The design is unbalanced on purpose of record, not of method: 28 of the 48 games are Medium, 12 MediumHard, 8 Hard.
Because environments hold 1 to 4 games, the paper's score (wins / games) is not the unweighted mean over
environments; `score` reports both (see `docs/benchmarks/starcraft2.md`).

## Provenance

No script generated these lists in the research code; the games were launched as grids from the command line. The
files here were written from the game names of the result files behind the paper's number and checked against the
grids above (`test.tsv` is exactly the 48 games of the paper's MetaEnv row; `source_20min.tsv` and `source_30min.tsv`
are exactly the Zerg games given to the two optimizers). One of the 12 games of `source_30min.tsv`
(`Zerg_KairosJunctionLE_Medium_1`) failed to launch in the original run and was not played again, so the original
layer-2 optimizer saw 17 finished source games with the general module plus that empty one; the pipeline plays
all 12.

All four maps are part of Blizzard's StarCraft II 4.10 Linux package (`Maps/Ladder2019Season1/`).
