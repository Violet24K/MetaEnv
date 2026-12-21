# EB-ALFRED splits

EmbodiedBench ships EB-ALFRED as six subsets of 50 tasks (`base`, `common_sense`, `complex_instruction`,
`spatial`, `visual_appearance`, `long_horizon`) in `embodiedbench/envs/eb_alfred/data/splits/splits.json`, with no
training or validation split. The 300 tasks use 73 AI2-THOR scenes and only 130 distinct ALFRED trials (the subsets
reuse trials with other instructions), so we split by scene.

A task is `[subset, index]`: the index into upstream's list for that subset, at the pinned commit
`9be4e980e9cd6bcb38373cd4aab7c32724bdd401`. The scene is the number at the end of the ALFRED task name
(`...-Toilet-429/trial_...` is scene 429).

| file | content | how it was made |
|---|---|---|
| `scenes.json` | 38 development scenes, 35 test scenes | seed 20261201; scenes grouped by room type (1-99 kitchen, 200-299 living room, 300-399 bedroom, 400+ bathroom); within a type shuffled, first half (rounded up) development, rest test |
| `dev.json` | 167 development tasks | every task whose scene is a development scene |
| `test.json` | 133 test tasks | every task whose scene is a test scene |
| `trial48.json` | 48 development tasks, 8 per subset | seed 7; per subset the development tasks are shuffled and the first 8 taken. The optimizer's live trials are played on these tasks |
| `smoke_dev.json` | 2 development tasks | fixed picks for `--smoke`: `long_horizon` 33 (needs several planner calls; the optimizer shows the prompt of a third call) and `visual_appearance` 48 (short) |
| `smoke_trial.json` | 1 development task | `visual_appearance` 48, which is in `trial48.json` |
| `smoke_test.json` | 2 test tasks, 2 scenes | `visual_appearance` 37 and 43 (short) |

Tasks per subset (development / test): base 32 / 18, common_sense 29 / 21, complex_instruction 32 / 18,
long_horizon 31 / 19, spatial 24 / 26, visual_appearance 19 / 31. No scene is on both sides.

All files are written by `metaenv/benchmarks/ebalfred/make_split.py <EmbodiedBench checkout> <output directory>`.
Rerunning it on the pinned commit reproduces every file here byte for byte; `scripts/setup/ebalfred.sh` checks
this. `scenes.json`, `dev.json`, `test.json` and `trial48.json` are identical to the files of the paper's runs.
(For `trial48.json` the paper's repository kept the file but not the command that wrote it; the rule above was
recovered from the file and reproduces it exactly.)
