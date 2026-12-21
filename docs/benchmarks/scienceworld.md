# ScienceWorld

Expected result: **MetaEnv = 76.3** mean score (0–100), 95% CI [71.6, 80.7] (175 test variations, 3 runs each).

```bash
bash scripts/setup/scienceworld.sh
python -m metaenv.run --benchmark scienceworld            # paper settings: about 1 h 45 min, about $9
python -m metaenv.run --benchmark scienceworld --smoke    # 6 games, smallest optimizer budget: about 7 min, about $0.10
```

## Upstream

- Paper: Wang, Jansen, Côté and Ammanabrolu, *ScienceWorld: Is your Agent Smarter than a 5th Grader?*, EMNLP 2022.
- Code: <https://github.com/allenai/ScienceWorld>, Apache License 2.0. We use the released package
  `scienceworld==1.2.3` from PyPI, unmodified: no patch, no upstream file copied into this repository, no data
  download (the package contains the simulator, a Java program, and all tasks).
- A text simulation of a house (kitchen, workshop, greenhouse, ...) with 30 types of elementary-science task: boil or
  freeze a substance, mix paints, grow a plant, build a circuit and test conductivity, compare friction on inclined
  planes, find the animal with the longest lifespan, measure a melting point. The agent sends one command per turn
  (`open cupboard`, `pour water in pot`, `focus on <object>`; 25 command forms, several hundred valid commands at a
  time). The simulator scores a game from 0 to 100 with partial credit for sub-goals; many tasks end with a
  `focus on` as the agent's commitment, and a focus on the wrong object ends the game as failed.

What is ours: the agent loop (`metaenv/benchmarks/scienceworld/runner.py`); upstream ships no LLM agent in the package.
The agent's system prompt is four sentences and lists no commands; the conversation is the simulator's messages and
the agent's commands; one reply = one command = one step.

## System requirements

- Linux, `conda`. No GPU, no display, no docker, no KVM, no open ports (each game starts its own Java process,
  which talks to Python over a local py4j socket on a free port).
- Java: OpenJDK 11, installed into the conda environment from conda-forge (nothing to install system-wide).
- Disk: about 0.7 GB for the environment. A full run writes about 1.5 GB (every step of every game with the list
  of valid commands at that step, and the `*_games.pkl` files the optimizer's analysis tool reads, 150–250 MB each).
- RAM: about 0.5 GB per worker (20 workers by default).
- Internet access for the OpenAI API (and for conda/PyPI during setup).

## Setup

`scripts/setup/scienceworld.sh` (idempotent; about 3 minutes with conda's libmamba solver, which the script uses
when conda has it; the classic solver can take much longer to resolve the environment):

1. conda environment `metaenv-scienceworld` from `envs/scienceworld/environment.yml`: Python 3.10.22, OpenJDK 11,
   and `envs/scienceworld/requirements.lock.txt` (the `pip freeze` of the environment of the paper's runs:
   `scienceworld==1.2.3`, `py4j`, `openai` and its dependencies);
2. a check: one game is started, and the four split files are compared with what the positional rule gives for the
   installed simulator (`metaenv/benchmarks/scienceworld/splits.py --check`). The installed version is recorded in
   `$METAENV_DATA/scienceworld/VERSION`; nothing else is put in the data directory.

The paper's runs used the system OpenJDK 11.0 of Ubuntu 22.04 rather than the conda-forge build; any OpenJDK 11
runs the simulator.

## Splits

`splits/scienceworld/` (details and the rule in its `README.md`). Upstream divides the variations of each task
into train, dev and test; we take a few of each per task.

| split | file | games | role |
|---|---|---|---|
| training | `trainA60.json` | 60 (2 per task, upstream train) | trajectories and feedback for the optimizer; its live trials |
| development | `dev60.json` | 60 (2 per task, upstream dev) | scores for module selection |
| test | `test90.json` + `test_b.json` | 90 + 85 = 175 (upstream test, disjoint) | the reported number |

## What the optimizer may and may not read

The optimizer (`optimizer.py`) is the backbone model with seven tools.

It may read:
- the recorded games on the **training** variations named on its command line: every step (what the agent wrote,
  what was sent, whether the simulator knew the command, the reply, the score after the step, the commands that
  were valid, the room description, the inventory) and the final score;
- the games of its own live trials: `trial` plays the 60 training variations with a candidate module and reports
  the mean score against the reference games, per task type;
- the source of the agent loop (`runner.py`; the tool `read_source` shows it under the name `run.py`);
- for layer 2: the code of the layer-1 module.

It may not read, and has no tool that reaches: any development or test game, their scores, the task files or the
source of the simulator. Development scores are used only by the pipeline's acceptance rule (`select`), outside
the optimizer. Test games are played only in `evaluate`.

Constraints on what it writes (enforced by `optimizer.py` and `runner.py`, unchanged from the paper's runs):
- a module is one Python file (standard library only) with any of the hooks `system_prompt`, `observation`,
  `on_action`;
- `system_prompt` may add at most 1,500 (layer 1) or 3,000 (layer 2) characters; `observation` must keep the
  simulator's text and may add at most 1,200 characters;
- `on_action` may ask the model once more with a note, or replace the command by a currently valid command that is
  close to the model's own (difflib ratio ≥ 0.6): it can repair the form of a command but not choose it;
- the score is never given to a module or to the agent during a game;
- layer 1 must not contain words of this world (a word list is checked: objects, places, command words);
- layer 2 may state facts and state but must not name the next command (an instruction to the optimizer);
- only code that went through a live trial without hook errors can be submitted; if the tool-call budget runs out,
  the trialed module with the best training score is taken.

## Stages

Everything is written under `runs/scienceworld/<name>/` (`$METAENV_RUNS`); nothing is written into the repository or
the data directory.

| stage | what it does | writes |
|---|---|---|
| `collect` | unadapted agent: 2 runs of the 60 training games, 2 runs of the 60 development games | `out/base_train{1,2}/`, `out/base_dev{1,2}/` |
| `layer1` | optimizer, layer 1 (general module), from `base_train1,2`; 50 tool calls, 4 live trials | `modules/l1.py`, `l1.json`, `l1_transcript.json`, `l1_games.pkl`; trials in `out/opt_l1_*` |
| `collect_l1` | games with layer 1: on training games, the optimizer's own trial of the module it returned (no new games); on development games, 2 new runs. Applies the development rule to layer 1 and stops if it fails | `out/l1_dev{1,2}/` |
| `layer2` | optimizer, layer 2 (environment-specific), from the training games played with layer 1; 55 tool calls, 4 live trials; both modules are loaded in its trials | `modules/l2.py`, `l2.json`, ...; trials in `out/opt_l2_*` |
| `select` | layer 1 + 2 on development games, 2 runs; development rule for both layers; with `select.per_kind_gate` the per-kind switch of layer 2 | `out/l12_dev{1,2}/`, `select.json` (decisions, deployed adapter), optionally `modules/l2_gated.py`, `accept.json` |
| `evaluate` | the selected adapter on `test90` and `test_b`, 3 runs each | `out/test_test90_r{1,2,3}/`, `out/test_test_b_r{1,2,3}/` |
| `score` | the metric and its interval | `score.json` |

A run directory `out/<tag>/` holds `rows.jsonl` (one row per game) and per game `trace.jsonl` (every step),
`result.json`, `system.txt`. The runner keeps finished games, so a stage that was interrupted resumes where it
stopped; games that fail with a transient error are replayed up to three times, and a stage stops with an error if
a game still could not be played. The optimizer is not resumable: a rerun of `layer1` or `layer2` starts a new
optimizer session. When a stage is rerun after a module or a setting changed, the games of the earlier attempt are
moved to `out/<tag>.old<k>` and played again (each run directory carries a `stamp.json` of what it depends on).

Offline scoring of any set of row files:

```bash
python -m metaenv.benchmarks.scienceworld.score runs/scienceworld/paper/out/test_*_r*/rows.jsonl
```

### Selection rules

**Development rule** (always on). A module goes to test only if it scores higher on the development games than
what it is added to, 2 runs each: layer 1 against the unadapted agent, layer 1 + 2 against layer 1. The score
compared is the mean over the 60 games of each game's mean over the runs.

- Layer 1 fails the rule: the pipeline stops (in `collect_l1`) and says so. See "Human-in-the-loop points".
- Layer 2 fails the rule: it is not deployed; `evaluate` runs layer 1 alone and `select.json` / `score.json` record
  `"layers": 1`. That number is not the paper's two-layer configuration.
- `select.enforce: false` records the decisions but deploys both layers regardless (used by `--smoke`, where two
  development games decide nothing).

**Per-kind gate** (`select.per_kind_gate`, default `false`). `accept.py` groups the training and development games
by the layer-2 module's own `kind(task)` function, and for every kind compares the mean score of game-runs with
layer 2 and without it (the trial of each returned module on the 60 training games, plus the 2 development runs
of each condition). Layer 2 is kept for the kinds whose gain is above `select.min_gain` (0) and switched off for
the others: `modules/l2_gated.py` is the same code whose hooks return their input unchanged for a task of a
dropped kind. Test games are never read. When the gate is on, the optimizer is given the layer-2 instructions that
require the module to define `kind(task)` (`layer2.kinds_prompt`).

### The default and the paper's number: a discrepancy you should know about

The paper's protocol table says of ScienceWorld that "environment-specific changes are gated by task kind using
training/development gains". The number in the paper's main table, 76.3, was **not** produced with that gate: it
is layer 1 + layer 2 *as learned* (the layer-2 module deployed for every task). The run records give, on the same
175 test variations with 3 runs each:

| configuration | score | 95% CI | switch |
|---|---|---|---|
| layer 1 + layer 2 as learned — **the paper's 76.3** | 76.3 | [71.6, 80.7] | `select.per_kind_gate: false` (default) |
| layer 1 + layer 2 with the per-kind gate | 78.3 | [73.7, 82.7] | `select.per_kind_gate: true` |

Both are implemented. The default reproduces the number that is in the paper; `--set select.per_kind_gate=true`
runs the procedure the protocol table describes. Two details of the gated row cannot be reproduced literally:

- its gate was computed by hand-run code before `accept.py` existed (`accept.py` with the same inputs and
  `min_gain` 0 gives the same 8 of 11 kinds);
- its layer-2 module had been learned with the instructions that do not ask for a `kind` function; the module
  happened to define a helper `_kind(task)`, and the gate used that (`accept.py` still falls back to `_kind`).
  With the gate on, this release instead gives the optimizer the later instructions (`LAYER2_KINDS` in
  `optimizer.py`), which require `kind(task)` and add a fifth audit item on irreversible commands. In the research
  runs those instructions produced a second layer-2 module that scored 76.1 [71.6, 80.6] with the gate.
  `--set select.per_kind_gate=true --set layer2.kinds_prompt=false` uses the paper's instructions with the gate, and
  stops in `select` if the learned module defines neither `kind` nor `_kind`.

### Human-in-the-loop points in the paper's procedure

A one-command run cannot literally repeat these; this is what the pipeline does instead.

1. **Layer 1 in the paper is the optimizer's second proposal.** The first one (a status line after every reply)
   scored 50.5 on development against 60.9 for the unadapted agent and was rejected by the development rule before
   any test run. A person then added one item to the layer-1 audit list in the optimizer's instructions (item 5,
   "Irreversible outcomes": how the games end that the simulator ended as failed, and whether the simulator did
   what the agent wrote) and layer 1 was learned again; that second module passed (72.1 vs 60.9) and is the paper's
   layer 1. `optimizer.py` contains the extended list — it is byte-identical to the instructions of the second
   attempt — so `layer1` reproduces the second attempt, with the same budget (50 tool calls, 4 trials; the first
   attempt had 45 and 3). If layer 1 fails the development rule in your run, the pipeline stops rather than doing
   what the person did; `--from-stage layer1` learns it again (the optimizer is not deterministic).
2. **The per-kind gate was added after a test result.** Layer 2 as learned passed the development rule (75.1 vs
   72.1) and scored 2.2 points below layer 1 on `test90`; looking at that result by task kind suggested the gate,
   which uses only training and development games. See the discrepancy above.
3. **`test_b` was made after the first results on `test90`**, to check the idea of the gate on unused test
   variations. Both test sets were then used for every configuration.
4. **Training games with a module are the optimizer's trial games.** The games "with layer 1" that layer 2 learns
   from, and the training-game side of the per-kind gate, were the optimizer's live trial of the module it
   returned, not a separate run. The pipeline does the same (`trial_run` in `modules/l<k>.json`).

Other things to know when comparing a rerun with the paper:

- In both optimizer runs behind the paper's modules the outcome was decided by the budget: layer 1 was the
  best-scoring trialed module after the tool calls ran out (fallback rule), layer 2 was submitted on call 47 of 55.
- The same configuration differs by up to 6 points between runs of 90 games, and the modules are learned anew by a
  non-deterministic optimizer, so a rerun will not give 76.3 exactly. The research record for layer 1 alone is
  75.2 [70.4, 79.7] and for the unadapted agent 61.9 [56.8, 67.0] on the same 175 games.
- The research runs reached the model through an internal gateway by default; this release calls the OpenAI API
  directly, the route the research code also had.
- Not comparable with published ScienceWorld numbers: 60 commands at most (papers use up to 100 or task-specific
  limits), 5–6 test variations per task, no few-shot examples, another model.

## Paper settings (`configs/scienceworld.yaml`)

| setting | value |
|---|---|
| backbone | `gpt-6-luna` (agent and optimizer) |
| reasoning effort | agent `low`; optimizer `high` |
| simulator preset | `easy` (teleport command, doors open, self-watering flower pots, no electrical-safety action) |
| step limit | 60 commands per game |
| unadapted runs for layer 1 | 2 runs × 60 training games |
| optimizer, layer 1 | 50 tool calls (at least 15 before submitting), 4 live trials of 60 training games |
| optimizer, layer 2 | 55 tool calls (at least 15), 4 live trials; learned from 60 training games played with layer 1 |
| development runs | 2 per condition × 60 games (unadapted, layer 1, layer 1 + 2) |
| per-kind gate | off (see above) |
| test runs | 3 per variation × 175 variations |
| workers | 20 games in parallel |

## Metric

The simulator's final score of a game, 0–100, with partial credit for sub-goals. A negative final score (the
simulator reports −100 for a task failed for good) counts 0. Runs of the same test variation are averaged first;
the score is the mean over the 175 variations. The 95% interval is the percentile interval of 10,000 bootstrap
resamples of the variations (seed 0). Rows of games that could not be played are left out (the research records
have none, and the pipeline stops rather than score a run with such rows). Recomputing from the research records
of the paper's configuration with `score.py` gives 76.3 [71.6, 80.7], the values in the paper.

## Time and cost of a full run

Estimated from the logs and per-game records of the paper's runs (the `DONE` line and `usd` / `seconds` fields
of each run, and the optimizer's own cost line), at the list price used by `metaenv.llm` (USD 0.10 / 0.50 per million
input / output tokens), 20 workers:

| stage | wall time | cost |
|---|---|---|
| `collect` (240 games) | 20 min | $1.0 |
| `layer1` (optimizer with 4 trials of 60 games) | 30 min | $1.6 |
| `collect_l1` (120 games) | 6 min | $0.75 |
| `layer2` | 12 min | $1.4 |
| `select` (120 games) | 6 min | $0.8 |
| `evaluate` (525 games) | 30 min | $3.6 |
| total | about 1 h 45 min | about $9.2 |

A game costs about $0.005 unadapted and $0.007 with both layers, and takes 30–40 s; a run of 60–90 games takes
3–6 minutes.

## Troubleshooting

- `Exception ignored in ... ScienceWorldEnv.__del__ ... has no attribute '_gateway'` in a log: the Java process of
  one game did not start (usually too many starting at once); the runner replays such games, and the message is
  harmless if the `DONE` line reports 0 errors. If games keep failing, lower `workers`.
- `java: command not found` or py4j connection errors: the environment was not created by the setup script
  (OpenJDK comes from conda-forge inside `metaenv-scienceworld`), or another Java shadows it; check
  `conda run -n metaenv-scienceworld java -version`.
- `the split files do not match this version of ScienceWorld`: a version other than 1.2.3 is installed.
- `optimizer did not produce a module`: the optimizer used its whole budget without one successful live trial
  (possible with a very small budget such as the smoke settings); rerun the stage.
- A stage stops with "Layer 1 did not score higher ...": see "Human-in-the-loop points", item 1.
- Stray Java processes after an interrupted run: `pkill -u "$USER" -f scienceworld.jar`.
