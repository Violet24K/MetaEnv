# EB-ALFRED (EmbodiedBench)

Expected result: **MetaEnv = 81.7** task success rate (133 test tasks in 35 scenes, 3 runs each); 95% CI
[72.4, 89.5] with this repository's bootstrap (the paper prints [72.2, 89.4], see [Metric](#metric)).

```bash
bash scripts/setup/ebalfred.sh
python -m metaenv.run --benchmark ebalfred            # paper settings
python -m metaenv.run --benchmark ebalfred --smoke    # 2 development tasks, 2 test tasks, smallest optimizer budget
```

The smoke run goes through every stage in 5 to 8 minutes for 0.03 to 0.07 USD.

## Upstream

- Paper: Yang et al., *EmbodiedBench: Comprehensive Benchmarking Multi-modal Large Language Models for
  Vision-Driven Embodied Agents*, ICML 2025, arXiv:2502.09560.
- Code: <https://github.com/EmbodiedBench/EmbodiedBench>, commit `9be4e980e9cd6bcb38373cd4aab7c32724bdd401`
  (2026-05-30). The repository has no licence file at its top level; `embodiedbench/envs/eb_alfred/` carries the
  MIT licence of ALFRED. It is used unmodified: no patch is applied and no upstream file is copied into this
  repository. Of EmbodiedBench's four environments only EB-ALFRED is used.
- Dataset: <https://huggingface.co/datasets/EmbodiedBench/EB-ALFRED>, revision
  `af55cc721725ed058830fd7a8aee66c1f69efbaa`, Apache-2.0 (527 MB; the ALFRED trials the tasks restore).
- Simulator: AI2-THOR 2.1.0 (`ai2thor==2.1.0`, build `thor-201909061227-Linux64`, 390 MB download, Apache-2.0).

The task: a robot in one room (kitchen, living room, bedroom or bathroom) gets an instruction such as "Put a clean
ladle on a counter". It picks high-level skills by id from a list that depends on the scene (170 to 250 entries:
`find a X`, `pick up the X`, `put down the object in hand`, `drop the object in hand`, `open` / `close the X`,
`turn on` / `turn off the X`, `slice the X`; several instances of a type are `X`, `X_2`, ...). `find` moves the
robot next to the object, so there is no low-level navigation. An episode succeeds when the ALFRED goal
conditions hold and fails after 30 executed skills or 10 invalid actions. 300 tasks = 6 subsets x 50.

What is taken from upstream, unchanged: the environment `EBAlfEnv`, the planner `VLMPlanner` with its system
prompt, 10 text examples and reply format, the evaluator's settings (one 500x500 first-person image per planner
call, no chat history, the history of executed skills with the simulator's feedback), and the episode loop (a plan
is executed skill by skill and stops at the first invalid one). `metaenv/benchmarks/ebalfred/runner.py` replaces
upstream's `main.py` / `eb_alfred_evaluator.evaluate` with these differences, the same in every run:

1. `anthropic`, `google.generativeai`, `lmdeploy` and `torch`, imported by upstream at module level but unused
   with an OpenAI model, are replaced by empty stubs instead of being installed.
2. The model is called through `metaenv.llm` with a reasoning effort and upstream's JSON-schema response format.
   Upstream sends `temperature=0` and `max_tokens`, which do not apply to a reasoning model.
3. Upstream retries forever on any exception. Here 3 consecutive exceptions end an episode with status `error`,
   and an episode that takes more than 1200 s ends with status `timeout`; both count as failures.
4. The X display number is given by the pipeline instead of upstream's constant `1`.
5. If the font upstream draws debug text with is missing, PIL's default font is used.
6. An episode whose simulator fails is started again in a new simulator, at most 3 times; then status
   `env_error` (a failure).
7. numpy is seeded per episode (upstream counts an unparsable reply as an invalid action; kept).
8. The simulator build is kept in `$METAENV_DATA/ebalfred/ai2thor`, not in `~/.ai2thor` (AI2-THOR 2.1.0 deletes
   other builds it finds in its release directory when it starts; a separate directory keeps yours untouched).
   AI2-THOR's shared file lock on the build fails on NFS (`OSError: Bad file descriptor`); in this directory a
   failed lock is ignored, so the data directory may be on NFS.

## System requirements

- Linux x86-64, `conda`, `git`. About 2.3 GB of disk for the setup and about 0.6 GB for a full run (one PNG per
  executed skill). About 1.5 to 1.9 GB of RAM per simulator (12 in parallel by default).
- **Display.** AI2-THOR 2.1.0 is a Unity player that needs an X server with the GLX extension. It has no headless
  mode and no CloudRendering build (that came with later AI2-THOR versions).
  - *What the paper's runs used, and the default here:* an **Xvfb** (virtual framebuffer) with Mesa's software
    renderer llvmpipe: `Xvfb :<n> -screen 0 1024x768x24 +extension GLX +render -noreset`. No root, **no GPU**:
    the runs behind the paper's number used 0 MiB of GPU memory. Each pipeline stage starts its own Xvfb on a
    free display number (90 or higher) and stops it at the end (`display.number: auto`).
  - The Xvfb binary: the one on `PATH` (Debian/Ubuntu package `xvfb`), or, on a Debian/Ubuntu machine without
    it, the package file downloaded and unpacked without root by the setup script (`apt-get download xvfb`,
    `dpkg -x`) into `$METAENV_DATA/ebalfred/xvfb`; this is how the paper's machine (Ubuntu 22.04, Xvfb 21.1.4) had
    it. An unpacked Xvfb uses the system's libraries, which must be there: the X server's (`xserver-common`,
    `xkb-data`, `x11-xkb-utils` for `xkbcomp`) and Mesa's (`libgl1`, `libglx-mesa0`, `libgl1-mesa-dri` for
    `swrast_dri.so`). A machine that has an Xorg installed normally has all of them.
  - *Upstream's way:* an Xorg on an NVIDIA GPU, started as root
    (`python -m embodiedbench.envs.eb_alfred.scripts.startx 1`). To use such a server, or any running X server
    with GLX, set `display.number` to its number; the pipeline then starts nothing. Not used for the paper's
    runs; rendering is faster, results should not depend on it, but we have not run it.
  - If `xdpyinfo` is installed (`x11-utils`), AI2-THOR uses it to check the display; it is not required.
- **GPU:** none needed (see above). **Docker, KVM, ports:** not used; each simulator talks to its Python process
  on a free local port.
- Software rendering is slow and uses every core it can get: the median task takes 40 to 75 s, a scene reset 10
  to 60 s depending on the load. Keep `run.workers` well below the number of cores divided by 8.

## Setup

`scripts/setup/ebalfred.sh` (idempotent, no sudo; 5 to 20 minutes, most of it the conda environment and the
downloads; the longer time was measured with everything on NFS):

1. conda env `metaenv-ebalfred`, Python 3.9.23, packages pinned in `envs/ebalfred/requirements.lock.txt` (the
   `pip freeze` of the environment of the paper's runs). Not installed: torch, Habitat and the rest of upstream's
   `install.sh`.
2. EmbodiedBench at the pinned commit into `$METAENV_DATA/ebalfred/EmbodiedBench`, installed with
   `pip install --no-deps -e`.
3. The dataset at the pinned revision into `.../embodiedbench/envs/eb_alfred/data/json_2.1.0` (where upstream
   looks for it).
4. The simulator build into `$METAENV_DATA/ebalfred/ai2thor`.
5. An Xvfb if none is on `PATH` (see above).
6. Checks: `make_split.py` on the checkout reproduces `splits/ebalfred/`; an Xvfb starts.

## Split

Upstream has no development split. `splits/ebalfred/` (see its README) splits the 73 scenes, stratified by room
type, into 38 development scenes (167 tasks) and 35 test scenes (133 tasks); `trial48.json` is 48 development
tasks (8 per subset) for the optimizer's live trials.

## What the optimizer may and may not read

The agent, and therefore a module, receives at each planner call: the image, the system prompt with the skill
list of the scene, the instruction, and the executed skills with the simulator's feedback. Two things in this
official interface carry scene knowledge and are available to every method: the skill list names every object
type of the scene with its instance count, and the feedback of a failed action can say where an object is.

A module is a Python file with two optional hooks (standard library only):

- `prompt(text, ctx) -> str`: may add at most 1800 (layer 1) / 2500 (layer 2) characters to the planner's text;
  the original text must stay (the runner drops a result that loses it or adds more than 3000 characters).
- `on_plan(plan, ctx)`: may drop skills from the model's plan (the result must be a non-empty subsequence), or
  ask the model once more at this call with a note. It can never add or choose a skill.

`ctx` holds the instruction, the skill names, the counts of executed skills and invalid actions with their
limits, and the history of earlier calls (the model's reply, the plan, each executed skill with its feedback).
A module gets no object positions, no goal conditions, no task progress, no success signal, no simulator state,
no image. The limits (30 skills, 10 invalid actions) are unchanged.

The optimizer (`optimizer.py`, a tool-calling loop) may read:

- the development episodes of the run it is given (`base_dev` for layer 1, `l1_dev` for layer 2): every planner
  call with the model's reply, the plan, each executed skill and its feedback, and, for its analysis only, the
  fraction of goal conditions met after each skill, the ALFRED task type and success;
- the episodes of its own live trials on the 48 trial tasks (development scenes);
- the source of the runner (the tool and the prompts call it `run_alf.py`); for layer 2 the layer-1 module.

It reads nothing from the test scenes: the test split file is not passed to it, and the test runs do not exist
when it runs. Layer 1 must hold for any home: its code is checked against a word list of room, furniture, object
and appliance words and refused if it contains one. Layer 2 may state facts about the environment but must not
tell the agent which skill to take next.

## Stages

Everything is written under `runs/ebalfred/<name>/`; agent runs under `out/<tag>/` (`rows.jsonl`: one row per
episode; `<subset>_<index>/steps.jsonl`: one line per planner call; `running/`: images).

| stage | what it does | writes |
|---|---|---|
| `collect` | the unadapted agent on the 167 development tasks, one run | `out/base_dev/` |
| `layer1` | optimizer, layer 1: reads `base_dev`; offline replay of candidate modules; up to 2 live trials on the 48 trial tasks; submits the code of one of its trials | `modules/l1.py`, `l1.json`, `l1_transcript.json`, `l1_episodes.pkl`, `out/opt_l1_*` |
| `collect_l1` | the agent with `l1.py` on the 167 development tasks, one run | `out/l1_dev/` |
| `layer2` | optimizer, layer 2: reads `l1_dev` and `l1.py`; trials are played with `l1.py` and the candidate together | `modules/l2.py`, `l2.json`, ..., `out/opt_l2_*` |
| `select` | fixes the deployed modules (rule below) | `adapter.json` |
| `evaluate` | the agent with the deployed modules on the 133 test tasks, 3 runs one after the other | `out/te_r1/`, `te_r2/`, `te_r3/` |
| `score` | the metric and its interval | `score.json` |

An agent run that is interrupted continues with the tasks that have no row yet. If the settings or modules of a
run changed, the old directory is renamed `<tag>.old-<time>` and the run starts again.

Rules inside the optimizer, as in the paper's runs: `submit` is accepted only for the exact code of a trial that
ran without hook errors, and only after 14 tool calls; with 40 tool calls used, the trialed module with the best
trial score is taken instead of untrialed code.

**Selection rule.** The modules the two optimizer stages write are deployed together, Layer 1 first. In the
paper's run the Layer 2 module lost its only development trial (78.7% against 87.2% for Layer 1 alone on the
same 47 tasks; one run of 47 tasks cannot tell -8 from +4) and was deployed all the same; the test result is the
one reported. `select.keep_layer2_despite_negative_trial: true` (the default) is this rule. With `false`, Layer 2
is dropped when its trial is below its reference; that is not the paper's configuration.

## Paper settings (the defaults of `configs/ebalfred.yaml`)

| setting | value |
|---|---|
| agent model, effort | `gpt-6-luna`, `low` |
| optimizer model, effort | `gpt-6-luna`, `high` |
| planner input | one 500x500 image per call, text prompt with 10 examples, no chat history |
| episode limits | 30 executed skills, 10 invalid actions (upstream) |
| episode time limit | 1200 s (status `timeout`, counted as a failure) |
| development runs | 1 unadapted (`base_dev`), 1 with Layer 1 (`l1_dev`), 12 simulators in parallel |
| optimizer, each layer | 40 tool calls at most, 14 before a submit, 2 live trials on 48 tasks (16 simulators, 0.5 USD cap) |
| test runs | 3, each on all 133 tasks, 12 simulators in parallel |
| cost cap of one agent run | 1.0 USD by the estimate (never reached: a run costs about 0.45 USD) |

## Metric

Task success rate: `success` of an episode is 1 if the ALFRED goal conditions hold, else 0; episodes with status
`timeout`, `error` or `env_error` are failures and stay in the denominator. The runs of a task are averaged first,
then the 133 tasks. The 95% interval resamples the 35 scenes (10,000 resamples, seed 0,
`metaenv.stats.bootstrap_cluster`): tasks of one scene share the room and often the ALFRED trial.

```bash
python -m metaenv.benchmarks.ebalfred.score runs/ebalfred/paper/out/te_r1 runs/ebalfred/paper/out/te_r2 runs/ebalfred/paper/out/te_r3
```

computes the score from any set of run directories (or `rows.jsonl` files). On the result rows of the paper's
runs it gives 81.7 [72.4, 89.5]. The paper prints [72.2, 89.4]: the same estimator and the same number of
resamples, drawn with numpy's generator (seed 0) instead of Python's `random` (seed 0).

**The third test run of the paper, and time limits.** The paper's 81.7 is the mean over three test runs with
108, 109 and 109 successes of 133. The first two are as run (3 episodes each over the 1200 s limit, counted as
failures). The third was first run with the render threads capped (`LP_NUM_THREADS=2`) while 36 simulators
ran at once; slow scenes then took longer and 13 of its 133 episodes ran into the time limit (102 successes).
The 16 test tasks that had timed out in that round were run once more without the cap, and their rows replaced
the rows of the third run (109 successes; 1 timeout left). With the third run as first run the mean is 79.9
instead of 81.7. The pipeline here does not cap the render threads and does not rerun anything: an episode
over the time limit is a failure, as in the first two runs. On a machine where many episodes time out (`status`
in `score.json`), lower `run.workers` and run `--from-stage evaluate` again rather than raising the limit.

## Cost and time of a full run

From the logs of the paper's runs (one machine with 96 cores, software rendering; cost by the estimate of 0.10 /
0.50 USD per million input / output tokens):

| stage | wall time | cost |
|---|---|---|
| `collect` (167 tasks, 12 simulators) | 20 min | 0.45 USD |
| `layer1` (28 tool calls, 2 trials) | 33 min | 0.32 USD, of which trials 0.24 |
| `collect_l1` | 20 min | 0.43 USD |
| `layer2` (40 tool calls, 1 trial) | 26 min | 0.26 USD, of which the trial 0.15 |
| `evaluate` (3 x 133 tasks) | 68 to 70 min per run when 36 simulators ran at once (three conditions together); expect about 30 to 40 min per run with 12 | 1.34 USD |
| total | about 3.5 to 5 hours | about 2.8 USD |

## Differences from the procedure of the paper's runs

- Third test run: see above. No task is rerun.
- The paper's test runs were made together with two other conditions (no module; Layer 1 only) on the same
  machine, 36 simulators at once. Only the MetaEnv configuration is run here.
- The model was reached through the OpenAI API in the paper's EB-ALFRED runs as well.
- Module code with an `import` statement: the static check of the optimizer uses `sys.stdlib_module_names`,
  which Python 3.9 does not have, so `test_module` and `trial` answer such code with a tool error and the
  optimizer ends up writing modules without imports (this happened once in the paper's Layer 1 run). The
  environment pins Python 3.9 and the line is unchanged, so the behaviour is the same.
- The optimizer is one model-driven run per layer: another run writes other modules, and one evaluation run
  differs from the next on about one task in eight. Expect a score near 81.7 inside the interval, not the same
  digits.

## Troubleshooting

- `no Xvfb found`: install the package `xvfb`, or rerun the setup script on a Debian/Ubuntu machine, or point
  `display.number` to a running X server.
- The Xvfb starts but every episode ends with `env_error`: look at `runs/ebalfred/<name>/xvfb.log` and at
  `~/.config/unity3d/Allen Institute for Artificial Intelligence/AI2-Thor/Player.log`. The usual cause is a
  missing Mesa software driver (`swrast_dri.so`), so that the X server has no GLX.
- A stage stops with `the simulator did not start for any task`: the same causes; the message carries the first
  error. The failed run directory is renamed `<tag>.failed-<time>`.
- Many `timeout` rows: too many simulators for the cores of the machine; lower `run.workers` and
  `optimizer.trial_workers`.
- `tasks have no row`: the cost cap of a run was reached or a worker died; run the stage again, it continues.
- The `layer1` / `layer2` stage stops with `StopIteration`: no development episode had three planner calls, which
  the optimizer's first message needs. This can only happen with a handful of tasks (a changed smoke split).
- `optimizer did not produce a module`: the optimizer used its tool calls without a trial; run the stage again.
