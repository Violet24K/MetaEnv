# AndroidWorld

| | |
|---|---|
| Upstream | Rawles et al., *AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents*, ICLR 2025 |
| Source | <https://github.com/google-research/android_world> at commit `55ddaf5edc6f6c25673aed343907d5b9dca66f84` (Apache-2.0) |
| Our changes | `patches/androidworld/android_world.patch` (4 files, see [Patch](#patch)) |
| Tasks | 116 task templates of the `android_world` family, on 20 apps in an Android 13 emulator |
| Agent | upstream's T3A loop: text-only, the screen is the accessibility tree as a list of UI elements |
| Metric | task success rate (AndroidWorld's own checkers), 0–100 |
| Paper number | **MetaEnv 51.3**, 95% CI [43.4, 59.3] (Table 1) |

## What MetaEnv is on this benchmark

The backbone (GPT-6 Luna) and the apps are fixed. MetaEnv changes the layer between them, the T3A step loop:

- **Layer 1, general module: the protocol module.** Two rules of the step loop, in the patch and on by default:
  a reply that cannot be parsed is asked for again with a format reminder, at most twice, without using a step
  (`layer1.format_retries`); an `answer` action ends the episode (`layer1.answer_ends_episode`; upstream waits for a
  separate `status` action). **This module was written by hand** from the failures of unadapted T3A; no optimizer
  produces it, so the pipeline has no `collect` and no `layer1` stage. Setting both to `0` / `false` gives
  upstream T3A.
- **Layer 2, environment-specific module: an OS-level module written by the optimizer.** One Python file with hooks
  into the step loop (`action_prompt`, `before_action`, `after_action`, `summary_prompt`; interface at the top of
  `metaenv/benchmarks/androidworld/optimizer.py`). It may change what the agent is told, how the chosen action is
  carried out, and when the next screen is read. It gets the screen and the input layer only, no app data.

The 116 templates are split by app into two folds of 58 ([splits/androidworld/README.md](../../splits/androidworld/README.md)).
The module deployed on fold A is learned on fold B and the other way round; the score is over all 116 templates.

## What the optimizer may and may not read

For target fold X the optimizer (`optimizer.py --fold X`) gets:

- the episodes of T3A with Layer 1 on the **other** fold, all task seeds: goal, outcome, and for every step the
  element list shown, the action and reason, the element list recorded afterwards, the step summary and the prompt;
- the Python source of the agent system (`android_world/**/*.py` of the patched checkout, without tests; the
  `grep` tool skips `task_evals`);
- an offline replay of its module's hooks over recorded source-fold steps.

It never gets fold X's tasks, episodes or outcomes (`optimizer.py` refuses run directories that contain a task
outside the source fold), and it has no emulator. The module is deployed on fold X as proposed: it is not run on
emulators first and nothing is selected on outcomes.

## System requirements

- Linux x86_64 with hardware virtualization: `/dev/kvm` must exist.
- Either the user can read and write `/dev/kvm` (group `kvm`) → **native runtime**, or the user can use docker
  (group `docker`) → **docker runtime** (recommended; the container gets `--device /dev/kvm` and runs as the
  calling user). `env.runtime: auto` picks native when `/dev/kvm` is usable and docker otherwise.
- `git`, `conda`, `curl`, `unzip`. The native runtime needs the emulator's system libraries (on Debian/Ubuntu:
  `libnss3 libgbm1 libasound2 libpulse0 libxkbcommon0 libxcursor1 libxshmfence1 libgl1 libegl1` and the X11
  client libraries listed in `envs/androidworld/Dockerfile`); the docker image has them.
- Disk: about 12 GB for the SDK and AVD, 2.3 GB for the docker image, 3 GB for the conda env, and a few GB of
  emulator overlays per running emulator in `<data>/androidworld/tmp`. A full run keeps about 40 MB of
  checkpoints (screenshots are dropped at the end of each run).
- RAM and CPU: an emulator takes about 4 GB soon after boot and up to 7 GB later, and 2 cores. The paper setting
  runs 30 at once (`emulators.parallel_runs: 6` × `emulators.per_run: 5`): about 210 GB of RAM and 60 cores.
  With less, lower `parallel_runs` (keep `per_run`).
- No display or GPU is needed (`-no-window -gpu swiftshader_indirect`). Network: the setup downloads the SDK and
  the apps' APKs; runs call the OpenAI API.
- docker runtime: the container needs an IPv6 address (the emulator opens its modem on `::1`); `container.sh`
  creates the network `metaenv-androidworld-net` (`fd00:a11:2::/64`; change with `METAENV_AW_SUBNET`). Emulator ports are
  inside the container's network namespace.

## Setup

```bash
bash scripts/setup/main.sh
bash scripts/setup/androidworld.sh        # 30-50 min; METAENV_AW_RUNTIME=docker|native to force a runtime
```

It creates the conda env `metaenv-androidworld` (Python 3.11), clones upstream at the pinned commit into
`<data>/androidworld/source` and applies the patch, builds the docker image `metaenv-androidworld:1.0` (docker
runtime), installs the Android SDK (`platform-tools`, `emulator`, `platforms;android-33`,
`system-images;android-33;google_apis;x86_64`), creates the AVD `AndroidWorldAvd` (`pixel_6`) and boots it once
writable to install the AndroidWorld apps (`setup_apps.py`, upstream's emulator setup, no model call). Every
later run starts `-read-only` copies of that device.

`sdkmanager` installs the current emulator and platform-tools; the paper's runs used emulator 37.3.10,
platform-tools 37.0.3, system image revision 17 and command-line tools 12.0.

**Data directory on a local disk.** `<data>/androidworld` (`$METAENV_DATA/androidworld`, default `data/androidworld`)
holds `source/ sdk/ avd/ tmp/ home/ work/`. With the docker runtime it is the only directory the container
mounts, so the docker daemon must be able to read it: an NFS home with root squash does not work. Put it
elsewhere with `export METAENV_AW_ROOT=/local/disk/androidworld` (for the setup and for every run). The run
directory may be anywhere: for a docker run, code and outputs are staged in `<data>/androidworld/work/<run name>/`
and the outputs are copied to the run directory when an emulator stage ends. `tmp/` (emulator overlays) and
`work/` are scratch space written during runs; nothing else in the data directory changes after setup.

## Run

```bash
python -m metaenv.run --benchmark androidworld            # paper settings
python -m metaenv.run --benchmark androidworld --smoke    # 4 templates, 1 seed, 2 emulators, small optimizer budget
```

| Stage | What it does | Writes (under the run directory) |
|---|---|---|
| `collect_l1` | T3A with Layer 1 on both folds, task seeds 30, 31, 32: six runs of 58 templates, each on 5 emulators | `collect_l1/<fold>_s<seed>/ckpt_*/*.pkl.gz` (episodes), `shard_*.log`, `emu_*.log`, `collect_l1/<fold>_s<seed>.log` |
| `layer2` | for each target fold, one optimizer session on the other fold's `collect_l1` episodes | `layer2/<fold>/r1.py` (module), `r1.json` (changes with evidence, tool-call counts), `r1_transcript.json`, `layer2/<fold>.log` |
| `select` | records that each fold's single proposal is deployed as it is | `selection.json` |
| `evaluate` | T3A with Layer 1 and the module learned on the other fold; same folds, seeds and emulator counts as `collect_l1` | `evaluate/<fold>_s<seed>/…` |
| `score` | the metric below | `rows.jsonl`, `score.json` |

There is no `collect` or `layer1` stage (Layer 1 is fixed code, see above).

Resuming: an emulator stage that is run again continues where it stopped (finished tasks are skipped; a (fold,
seed) run is repeated up to `emulators.attempts` times until every task has a result, because an emulator that
dies at start loses its task list without an error record; episodes that raised an exception are moved to
`infra_failed/` and rerun). To redo a stage from nothing, delete its directory (and
`<data>/androidworld/work/<run name>/<stage>` with the docker runtime). `layer2` keeps an existing `r1.py`.

A rerun can leave more than one episode for a (template, seed) pair (in the paper's runs 4 of 116 templates
have 4 episodes instead of 3); all of them count in the template's mean.

## Paper settings (`configs/androidworld.yaml`)

| Setting | Value |
|---|---|
| Model | `gpt-6-luna` for the agent and the optimizer |
| Reasoning effort | agent `low`, optimizer `high` |
| Agent | T3A, two model calls per step (action, summary) |
| Step limit | AndroidWorld's own: 10 × task complexity, 10–60 steps |
| Layer 1 | format retries 2, `answer` ends the episode |
| Task seeds | 30, 31, 32 (one run of every template per seed) |
| Emulators | 5 per (fold, seed) run, 2 cores and 4096 MB each; 6 runs at once (30 emulators), starts 45 s apart |
| Optimizer | 1 proposal per fold; at most 80 tool calls, a submit before 35 is sent back; prompt may grow by at most 500 characters; module must pass the offline replay |
| Selection | none: the proposal is deployed on the other fold directly |

Two things are part of the protocol although they look like infrastructure:

- **`emulators.per_run` = 5.** A template's instance parameters derive from the task seed and the task list its
  emulator gets, and task *i* of a fold goes to emulator *i* mod 5.
- **Load.** How long the accessibility tree lags behind the screen depends on the host's load, and stale screens
  are one of the things a module may or may not handle. `collect_l1` and `evaluate` should run with the same
  `parallel_runs` on the same machine.

## Metric

A template's score is the mean success (AndroidWorld's `is_successful`, 0–1) over its episodes without an
exception, over all task seeds. The reported number is the mean over the 116 templates × 100. The 95% interval is
the percentile interval of 10,000 bootstrap resamples of the templates (seed 0; `metaenv.stats.bootstrap_mean`).

The score code also runs on any set of run directories:

```bash
python -m metaenv.benchmarks.androidworld.score <run dir> [<run dir> ...] --folds splits/androidworld/folds.json
```

## Expected result and variance

The paper reports 51.3 [43.4, 59.3]. A rerun generates new modules, and on this benchmark the optimizer's
proposals differ from one session to the next in which mechanisms they contain: a pair of modules that the same
optimizer proposed from another machine's episodes scored 53.1 [45.4, 61.0] when run on the paper's machine, and
T3A with Layer 1 alone scored 51.0 [43.2, 58.8] there. Expect a rerun to land within a few points of 51.3, inside
the interval, not on it.

## Cost and wall time

From the logs of the paper's runs (30 emulators on a 96-core server; estimated spend at $0.10 / $0.50 per
million input / output tokens):

| Stage | Wall time | API spend |
|---|---|---|
| `collect_l1` (6 runs) | about 1 h | about $8.7 (fold A $1.1 per run, fold B $1.8) |
| `layer2` (2 sessions) | 5–40 min each, run side by side | $0.10 + $0.13 (36 and 39 tool calls) |
| `evaluate` (6 runs) | about 1 h 10 min | about $8.2 |
| total | about 2.5–3 h | about **$17** |

(Sources: per-run spend ledgers and run logs of the Layer-1 and MetaEnv runs, the optimizer logs.) With fewer
emulators the wall time grows in proportion: an episode takes about 70 s (fold A) to 125 s (fold B) of emulator
time and there are about 700 episodes. Setup is 30–50 min once.

## Patch

`patches/androidworld/android_world.patch` against the pinned commit:

- `android_world/agents/t3a.py`: the Layer-1 protocol module (`AW_FORMAT_RETRIES`, `AW_ANSWER_ENDS`) and the
  hook interface for a Layer-2 module (`AW_OS_MODULE`; `_MetaEnvCtx`). With `AW_FORMAT_RETRIES=0 AW_ANSWER_ENDS=0`
  and no module the agent is upstream T3A. The prompts are upstream's.
- `android_world/agents/infer.py`: `MetaEnvOpenAIWrapper`, which calls the model through `metaenv.llm` (OpenAI API; key
  from `OPENAI_API_KEY`, effort from `AW_EFFORT`).
- `run.py`: agent `t3a_openai` (model from `AW_MODEL`), adb under `$ANDROID_HOME`, a `--grpc_port` flag so that
  several emulators can be used at once.
- `android_world/task_evals/utils/sqlite_utils.py`: use `pysqlite3` when installed (conda's sqlite has no FTS4,
  which one app's database needs).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `error while creating mount source path … permission denied` at `container.sh up` | the docker daemon cannot read the data directory (NFS home); set `METAENV_AW_ROOT` to a local disk and run the setup again |
| `emulator -accel-check` fails | no usable KVM in this runtime: check `/dev/kvm` and its group; use the docker runtime if the user is not in group `kvm` |
| emulator exits at start with a modem / `::1` error in `emu_*.log` | the container has no IPv6 address; remove a hand-made network and let `container.sh` create it |
| a lane ends with missing tasks | an emulator died; run the stage again (it resumes). If it repeats, lower `emulators.parallel_runs` (memory) |
| app setup prints "Failed to automatically setup app …" for Contacts, OpenTracks or Chrome | upstream's setup did not find a permission dialog; the paper's device setup printed the same warnings. For OpenTracks it is harmless when `adb shell dumpsys package de.dennisguse.opentracks \| grep granted=true` lists its permissions |
| Bluetooth tasks fail | the emulators run without the shared `netsimd` (it crashed all emulators at once under load), so Bluetooth is not emulated; the paper's runs have the same limitation |
| disk fills under `<data>/androidworld/tmp` | overlays of dead emulators; they are removed at the next run when no emulator of the user is alive |
| many memory-related emulator deaths | 7 GB per emulator late in a run; lower `emulators.parallel_runs` |
