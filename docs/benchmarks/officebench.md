# OfficeBench

Expected result: **MetaEnv = 56.5** task pass rate, 95% CI [51.2, 62.0] (300 task instances, 2 runs each).

```bash
bash scripts/setup/officebench.sh
python -m metaenv.run --benchmark officebench            # paper settings
python -m metaenv.run --benchmark officebench --smoke    # 9 task instances, smallest optimizer budget
```

## Upstream

- Paper: Wang et al., *OfficeBench: Benchmarking Language Agents across Multiple Applications for Office
  Automation*, arXiv:2407.19056.
- Code and tasks: <https://github.com/zlwang-cs/OfficeBench>, commit
  `b978b808667c32b52ce19a67ce1def1de9ae02b7`, Apache License 2.0. Used unmodified; no patch is applied and no
  upstream file is copied into this repository.
- 300 task instances (167 task templates with 1 to 5 subtask variants) over 9 apps (excel, word, pdf, calendar,
  email, ocr, llm, shell, system): 93 / 95 / 112 instances need 1 / 2 / 3 apps. The agent emits one action per step
  as a Python/JSON dict; the framework runs it as a script inside a docker container and returns what the script
  prints. Checks inspect the files left in the container's `/testbed`.

What is taken from upstream: the environment (`utils/env.py`), the policy and its prompts (`utils/policies.py`),
the apps (`apps/`), the checks (`utils/evaluate.py`), the 20-step limit. `metaenv/benchmarks/officebench/runner.py`
replaces upstream's `agent_interact.py` and `evaluation.py`, with these differences:

- The model is called through `metaenv.llm` with a reasoning effort. Upstream's call does not run with the current
  OpenAI SDK, and `temperature=0`, `max_tokens=1024` do not apply to reasoning models.
- The `llm` app is answered on the host by the same model. Upstream copies an API key into the image and calls
  gpt-3.5-turbo from inside the container; our image holds no key.
- One container per worker, reused from episode to episode and reset by upstream's own reset (`git reset --hard;
  git clean -fd` in the container).
- Episodes are written to the run directory, not into the source tree.
- Image (`envs/officebench/Dockerfile`): upstream's `docker/Dockerfile` with ubuntu pinned to 22.04 (pip in
  `ubuntu:latest` refuses system installs), no key file, and the Python packages pinned
  (`envs/officebench/image-requirements.lock.txt`; upstream pins only `openai`).

## System requirements

- Linux, `git`, `conda`, and a docker daemon the user can reach without sudo (group `docker`, or rootless docker
  with `DOCKER_HOST` set). No GPU, no display, no KVM, no open ports.
- Disk: 4.5 GB for the image, 45 MB for the source, about 1 GB for the host environment; a full run writes on the
  order of 1 to 2 GB (episodes with the final container files, and the episode files handed to the optimizer:
  about 0.6 GB in the research runs, because some unadapted episodes contain observations of several million
  characters).
- RAM: about 1 GB per worker container is ample. Internet access for the OpenAI API (and during setup).
- The docker CLI copies files between the host and the containers (`docker cp`), so the data and run directories
  must be readable by the user who runs the pipeline; the daemon itself does not need to read them.

## Setup

`scripts/setup/officebench.sh` (idempotent, about 15 minutes, most of it the host packages and the image):

1. conda environment `metaenv-officebench`: Python 3.12.16 and `envs/officebench/requirements.lock.txt` (host side:
   runner, upstream's environment classes and checks, optimizer);
2. upstream source at the pinned commit in `$METAENV_DATA/officebench/source`. The script also creates the three
   directories `testbed/{data,emails,calendar}` of every task, which upstream's environment would otherwise create
   in the source tree the first time a task is run; with them in place a run writes nothing into the data directory;
3. docker image `metaenv-officebench:1.0` (override the tag with `METAENV_OFFICEBENCH_IMAGE` and `image:` in the config).

## Split

`splits/officebench/folds.json`: two folds of 150 instances, grouped by workflow family (the kinds of artifact a
task's checks inspect); a family is never divided and both folds use the same 9 apps. See
`splits/officebench/README.md`. Transfer runs in both directions: the modules deployed on fold A are built from
fold B's episodes only, and the reverse. The score is over all 300 instances.

## What the optimizer may and may not read

The optimizer (`optimizer.py`, GPT-6 Luna at effort `high`) builds the modules deployed on fold X. It is given:

- the episodes of the **other** fold only: per step the prompt, the raw reply, the executed action and the
  observation; per episode the task instruction (which is part of every prompt), whether it passed, the name of the
  first failed check function (for example `evaluate_contain`; if a check raised, the first 60 characters of
  `error: <message>`), the number of steps and how it ended;
- the source of the agent system: `apps/`, `utils/policies.py`, `utils/env.py`, `utils/helper.py`, `intercode/`,
  and the runner (shown under the name `run.py`);
- an offline replay of the recorded steps through a candidate module (`test_module`).

It cannot read: any episode of fold X, the task files (`tasks/`: check definitions, input files), the evaluator
(`utils/evaluate.py`, and `checks.py` of this package). The tools enforce this (`READABLE` in `optimizer.py`); its
`python` tool runs in an isolated interpreter that is handed the episode list and nothing else, although it is
not a security sandbox.

**Which outcome the optimizer sees.** In the paper's runs the modules were built before the defect in upstream's
email check was found (see Metric), so the pass/fail shown to the optimizer was upstream's unchanged check
(`is_pass`), while the reported score uses the corrected check (`is_pass_fix`). The default configuration
reproduces exactly that (`optimizer.outcome: is_pass`, `score.outcome: is_pass_fix`). One visible consequence in
the paper's modules: Layer 2 of fold B saw every `send_email` episode of fold A fail, attributed it to the stored
file name, and added a `filename` parameter that does not help. Set `optimizer.outcome: is_pass_fix` to show the
optimizer the corrected outcomes instead; that is not the paper's setting.

## Modules

A module is a Python file with any of four hooks into the step loop (`runner.py`, `module_loop`):
`action_prompt(prompt, ctx)`, `on_reply(reply, ctx)`, `before_action(action, ctx)`,
`after_action(action, observation, ctx)`; several modules apply in the order given. A hook that raises is skipped
for that call. Without modules the runner executes upstream's own loop (`LLMPolicy.forward`).

- **Layer 1** (general): how the fixed model behaves as an agent in this system whatever the app (reply protocol,
  limits, termination). A module whose code names an app or file format is rejected.
- **Layer 2** (application-specific): the apps' operations (documentation, execution, observations, missing
  operations), built from episodes recorded with Layer 1 applied.

A submitted module is accepted when the offline replay over the source episodes raises no error, keeps the prompt
ending `##Command:`, imports only the standard library and adds at most 800 characters to a prompt. The first
accepted submission is the module: one proposal per module, no selection among candidates, and no test outcome is
ever consulted.

## Stages

| stage | what it does | writes (under the run directory) |
|---|---|---|
| `collect` | unadapted upstream agent on all 300 instances, 2 runs (`base`, `base2`) | `episodes/base*/`, `rows/base*.jsonl` |
| `layer1` | per fold X: optimizer, layer 1, on both unadapted runs of the other fold | `mods/X/l1.py` (+ `.json`, `_transcript.json`, `episodes_l1.pkl`) |
| `collect_l1` | per fold X: `mods/X/l1.py` on the other fold, 1 run (`l1X_tr`) | `episodes/l1X_tr/`, `rows/l1X_tr.jsonl` |
| `layer2` | per fold X: optimizer, layer 2, on `l1X_tr`, with the Layer 1 code in the prompt | `mods/X/l2.py` (+ …) |
| `select` | records each fold's adapter = its two modules; there is nothing to choose | `adapter.json` |
| `evaluate` | per fold X: Layer 1 + Layer 2 of X on fold X, 2 runs (`l12X_r1`, `l12X_r2`) | `episodes/l12X_r*/`, `rows/l12X_r*.jsonl` |
| `score` | pass rate and interval over the four evaluation runs | `score.json` |

An episode directory holds `result.json`, `env_history.json`, `llm_history.json`, `trace.json` (runs with modules)
and `testbed/` (the container's `/testbed` at the end, which the checks read). Worker and optimizer logs are in
`episodes/logs/`.

Resuming: an agent run skips instances that already have a `result.json`, and the optimizer skips a module that
already exists. `--stage <name>` therefore completes a stage rather than redoing it; to redo, delete the
corresponding `episodes/<tag>` or `mods/<fold>/l<k>.*` first. If a container failure leaves an episode without a
result, the stage reruns the missing ones once (`run.retry_missing`) and prints a warning for any still missing.

## Paper settings (`configs/officebench.yaml`)

| setting | value |
|---|---|
| backbone | `gpt-6-luna`, reasoning effort `low` in every agent run |
| optimizer | `gpt-6-luna`, reasoning effort `high`; 60 tool calls, at least 25 before a submission is accepted |
| step limit | 20 (upstream's) |
| source runs for Layer 1 | 2 unadapted runs of the opposite fold (300 episodes per fold) |
| source runs for Layer 2 | 1 run of the opposite fold with Layer 1 (150 episodes) |
| evaluation | Layer 1 + Layer 2, each of the 300 instances run 2 times |
| outcome shown to the optimizer / scored | `is_pass` / `is_pass_fix` |
| workers | 8 containers (the research runs used 10 to 16; this does not affect results) |

## Metric

Pass rate: an instance passes when all of its checks pass. The two runs of an instance are averaged, then the mean
over the 300 instances is taken; the interval is the percentile interval of 10,000 bootstrap resamples (seed 0) of
**task instances**. Episodes that end with an error count as failed runs.

Every result row stores two outcomes (`checks.py`):

- `is_pass`: upstream's checks unchanged;
- `is_pass_fix`: the same, except that the email content check reads the stored testbed. **This is the paper's
  metric.**

Upstream's `evaluate_contain` with `doc_type: email` calls `email_list_emails.list_emails(username, testbed_dir,
-1)`, and that function reads the literal path `/testbed/emails/<username>`, not `testbed_dir`. The checks run on
the host (also in upstream's `evaluation.py`), where `/testbed` does not exist, so the email text is always "No
emails found." and the check fails whatever the agent sent; its fallback loop over accounts uses an unbound name
and raises. 49 of the 300 instances have such a check (37 in fold A). The corrected check parses
`<testbed>/emails/<account>/*.eml` and applies upstream's own matching to the same text layout. With upstream's
unchanged checks the paper's four evaluation runs give 48.7 instead of 56.5 (`score_with_upstream_checks` in
`score.json`).

The score code runs on any directory of row files:

```bash
python -m metaenv.benchmarks.officebench.score --rows runs/officebench/paper/rows
```

## Cost and time

From the result rows and logs of the research runs (per-episode `usd` and `seconds`; optimizer `.json` files and
file times; prices 0.10 / 0.50 USD per million input / output tokens):

| stage | API estimate | episode-seconds |
|---|---|---|
| `collect` (2 x 300 episodes) | $1.75 | 15,600 |
| `layer1` (2 optimizer runs) | $0.21 | 6 to 8 min each |
| `collect_l1` (2 x 150) | $0.76 | 7,500 |
| `layer2` (2 optimizer runs) | $0.29 | 5 to 6 min each |
| `evaluate` (4 x 150) | $1.29 | 12,700 |
| total | about $4.3 | 35,900 |

With 8 workers the agent runs take about 75 minutes (26 s per episode at low load; one run of 300 episodes took
15 minutes with 8 containers), the optimizer about 15 minutes: roughly 1.5 hours in all.

`--smoke` runs all stages on 9 instances (template `1-2` of fold A, `1-11` of fold B) with an optimizer budget of
12 tool calls and one evaluation run: about 6 minutes and $0.10.

## Troubleshooting

- `OfficeBench source not found`: run `scripts/setup/officebench.sh` (with the same `METAENV_DATA`).
- `docker.errors.ImageNotFound`: the image tag in the config (`image:`) does not exist; the setup script builds
  `metaenv-officebench:1.0`.
- `permission denied while trying to connect to the Docker daemon socket`: add the user to the `docker` group, or
  for rootless docker `export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock`.
- A run prints `N of M subtasks have results` with N < M: a container call failed (`TASK FAILED TO RUN` in
  `episodes/logs/<tag>_worker_*.log`) or `run.budget_usd` was reached. Rerun the stage; finished episodes are kept.
- Containers named `metaenv-officebench-<run name>-<tag>-w<k>` are removed when a run ends. After a killed run remove
  leftovers with `docker rm -f $(docker ps -aq --filter name=metaenv-officebench-)`.
- `optimizer did not produce a module`: the optimizer's submissions were all rejected by the offline replay within
  its budget (possible with very small budgets, as in `--smoke`). Rerun the stage; the transcript of a finished
  optimizer run is in `mods/<fold>/l<k>_transcript.json`.
- Run-to-run variation: the model is sampled, and the modules are regenerated by a sampled optimizer, so a full run
  gives a score near the paper's, not the identical number.
