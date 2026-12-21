# SimuHome

Expected result: **MetaEnv = 72.0** success rate, 95% CI [67.3, 76.6] (300 test episodes in 178 homes, 1 run each;
216 of 300 in the paper's run).

```bash
bash scripts/setup/simuhome.sh
python -m metaenv.run --benchmark simuhome            # paper settings
python -m metaenv.run --benchmark simuhome --smoke    # 2 development and 2 test episodes, smallest optimizer budget
```

## Upstream

- Paper: Seo et al., *SimuHome: A Temporal- and Environment-Aware Benchmark for Smart Home LLM Agents*, ICLR 2026,
  arXiv:2509.24282, <https://openreview.net/forum?id=LCS1WsGvha>.
- Code and episodes: <https://github.com/holi-lab/SimuHome>, commit `83d28837b69f0cbf1bc02ed5334cb8b561a9d54d`,
  licensed CC BY-NC-ND 4.0. Used unmodified from a clone: no patch is applied and no upstream file is copied into
  this repository.
- A time-accelerated smart-home simulator built on the Matter protocol, with 600 episodes. A user sends one message
  (a question about the home, a complaint about a room, a request to control devices now, a request to schedule
  actions; half of the episodes rest on a wrong premise or cannot be fulfilled). The agent answers through tools
  (rooms, devices, attributes, room states, commands, attribute writes, workflows) and ends with `finish`.
  12 groups: query type (qt1, qt2, qt3, qt4-1, qt4-2, qt4-3) x feasible / infeasible, 50 episodes each.

What is taken from upstream: the ReAct agent (`src/agents/strategies/react_agent.py`), its system prompt and
one-shot example, the tools, the 20-step limit, the simulator, and the evaluators, all through upstream's own
`run_single_config`. `metaenv/benchmarks/simuhome/runner.py` replaces `simuhome eval-start`, with these differences:

- The model is called through `metaenv.llm` with a reasoning effort. Upstream sends temperature 0 and a seed; the
  reasoning models refuse a temperature, so neither is sent.
- Judge panel: three calls as upstream, to GPT-6 Luna at effort low instead of gpt-5-mini. The judges decide the
  question tasks and the infeasible tasks; the other tasks are scored from the simulator state.
- One simulator process per worker (upstream: one per model), so that episodes run in parallel.
- An agent that runs out of steps, gives three invalid replies in a row or exceeds the workflow polling budget is a
  failed episode. Upstream files this as an infrastructure error and retries it. Network, API and simulator errors
  are retried (3 attempts in all) and then count as failures. An episode has 600 seconds.
- Episode records are written to the run directory, not into the source tree.

## System requirements

- Linux, `git`, `conda`. No docker, no GPU, no display, no KVM, no root.
- Disk: about 20 MB for the clone and 0.5 GB for the environment; a full run writes about 60 MB.
- RAM: a simulator process and a worker take a few hundred MB together; 16 workers fit in 8 GB.
- Ports: every worker starts `python -m src.simulator.api.app` (FastAPI / uvicorn) and talks to it over HTTP.
  By default the port is a free one chosen by the system; set `simulator.port_base: N` to use ports N, N+1, ...
  (one per worker). Upstream's server binds all interfaces (0.0.0.0) and has no authentication: on a machine
  reachable from outside, block these ports with a firewall. `simulator.host` is the address the workers use.
- Internet access for the OpenAI API (and during setup). Besides the chat model, upstream's `get_cluster_doc`
  tool embeds the agent's query with the OpenAI embeddings API (`OPENAI_API_KEY`, model
  `text-embedding-ada-002`, langchain's default) to search the Matter documentation index shipped with upstream; this is the only call that does not go
  through `metaenv.llm`, and it is not in the spend estimate.

## Setup

`scripts/setup/simuhome.sh` (idempotent, a few minutes):

1. conda environment `metaenv-simuhome`: Python 3.13 and `envs/simuhome/requirements.lock.txt` (the versions of
   upstream's `uv.lock` at the pinned commit). Upstream is not installed as a package: the scripts import it from
   the clone;
2. the clone at the pinned commit in `$METAENV_DATA/simuhome/SimuHome`, then an import check and a check that
   `make_split.py` reproduces the split files from it.

## Split

Details and the generating rule: `splits/simuhome/README.md`.

- The 600 episodes are divided by initial home into 300 development and 300 test episodes (177 and 178 homes),
  25 per group on each side; no home is on both sides.
- Of the development side, the pipeline plays 180 episodes (`dev180.json`, 15 per group): all 180 with the
  unadapted agent; 60 of them (`dev_trial.json`, 5 per group) are the tasks of the optimizer's live trials, and the
  other 120 (`dev120.json`) are played once more with the general module.
- `test.json` is read only by the `evaluate` and `score` stages.

## What the optimizer may and may not read

The optimizer (`optimizer.py`, GPT-6 Luna at effort high, a tool-calling loop) is given:

- the development episodes of the runs named on its command line: per step the text a module added, the thought,
  the tool call and the observation, and, for analysis only, the group of the task, whether the episode passed, the
  evaluator's result and the goals the evaluator checks;
- an offline replay of those episodes through a candidate module (no model call), and live trials of a candidate
  on the 60 trial tasks, compared with the reference episodes on the same tasks;
- three source files: the runner and upstream's `react_agent.py` and `tools.py`; and in its first message the
  agent's system prompt with the tool table.

It is not given any test episode, test home or test result, and the stages that call it do not receive the test
split. A module itself sees only what the agent sees: the query, the user's location, the current time, the tool
names and the episode's own history of calls and observations (no goals, no expected values, no score). A module
may append text to the last user message of a call (`prompt`: at most 1800 characters for the general module and
2500 for the environment-specific one, 4500 together; the text is not kept in the history) and may ask for one
retry of a reply with a note (`on_action`: at most 6 per episode). It cannot choose or change an action. The
general module may not contain smart-home vocabulary (a word list is checked); the environment-specific module is
asked to state facts about the simulator, not the next action. A submission is accepted only for the exact code of
one of the optimizer's own trials without hook errors.

## Stages

| Stage | What it does | Writes (under `runs/simuhome/<name>/`) |
|---|---|---|
| `collect` | the unadapted official ReAct agent on `dev180` | `runs/base_dev/` (`rows.jsonl`, `episodes/`) |
| `layer1` | optimizer, layer 1: 40 tool calls, 2 live trials on `dev_trial` | `modules/l1.py`, `l1.json`, `l1_transcript.json`; `runs/opt_l1_<session>_t<n>/`, `.py`, `.log` |
| `collect_l1` | the agent with the general module on `dev120` | `runs/l1_dev120/` |
| `layer2` | optimizer, layer 2: 48 tool calls, 3 live trials. Its episodes are `l1_dev120` plus the trial of the submitted general module (60 + 120 = 180 episodes with layer 1) | `modules/l2.py`, `l2.json`, `l2_transcript.json`; `runs/opt_l2_<session>_t<n>/` |
| `select` | freezes the adapter: both submitted modules. There is no further selection rule on SimuHome | `adapter/l1.py`, `adapter/l2.py`, `adapter/adapter.json` |
| `evaluate` | the agent with both modules on `test` | `runs/l12_te/` |
| `score` | success rate and interval | `score.json` |

`logs/` holds the output of every runner and optimizer call. The runner and the optimizer do not resume: a stage
that is run again starts over, and moves what an earlier attempt left to `superseded/`. Nothing is written into the
repository or the data directory.

## Paper settings (`configs/simuhome.yaml`)

| Setting | Value |
|---|---|
| Backbone | `gpt-6-luna` (agent, judges, optimizer) |
| Reasoning effort | agent and judges `low`; optimizer `high` |
| Step limit | 20 model replies per episode |
| Runs per test episode | 1 |
| Layer 1 optimizer | 40 tool calls (at least 14 before a submission), 2 live trials of 60 episodes |
| Layer 2 optimizer | 48 tool calls (at least 14), 3 live trials of 60 episodes |
| Workers | 16 |
| Episode timeout, attempts | 600 s, 3 |

The `budget_usd` entries stop an agent run from starting new episodes above an estimated spend. They are guards,
not part of the protocol: a stage fails if an episode was left out.

## Metric

Success rate: the percentage of the 300 test episodes with evaluator score 1. Every row counts; an episode that
ended without `finish`, on a timeout or on an error is a failure. With more than one run, runs are averaged within
an episode first. The 95% interval is a percentile bootstrap that resamples the 178 homes (10,000 resamples,
seed 0, `metaenv.stats.bootstrap_cluster`). `score.json` also lists the rate per group.

The score code runs on any saved rows:

```bash
python -m metaenv.benchmarks.simuhome.score <run directory or rows.jsonl> --split splits/simuhome/test.json
```

The backbone is sampled without a seed, the optimizer writes different modules in every run, and the test set is
played once, so a rerun will not give exactly 72.0; the interval above describes the test sample only.

## Time and cost

From the logs of the run behind the paper's number (16 workers; USD at 0.10 / 0.50 per million input / output
tokens, the estimate `metaenv.run` prints):

| Stage | Wall time | USD |
|---|---|---|
| `collect` (180 episodes) | 8 min | 0.82 |
| `layer1` (37 tool calls, 2 trials) | 11 min | 0.71 |
| `collect_l1` (120 episodes) | 6 min | 0.60 |
| `layer2` (47 tool calls, 3 trials) | 15 min | 1.16 |
| `evaluate` (300 episodes) | 14 min | 1.59 |
| Total | about 55 min | about 4.9 |

An episode takes about 30 seconds on average and up to 3.5 minutes (scheduling tasks wait for simulated time), and
costs about 0.005 USD. The test run was timed while two other runs shared the machine and the API.

## Troubleshooting

- `simulator did not start`: the port is taken (with `port_base`) or the environment is incomplete; run
  `cd $METAENV_DATA/simuhome/SimuHome && SERVER_PORT=8000 conda run -n metaenv-simuhome python -m src.simulator.api.app`
  to see the error.
- `... episodes not started (budget ... reached)`: raise the stage's `budget_usd` and run the stage again.
- `optimizer did not produce a module`: the optimizer used its tool calls without a trial that could be submitted
  (possible with very small budgets); run the stage again.
- Rows with `end: infra_error`: the API or the simulator failed three times for that episode (rate limits, network).
  They count as failures; lower `workers` and run the stage again.
- `get_cluster_doc` fails inside episodes: the embeddings call needs `OPENAI_API_KEY` and access to an embedding
  model.
