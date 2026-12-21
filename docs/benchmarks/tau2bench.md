# τ²-bench

Customer-service conversations with a simulated user, domain tools and a domain policy, in three domains (airline,
retail, telecom). The agent must reach the right final state while following the policy.

- Paper: *τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment*, arXiv:2506.07982.
- Upstream: <https://github.com/sierra-research/tau2-bench>, pinned to commit
  `768f3d8fe8528b4f32a5096f9ed008ae50f48ead` (version 2.0.0 plus later commits), MIT license. Used unmodified: there
  is no patch. Our runner registers its agent through upstream's public registry and replaces one function at run time
  (see "Model route").
- Expected result of the full pipeline: **MetaEnv = 74.5** task pass rate (95% interval [67.0, 81.5]) on the 100 test
  tasks. Scores of this benchmark version are not comparable with τ-bench 1.x, and, because the user simulator is not
  upstream's default model, not with the public leaderboard either.

## Requirements

- Linux or macOS, conda, git, network access. No GPU, no Docker, no display, no open ports.
- Disk: 1.1 GB for the upstream checkout (it contains the task data) and 0.6 GB for the environment. RAM: under 2 GB
  per runner process.
- `OPENAI_API_KEY` with access to `gpt-6-luna` and to `gpt-5.4-mini-2026-03-17` (upstream's judge for
  natural-language assertions; 40 of the 114 retail tasks need it, 11 of them in the test split).

## Setup

```bash
bash scripts/setup/main.sh          # once: the main environment metaenv-main
bash scripts/setup/tau2bench.sh     # environment metaenv-tau2bench (Python 3.12) + upstream at the pinned commit
```

The second script clones the pinned commit into `$METAENV_DATA/tau2bench/tau2-bench` (default `data/tau2bench/tau2-bench`),
installs the pinned packages of `envs/tau2bench/requirements.lock.txt` and the upstream package in editable mode, and
checks that upstream's split equals `splits/tau2bench/`. About 5 minutes.

## Run

```bash
python -m metaenv.run --benchmark tau2bench            # everything, paper settings
python -m metaenv.run --benchmark tau2bench --smoke    # airline only, 2 + 2 tasks, smallest optimizer budget
python -m metaenv.run --benchmark tau2bench --list-stages
```

The smoke run goes through all seven stages on the airline domain (2 training and 2 test tasks, one run per stage,
20 optimizer tool calls and one trial per layer): about 5 minutes and $0.10. Its score is not meaningful.

## Splits

Upstream's own split of each domain (`data/tau2/domains/<domain>/split_tasks.json`): train 30 / 74 / 74 and test
20 / 40 / 40 tasks (airline / retail / telecom). Everything is learned on train; the 100 test tasks are only used by
the `evaluate` stage. See `splits/tau2bench/README.md`.

## What the optimizer may read

The optimizer (`metaenv/benchmarks/tau2bench/optimizer.py`) is the backbone model with tools. It may read:

- the agent's conversations on **training** tasks: every message, tool call and tool result, the outcome and which
  reward component failed, the task's reference actions and which reference writes are missing or extra, the user's
  script, and how each retry asked by a module went;
- the domain policies and the tool schemas as the agent sees them;
- source code: the runner, upstream's agent, orchestrator and user simulator, and each domain's `tools.py`,
  `data_model.py`, `user_tools.py` (layer 2: only its own domain);
- **live trials**: the agent with a candidate module on a fixed sample of training tasks, compared with the earlier
  runs of the same tasks.

It never reads test tasks, test results or the evaluator. Layer 1 is checked statically: a module that names a
domain, a domain term or `ctx.domain` is refused.

## What a module can do

A module is a Python file with optional hooks on the agent loop: `system_prompt`, `tool_description`, `on_user`,
`after_tool`, `before_send` (may ask the model to reconsider its draft, at most twice per turn), `format_message`
(may only unwrap or delete text). A module cannot write a message or a tool call: every action sent is the model's.
Tools, tasks, user simulator and scoring are untouched. Without a module the agent is upstream's `LLMAgent`.

## Stages

Outputs are under `runs/tau2bench/<name>/` (`<name>` = `paper` or `smoke`). A run tag `<tag>` has one directory per
domain, `out/<tag>/<domain>/`, with `results.json` (upstream format, all conversations), `rows.jsonl` (one line per
conversation), `extra.jsonl`, `events.jsonl` (module retries), and a console log `out/<tag>_<domain>.log`.

| stage | what it does | writes |
|---|---|---|
| `collect` | unadapted agent on the train split of every domain, 2 runs | `out/base_tr1`, `out/base_tr2` |
| `layer1` | optimizer, layer 1: one general module from the conversations of all domains | `modules/l1.py`, `l1.json` (changes, trials, sample), `l1_transcript.json`, `l1_episodes.pkl`; trials in `out/opt_l1_*` |
| `collect_l1` | agent + layer 1 on the train split, 2 runs | `out/l1_tr1`, `out/l1_tr2` |
| `layer2` | optimizer, layer 2: one candidate module per domain, from that domain's first run with layer 1 | `modules/candidates/l2_<domain>.py` (+ `.json`, transcript, episodes); trials in `out/opt_l2_*` |
| `select` | agent + layer 1 + candidate on the train split, 2 runs; applies the selection rule | `out/l12_tr1`, `out/l12_tr2`, `selection.json`, kept modules as `modules/l2_<domain>.py` |
| `evaluate` | agent + layer 1 + the domain's kept layer 2 (if any) on the test split, 2 runs | `out/metaenv_te1`, `out/metaenv_te2` |
| `score` | the metric and its interval | `eval_rows.jsonl`, `score.json` |

**Selection rule.** A domain's layer-2 module is deployed only if the pass rate on the domain's full train split with
layer 1 + layer 2 is strictly higher than with layer 1 alone, two runs each (a task's score is its mean over the
runs). Otherwise the domain is evaluated with layer 1 only. The rule reads training runs only. In the paper's run the
airline module was kept (80.0% against 73.3%) and the retail and telecom modules were rejected (75.7% against 77.0%,
58.8% against 61.5%).

Resuming: a stage that is interrupted can be started again; upstream resumes a run directory and repeats only the
conversations that are missing. A module that already exists is not learned again (delete the file to relearn it).
To start over with other settings, use a new `--name`. If an optimizer ends without a module ("optimizer did not
produce a module": it never ran a trial without hook errors), rerun the stage.

## Paper settings (`configs/tau2bench.yaml`)

| setting | value |
|---|---|
| backbone / agent | `gpt-6-luna`, reasoning effort `low`, upstream `LLMAgent` with module hooks |
| user simulator | `gpt-6-luna`, effort `low`, upstream prompts (upstream's default model is not used) |
| judges | communicate-info: `gpt-6-luna`, effort `low` (semantic scorer); natural-language assertions: upstream default `gpt-5.4-mini-2026-03-17`, effort `low` |
| step limit / error limit | 200 / 10 (upstream defaults), one trial per run |
| concurrency | 8 conversations per runner process (10 in optimizer trials) |
| runs and seeds | collect 2 (301, 302); with layer 1 2 (301, 422); selection 2 (421, 422); test 2 (501, 502) |
| optimizer | `gpt-6-luna`, effort `high`; at least 20 tool calls before submitting; only code that ran in a trial without hook errors is accepted |
| layer 1 budget | 60 tool calls, 3 trials on 14 training tasks per domain (8 failed + 6 passed), reads both unadapted runs |
| layer 2 budget | 55 tool calls, 3 trials on up to 18 training tasks of the domain (10 failed + 8 passed), reads the first run with layer 1 |

Seeds only set upstream's per-conversation seeds; the model calls are not deterministic, so a rerun gives close but
not identical numbers, and different modules may be learned.

## Model route

Upstream sends model calls through LiteLLM, which drops `reasoning_effort` for this model name, so the model would
run at the API's default effort. The runner therefore replaces `tau2.utils.llm_utils.completion` at run time
(`direct_completion` in `runner.py`): calls to the agent, user-simulator and communicate-judge models go straight to
the OpenAI **Responses API** with the requested effort (the effort reported in the reply is asserted on every call;
reasoning items are not carried between turns). Calls to any other model, i.e. the natural-language-assertion judge,
keep upstream's LiteLLM route. The paper's number was produced on this Responses route. The optimizer's own calls go
through `metaenv.llm`.

## Metric

Task pass rate in percent. A conversation passes when upstream's reward is ≥ 1 (final database state equal to the
reference, assertions on the user's device and account in telecom, and on some tasks facts told to the user or
natural-language assertions). Conversations without a reward (infrastructure errors) are not counted. The runs are
averaged within a task first, then over the 100 test tasks of the three domains together. The 95% interval is the
percentile interval of 10,000 bootstrap resamples (seed 0) of **tasks**, i.e. (domain, task) pairs.

The score code runs offline on any row files:

```bash
python -m metaenv.benchmarks.tau2bench.score runs/tau2bench/paper/out/metaenv_te*/*/rows.jsonl
python -m metaenv.benchmarks.tau2bench.score --select L1=<rows>,<rows> L12=<rows>,<rows>     # the selection rule
```

## Time and cost of a full run

Estimated from the per-conversation rows (`seconds`, `agent_usd`, `user_usd`) and the runner console lines
(`DONE <tag> <domain>: ...; <seconds>s`) of the original runs, and from the optimizer reports (`<module>.json`:
`usd`, `trials`):

- A conversation takes about 30 s and costs about $0.01 ($0.014 in telecom). One run of a train split takes 5 to
  8 minutes per domain at concurrency 8.
- Conversations: collect 356 ($3.5), runs with layer 1 356 ($3.9), selection 356 ($4.1), test 200 ($2.0), optimizer
  trials about 280 ($3.0); the optimizer's own model calls about $0.6. **About $17 in total.**
- Wall time about 2 hours with `workers: 3`: the runs 12 to 17 minutes per stage, the layer-1 optimizer about
  30 minutes, the three layer-2 optimizers about 25 minutes in parallel.

`runs/tau2bench/<name>/usage.jsonl` logs the tokens of every model call (tag `tau2`: runner calls on the Responses
route; `tau2-opt`: optimizer; `tau2-upstream-route`: the natural-language-assertion judge, whose cost estimate uses
the `METAENV_PRICES` of the backbone and is therefore only indicative).

## Troubleshooting

- `upstream source not found`: run `scripts/setup/tau2bench.sh`; if `METAENV_DATA` was set then, set it again.
- `effort ... != requested ...` (assertion): the API did not apply the requested reasoning effort to this model;
  check the model name in the configuration.
- Errors for `gpt-5.4-mini-2026-03-17` in retail: the key has no access to upstream's judge model; those
  conversations end without a reward and are reported as `n_unscored_conversations` in `score.json`.
- Rate limits: lower `concurrency` and `workers` (results do not depend on them).
- A changed configuration in an existing run directory mixes old and new conversations: use `--name <new>`.
- Upstream prints a warning that voice dependencies are not installed; the text tasks do not need them.
