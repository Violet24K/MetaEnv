# StarCraft II (TextStarCraft II)

The agent plays full games of StarCraft II as Protoss against the game's built-in AI through the text interface
of TextStarCraft II. MetaEnv builds two Python modules that sit between the frozen model and that interface; the game,
the opponent and the bot that executes actions are unchanged.

| | |
|---|---|
| Upstream paper | Ma et al., *Large Language Models Play StarCraft II: Benchmarks and A Chain of Summarization Approach*, NeurIPS 2024 ([arXiv:2312.11865](https://arxiv.org/abs/2312.11865)) |
| Upstream code | <https://github.com/sc2musa/Large-Language-Models-play-StarCraftII> at commit `48564d6647c9f39a44d11588f2b9cbefee940fdd`, unmodified (no patch) |
| Game | Blizzard's StarCraft II Linux package, version 4.10 (`SC2.4.10.zip`, build `Base75689`), from <https://github.com/Blizzard/s2client-proto#linux-packages> |
| Python | 3.10, `burnysc2==7.3.0`, `gym==0.26.2` (full list: `envs/starcraft2/requirements.lock.txt`) |
| Paper number | **MetaEnv win rate 33.3 %** (16 wins, 5 draws in 48 games), 95 % interval [13.6, 51.7] over 20 game environments |

The link printed in the upstream paper (`histmeisah/...`) no longer points to this code; use the URL above.
The upstream repository has no license file. Nothing of it is copied into this repository: the setup script clones
it, and `runner.py` imports its environment.

## System requirements

- Linux x86-64, CPU only. No GPU, no display (the game runs headless), no Docker, no KVM.
- `conda`, `git`, `curl`, `unzip`.
- Disk: 4.1 GB download (deleted after unpacking unless `SC2_KEEP_ZIP=1`), 4.7 GB unpacked, about 0.4 GB for the
  Python environment. A full run writes about 1 GB of traces and replays to the run directory.
- One StarCraft II process per game: about one core and 2 GB of RAM each. `agent.workers` (default 12) games run
  at the same time. Each game opens a few local TCP ports chosen by `portpicker`.
- StarCraft II writes its scratch files to the system temporary directory (`$TMPDIR`).

## Licence of the game: you must accept it yourself

Blizzard distributes the Linux package as a password-protected archive. The password is `iagreetotheeula`, and
using it means that you accept the
[Blizzard AI and Machine Learning License](https://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html).
The setup script does not do that silently: it downloads and unpacks the game only when called with
`--accept-eula` (or with `SC2_ACCEPT_EULA=1`), and otherwise stops with the link to the licence.

## Setup

```bash
bash scripts/setup/main.sh
bash scripts/setup/starcraft2.sh --accept-eula      # read the licence first
```

The script (idempotent) creates the conda environment `metaenv-starcraft2`, clones the upstream source into
`$METAENV_DATA/starcraft2/source` at the pinned commit, downloads `SC2.4.10.zip` (SHA-256 checked), unpacks it to
`$METAENV_DATA/starcraft2/StarCraftII`, adds the lower-case link `maps -> Maps` that python-sc2 expects on Linux, and
checks that the four maps and the 72 Protoss actions can be loaded.

**Maps.** The experiments use AutomatonLE, KairosJunctionLE, CyberForestLE and KingsCoveLE. All four are inside the
4.10 package (`Maps/Ladder2019Season1/`); nothing else has to be downloaded. (The package also has identical
copies of the first two under `Ladder2018Season4/`. Blizzard's separate map packs are listed at
<https://github.com/Blizzard/s2client-proto#map-packs>.) The 2023 ladder maps that the upstream repository ships
do not load in version 4.10 and are not used.

## Run

```bash
python -m metaenv.run --benchmark starcraft2            # everything, paper settings
python -m metaenv.run --benchmark starcraft2 --smoke    # one 1-minute source game, one 1-minute evaluation game
```

| stage | what it does | writes (below `runs/starcraft2/<name>/`) |
|---|---|---|
| `collect` | the unadapted agent plays the 6 source games (20-minute limit), tag `base` | `games/base/<game>/`, `results/base.jsonl` |
| `layer1` | the optimizer constructs the general module from those games | `modules/l1.py`, `l1.json`, `l1_transcript.json` |
| `collect_l1` | the agent with `l1.py` plays the source games: 6 with a 20-minute limit (tag `l1`), 12 with a 30-minute limit (tag `l1_30`) | `games/l1/`, `games/l1_30/`, `results/l1.jsonl`, `results/l1_30.jsonl` |
| `layer2` | the optimizer constructs the game-specific module from those 18 games, given `l1.py` | `modules/l2.py`, `l2.json`, `l2_transcript.json` |
| `evaluate` | the agent with `l1.py,l2.py` plays the 48 evaluation games (30-minute limit), tag `l12_30` | `games/l12_30/`, `results/l12_30.jsonl` |
| `score` | win rate and interval | `score.json` |

There is no `select` stage: each optimizer run returns one module, and the adapter is `l1.py` followed by `l2.py`.
The checks a module must pass are inside the optimizer (below).

Every game directory holds `result.json`, `trace.jsonl` (every decision: message, reply, extracted decisions,
queued actions, what was executed and what failed, score), `system.txt`, `log.txt` and `log/` (the replay).
Console output of the game processes is in `logs/`.

Resuming: a game with a `result.json` is not played again. A game that leaves no result (StarCraft II did not
start, or the process hangs) is killed and started again, up to `agent.attempts` times. If a module is rebuilt
(`--stage layer1` or `--from-stage ...`), the games that were played with the old module are moved aside and
played again. To score an existing set of result rows:

```bash
python -m metaenv.benchmarks.starcraft2.score runs/starcraft2/paper/results/l12_30.jsonl
```

## The agent and its interface

Upstream's bot (`env/bot/Protoss_bot.py`) turns the game state into text and carries out **72 macro actions**
(train, build, research, scout, attack, ...); worker distribution, defence and one scripted attack are done by the
bot. Every 10 environment steps (about 1.8 s of game time) the model reads the last 5 state summaries and replies
with **5 decisions**, which are spread over the next 10 steps, one action per step: about 34 model calls per
minute of game time. `runner.py` keeps upstream's environment, prompt (`StarCraftIIPrompt_V4`), state summary
(`L1_summarize`) and decision loop, and replaces upstream's agent class. Differences from upstream:

- model calls go through `metaenv.llm`;
- a decision that is not an exact action name is matched with `difflib` (upstream: nearest embedding in a vector
  database);
- a game is stopped at `--max-game-min` of game time and then counts as not won (upstream: no limit);
- the replay is saved in the game's output directory instead of upstream's source tree;
- the module hooks.

A module is a Python file that may define `SETTINGS`, `system_prompt(text, ctx)`, `user_prompt(text, ctx)`,
`on_reply(reply, ctx)` and `on_actions(actions, ctx)`; modules are applied in order (`l1.py`, then `l2.py`).
Without any module the runner behaves like upstream, including upstream's fallback when no decision can be
extracted from a reply (action id 3).

## What the optimizer may and may not read

`optimizer.py` is a tool-calling loop (GPT-6 Luna, effort `high`). It may read:

- the **source games** of the runs named in `layerN.runs`, restricted to opponent race `layerN.train_opp` (Zerg):
  every decision with its message, raw reply, extracted decisions, queued actions, executed and failed actions,
  score, and the outcome of each game;
- the **interaction source code**, six files only: the game runner (shown to it as `run.py`),
  `env/bot/Protoss_bot.py`, `utils/action_info.py`, `prompt/prompt.py`, `summarize/L1_summarize.py`,
  `env/single_agent.py`;
- for layer 2, the code of the layer-1 module.

It never sees a game against Terran or Protoss, nor any result of the evaluation games. Its tools: `read_source`,
`grep_source`, `games`, `show_game`, `python` (analysis code over the source games), `test_module` (offline replay
of the recorded decisions through the hooks), `probe_module` (live check: the agent's model is asked at 8 recorded
decision points with the module's prompts; at most 6 uses), `submit`.

A submitted module is accepted only if

- it loads, imports only the standard library, and its hooks run on every recorded decision without an exception;
- it adds at most 1,500 characters to the prompts;
- at most 30 % of the actions returned by `on_actions` over the replay are actions the model did not choose;
- `action_interval >= 5`;
- **layer 1 only:** its code contains no game vocabulary (a fixed word list: unit, building and race names);
- the live probe yields at least one queued action at half or more of the 8 decision points.

The optimizer has `max_tool_calls` (60) tool calls and must use at least `min_tool_calls` (25) before it may
submit; at the last call a submission is forced. A forced submission that passes the offline checks but fails the
live probe is rejected twice and accepted the third time; if nothing passes the offline checks in four forced
turns, the optimizer stops without a module and the stage fails.

## Paper settings (defaults of `configs/starcraft2.yaml`)

| setting | value | source |
|---|---|---|
| model | `gpt-6-luna` (agent and optimizer) | result rows, module records |
| agent reasoning effort | `none` | field `effort` of all result rows (see the note below) |
| optimizer reasoning effort | `high` | `effort` in the module records |
| decisions per call / state summaries per call / decision interval | 5 / 5 / every 10 steps | `settings` of all result rows (upstream defaults; neither module changes them unless it sets `SETTINGS`) |
| game-time limit | 20 min: source games of tags `base` and `l1`; 30 min: tag `l1_30` and all evaluation games | game times in the result rows |
| limit stated in the optimizer's prompt | layer 1: `20`; layer 2: `30.0` | optimizer transcripts |
| optimizer budget | 60 tool calls, at least 25 before submitting, at most 6 live probes | optimizer transcripts |
| source games | 6 (unadapted) → layer 1; 6 + 12 (with layer 1) → layer 2 | module records (`runs`) |
| evaluation games | 48 games in 20 environments, one game each | result file of the paper's MetaEnv row |
| opponent build | `randombuild` | result rows |
| budget per game | 2.0 USD (never reached; a 30-minute game costs about 0.45) | launch script default |
| games at the same time | originally all games of a batch at once (up to 48); default here 12 | file times |

**Reasoning effort of the agent.** The paper states that execution runs at reasoning effort `low`. The games
behind the StarCraft II number were played with effort `none` (a decision then takes 1–2 s instead of about 12 s,
which matters for 1,000 decisions per game); every result row records `"effort": "none"`. The default here is
what produced the number. `--set agent.effort=low` plays with `low`.

## Metric and interval

Win rate = games won / games played, in percent. A draw (`Result.Tie`) and a game stopped at the time limit are
not won and stay in the denominator. Rows with an `error` (a game abandoned because of repeated API errors or the
per-game budget) are excluded, as in the original summary; `score` prints them, and the paper's run had none.

The resampling unit is the **game environment** (opponent race × map × difficulty; 20 of them). `score` resamples
whole environments 10,000 times (seed 0) and recomputes wins / games (`metaenv.stats.bootstrap_cluster`), so the
estimate and its interval are the same statistic. Recomputed from the original result rows this gives
**33.3 [13.6, 51.8]**; the paper's table prints [13.6, 51.7] for the same procedure (the upper bound is 51.79).

Environments hold 1 to 4 games, so the unweighted mean over environments is a different number: 25.0 [9.6, 41.2]
on the original rows. `score.json` carries it as `mean_over_environments`. It is not the paper's score.

## Expected result, time and cost

Expected: 33.3 (16/48). This is one sample of 48 games against an unseeded built-in AI, with modules that the
optimizer writes anew in every run; the interval above shows how wide the game-to-game variation alone is, and a
different module pair adds to it. Expect the number of a new run to differ.

From the original result rows and optimizer records (estimates at 0.10 / 0.50 USD per million input / output
tokens):

| stage | games | API cost | sum of game wall time | longest game |
|---|---|---|---|---|
| `collect` (`base`) | 6 | $0.89 | 2.9 h | 31 min |
| `layer1` | – | $0.06 | 6 min | |
| `collect_l1` (`l1`, `l1_30`) | 6 + 12 | $1.53 + $3.2 | 1.6 h + 3.3 h | 26 min |
| `layer2` | – | $0.27 | 11 min | |
| `evaluate` | 48 | $12.79 | 12.6 h | 30 min |
| total | 72 | about $19 | 20.4 h of game processes | |

A game takes 8 to 32 minutes of wall time. With enough cores for all games of a batch at once (as originally) the
whole pipeline takes about 2.5 hours; with the default 12 at a time about 3.5 hours; one game at a time about 21
hours.

## Smoke run

`--smoke` plays one 1-minute source game without modules, builds layer 1 (8 tool calls, effort `low`), plays the
source game again with it, builds layer 2, plays one 1-minute evaluation game and scores it. It checks the
installation and the wiring; a 1-minute game cannot be won, so the score is 0.

## Troubleshooting

- **A game never starts** (`no decision after 10 min`): check `logs/<tag>_<game>.log` and
  `games/<tag>/<game>/log.txt`. Usual causes: the game directory is not where the runner looks
  (`$METAENV_DATA/starcraft2/StarCraftII`), the `maps` link is missing (rerun the setup script), or StarCraft II could
  not open its port (`WSServerHandshakeError`); the last one is transient and the pipeline starts the game again.
- **`Map 'X' was not found`**: the setup script did not finish; rerun it.
- **The unadapted agent loses every game without spending minerals.** That is its documented behaviour, not a
  broken installation: the model writes its decisions in a form the upstream loop does not parse, nothing is
  extracted, and the loop issues its fallback action. The general module exists because of this.
- **Many games at once are slow or StarCraft II is killed**: lower `agent.workers`.
- **A game row has an `error`**: delete `games/<tag>/<game>/` and rerun the stage (`--stage evaluate,score`).
- StarCraft II processes left over after an interrupted run: `pkill -u "$USER" SC2_x64`.
