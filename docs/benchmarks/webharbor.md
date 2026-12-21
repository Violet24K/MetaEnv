# WebHarbor

MetaEnv on local mirrors of real websites: experience is collected on one fold of sites (A) and used to build an
agent-side adapter for every site of the other fold (B), without reading any task or score of fold B.

```bash
bash scripts/setup/webharbor.sh                      # environment, source, the 56 sites
python -m metaenv.run --benchmark webharbor              # all stages, paper settings
python -m metaenv.run --benchmark webharbor --smoke      # all stages on 2 small sites, 2 tasks each (about 7 minutes, $0.03)
```

Paper number (Table 1, MetaEnv, WebHarbor): **72.4** check pass rate, 95% CI [66.9, 77.7], fold B.

## Upstream

| | |
|---|---|
| Paper | Wang et al., "WebHarbor: Docking Real Websites for Evolving GUI Agent Environments", arXiv:2611.03634 |
| Code | <https://github.com/aiming-lab/WebHarbor>, pinned commit `f344d92ff1b7d15cb9e7875f33640104b8034124` (2026-10-30, the 153-site release) |
| Assets | Hugging Face dataset `ChilleD/WebHarbor`, revision `50542ca9ed1e3274d96235b8fe121b9a89d6dfb6` (the revision that the pinned commit itself pins in `.assets-revision`) |
| Our changes to upstream | none: no patch. The sites run on the host from the checkout instead of in upstream's Docker image |

Each site is a Flask application with a SQLite database, a `tasks.jsonl` and one deterministic, state-based verifier
per task. We use upstream's verifiers unchanged and import the agent prompt, the action executor and the action
parser from `agent_demo/agent.py` of the checkout. The pinned commit has no license file; nothing of upstream is
copied into this repository.

## System requirements

- Linux x86_64, conda, git. No GPU, no Docker, no KVM, no display (Chromium runs headless).
- Chromium system libraries. If the browser does not start: `sudo playwright install-deps chromium`, or on recent
  Ubuntu `sudo apt-get install -y libnss3 libnspr4 libasound2t64`.
- Disk: the source checkout is about 0.8 GB (the tracked site code and small assets of all 153 sites); the
  downloaded assets of the 56 sites add about 7 GB (1 MB to 1 GB per site; the two smoke sites need 2 MB). The conda
  environment is 0.7 GB. A full run directory is below 1 GB (trajectories with the
  DOM text of every step, about 0.15 MB per task). Chromium takes about 0.6 GB in Playwright's cache directory.
- RAM: about 1 GB per concurrent browser; the default `workers: 8` × `agent.shards: 3` runs up to 24 browsers and
  24 site servers.
- Ports: site replica `r` (1, 2, ...) of the site with index `i` in upstream's site list listens on
  `ports.replica_base + (r - 1) * 153 + i`; with the defaults that is 61000 to 64671. Keep the range above the
  kernel's ephemeral ports (`/proc/sys/net/ipv4/ip_local_port_range`, by default 32768 to 60999): the browsers take
  their debugging ports from the ephemeral range. `workers × agent.shards` replicas are used, and the pipeline
  refuses a setting whose last port would exceed 65535. All sites bind to 127.0.0.1.
- A local disk for the site replicas. A replica is a working copy of a site's code and database, made for one
  job and removed after it; by default replicas live in `<run directory>/scratch`. If the run directory is on a
  network file system (NFS, Lustre, ...), the pipeline puts them below the system's temporary directory instead
  and says so: on NFS, SQLite locking is unreliable (one site, `drugs_com`, failed with "database is locked") and a
  removed replica can leave an unusable directory behind. `scratch_dir` in the config or `METAENV_WH_SCRATCH` sets
  the place explicitly. Nothing in it is a result of the run.
- The run pauses while less than 20 GB is free on the run directory's disk (`METAENV_MIN_FREE_GB`).

## Setup

```bash
bash scripts/setup/webharbor.sh            # everything for the paper run
bash scripts/setup/webharbor.sh --smoke    # only the two smoke sites
bash scripts/setup/webharbor.sh amazon     # environment, source and the named sites
```

The script creates the conda environment `metaenv-webharbor` (Python 3.12.16) from `envs/webharbor/`, installs
headless Chromium with Playwright, clones upstream at the pinned commit into `$METAENV_DATA/webharbor/source`, and
prepares each site: assets from Hugging Face (upstream's `scripts/fetch_assets.sh`, which checks the archive against
upstream's manifest), then the seed database, built with the site's `seed_data.py` under `PYTHONHASHSEED=0` where the
archive does not ship one (as upstream's Dockerfile does). It prints `OK <site>` per site and can be rerun.

The lock file is installed with `--no-deps`: browser-use 0.12.6 pins `click==8.3.1` and huggingface_hub 1.33.0
asks for `click>=8.4.2`, so pip's resolver rejects the set. `pip check` reports that one conflict.

## Sites and split

56 of upstream's 153 sites are used: those whose verifiers report named checks and on which one screening run of
the unadapted agent was neither near 0 nor near 1 (`splits/webharbor/README.md`). They are split into two
domain-balanced folds of 28 sites (`splits/webharbor/folds.json`, made by `metaenv/benchmarks/webharbor/folds.py`,
seed 0; the script reproduces the file).

| | Fold | Sites | Tasks | Role |
|---|---|---|---|---|
| source | A | 28 | 687 | tasks, trajectories and check results are read |
| target | B | 28 | 766 | reported; 27 sites and 736 tasks enter the paper's number (see "Metric") |

## What the optimizer may and may not read

| | Source fold (A) | Target fold (B) |
|---|---|---|
| Task descriptions | yes | **no** |
| Agent trajectories on the site's tasks | yes | **no** (no task is run before `evaluate`) |
| Verifier results (which checks passed, the verifier's messages) | yes | **no** |
| The live site through a browser: pages, forms, links, DOM snippets, and the HTTP requests the browser sends | yes | yes |
| Site source code, database, seed scripts, verifier code | no | no |
| Scores of candidate adapters | source tasks only (not used to choose anything) | **no** |

On a target site the only execution feedback is local: the optimizer's own tests of each adapter action on a fresh
copy of the site. Nothing is selected by a target score: one adapter is written per target site and deployed.

## Stages

`python -m metaenv.run --benchmark webharbor --list-stages`. Everything is written below the run directory
(`runs/webharbor/paper/`).

| Stage | Method step | What it does | Writes |
|---|---|---|---|
| `collect` | 1 | Unadapted agent on all tasks of every source site. | `runs/base_<site>_r0/` |
| `explore` | 1 | The optimizer explores every site of both folds without tasks (30 tool calls) and writes a *no-experience adapter* on top of the generic shell (`read_page`, site map). On **source** sites this adapter is then run on all tasks. On **target** sites nothing is run: only the optimizer's notes (diagnosis and intent) are kept, as the site's task-free profile. | `episodes/<site>_noexp/`, `adapters/auto/<site>_noexp.py`, `runs/adapted_<site>_noexp_r0/`, `explore.json` |
| `layer1` | 2–3 | **Layer 1, general.** For each source site an LLM analyst turns the tasks, both runs (unadapted, with adapter), the check results and the verifier messages into an experience record. Then statistics over all source sites (how tasks ended, which kinds of checks failed and in which endings, examples of failed answer checks) and the records' check requirements are turned into at most 12 lines of site-independent guidance for the agent. | `experience/records/<site>.json`, `experience/guidance.txt`, `experience/guidance_input.txt` |
| `layer2` | 2–3 | **Layer 2, site-specific.** For each target site an LLM reads the site's task-free profile and all source records, picks at most 6 related source sites and writes a brief (expected tasks, requirements, likely failures, recommended actions and guidance). The optimizer then explores the target site with the brief in its first message and writes the site's adapter: typed actions plus up to 12 lines of site guidance. Its submission must carry at least two tests per action; the tests run on a fresh copy of the site, failing actions are returned for repair and, after 3 rejections or at the end of the budget, removed. | `experience/briefs/<site>.{json,txt}`, `episodes/<site>_metaenv/`, `adapters/auto/<site>_metaenv.py` |
| `select` | 3 | Fixes what each target site deploys: its adapter, or the generic shell if the optimizer submitted nothing; the Layer 1 guidance on every site. No score is read. | `deploy.json` |
| `evaluate` | 4 | Frozen agent with the deployed adapter and guidance on all tasks of every target site. | `runs/metaenv_<site>_r0/` |
| `score` | | Metric and confidence interval. | `score.json` |

How the two layers of the paper map onto this benchmark:

- **Layer 1 = general principles from the source fold** = the guidance of `layer1`. It concerns how this agent
  loses checks on any website (for example: it is never told the 15-step limit and often ends without an answer),
  not any particular site. It enters the agent's prompt through the adapter shell (`METAENV_GUIDE_FILE`).
- **Layer 2 = site-specific adapter built by local exploration, guided by source experience** = the brief and the
  adapter of `layer2`.
- There is **no `collect_l1` stage**. On the other benchmarks the site- or environment-specific layer is learned
  from runs of the agent with Layer 1. Here the second set of source trajectories is the run with each source
  site's own no-experience adapter; it is collected in `explore`, before Layer 1 is written, and both layers read
  it (through the records). The agent is never run with the Layer 1 guidance on source sites.

Resuming: a finished stage is skipped. Inside a stage, finished work is skipped per site: a task-agent run with a
`summary.json` and no infrastructure failure, an optimizer episode with an `episode.json`, a record or brief with its
`.json`, the guidance file. A run that contains infrastructure failures (crash before the first step, harness
error, spending cap) is run again the next time its stage is started. To regenerate experience, delete the files
under `experience/` and rerun `--from-stage layer1`.

Logs of the subprocesses are in `logs/<stage>/<site>.log`.

## Settings of the paper

| Setting | Value | Config key |
|---|---|---|
| Backbone | `gpt-6-luna`, frozen | `model` |
| Observation | DOM text of the visible viewport (no screenshots to the model) | fixed |
| Step limit | 15 actions per task | `agent.max_steps` |
| Execution reasoning effort | low | `agent.effort` |
| Reasoning effort of experience analysis (records, guidance, briefs) | high | `layer1.effort`, `layer2.brief.effort` |
| Reasoning effort of the adapter-writing optimizer | medium | `*.optimizer.effort` |
| Optimizer budget per site | 30 tool calls, 8 `try_action`, at least 8 `explore` before a submission, 3 gate rejections, $0.6 | `*.optimizer.*` |
| Optimizer seed | 0 (one proposal per site) | `*.optimizer.seed` |
| Related source sites in a brief | at most 6, chosen by the LLM | fixed in the prompt |
| Guidance | at most 12 lines | fixed in the prompt |
| Format retries | 2 | `agent.format_retries` |
| Time limit per task | 900 s | `agent.task_timeout` |
| Evaluation repeats | 1 | `evaluate.repeats` |

The adapter-writing optimizer ran at reasoning effort `medium` in the experiments behind the paper (the default of
the optimizer script, which the experiment driver did not override), while the analysis calls ran at `high`. The
config keeps both values.

## Metric

- Per task: the fraction of the verifier's named checks that passed. Tasks that never really ran are left out
  (crashes other than the per-task time limit, harness errors, spending-cap cut-offs). With repeats, a task's value
  is its mean over the repeats.
- Per site: the mean over its tasks. **Score: the equal-weight mean over sites**, times 100.
- 95% interval: percentile bootstrap over **sites**, 10,000 resamples, seed 0 (`metaenv.stats.bootstrap_mean`).

The paper's number is the mean over **27** fold-B sites. The 28th, `birkenstock`, was left out of every row of the
paper's WebHarbor ablation because the optimizer of one ablation condition ("site adapter without experience")
failed twice on it, so that condition had no adapter there. The default config follows the paper
(`score.exclude_sites: [birkenstock]`); `score.json` also holds the mean over all evaluated sites (`all_sites`).
Set `score.exclude_sites: []` to make that the headline.

The score can be recomputed without any benchmark environment:

```bash
python -m metaenv.benchmarks.webharbor.score --rows runs/webharbor/paper/runs --prefix metaenv_ --fold B --exclude birkenstock
python -m metaenv.benchmarks.webharbor.score --per-site <per_site.json> --fold B --condition <name>   # site-level archive
```

## Differences from the experiments behind the paper

A one-command run cannot repeat these parts literally:

1. **Model route.** The paper's WebHarbor runs reached `gpt-6-luna` through an internal gateway; this release calls
   the OpenAI API directly. An unadapted rerun through the direct route gave 62.4 on fold B (28 sites) against
   60.8 through the gateway (27 sites); paired on the 27 common sites the difference is +1.9 points [+0.4, +3.5].
2. **The pool of 56 sites** comes from one screening run and is shipped as a list (`splits/webharbor/pool.txt`).
3. **Target sites were also scored in the original procedure, but the scores were not used.** There, the
   no-experience adapter of every site of both folds was evaluated on its tasks, because the same runs served other
   experiments. The MetaEnv chain reads only the source-fold results and, for a target site, only the optimizer's
   notes. The release therefore does not run target tasks before `evaluate`.
4. **Tasks counted.** The paper's table keeps the tasks that ran without infrastructure failure in all six
   conditions of its ablation (736 tasks on 27 sites). The release runs one condition and keeps the tasks that ran
   without infrastructure failure in it.
5. **Reruns.** In the original runs an optimizer that left no result was started again by hand; the release
   retries once (`*.optimizer.retries`). If the Layer 2 optimizer still submits nothing, the site is evaluated with
   the generic shell and the guidance, and `score.json` lists it under `sites_with_adapter_shell_only`. This case
   did not occur for the MetaEnv condition in the paper's runs, so the original procedure defines no rule for it.
6. **Confidence interval.** The archived interval used 5,000 resamples and a slightly different upper index
   ([66.9, 77.7]); the release uses 10,000 ([66.9, 77.6] on the same 27 site values).
7. **One optimizer seed, one evaluation.** The paper's number is a single proposal per site and a single
   evaluation run. Optimizer runs differ: across two seeds on 20 sites, the per-site standard deviation of the
   check pass rate was 0.057. Expect a rerun to land within a few points of 72.4, not on it.

## Cost and wall time

Estimates for the full run, from logs of the original experiments:

| Part | Size | Estimate | From |
|---|---|---|---|
| `collect` | 687 tasks | $1.5, 45 s per task | unadapted rerun over all 56 sites through the OpenAI API: 1,453 tasks, $3.03, mean 44.9 s per task (per-task `usage` and `seconds` of its `summary.json` files) |
| `explore` + `layer1` + `layer2` | 84 optimizer episodes, 687 tasks, 56 analysis calls | about $5 | paper, Appendix (one-time cost of MetaEnv on WebHarbor: $4.94 = $4.00 on source sites + $0.95 for the 28 target sites; the record and brief calls were not logged and add well under $1) |
| `evaluate` | 766 tasks | $2.4 | paper, cost table: $3.15 per 1,000 tasks with MetaEnv |
| **Total** | | **about $9** | |

Wall time with the defaults (8 sites at once, 3 replicas each) is about 4 hours: each of the three passes over a
fold's tasks takes 30 to 40 minutes (about 31,000 task-seconds over 24 streams), and the 84 optimizer episodes take
most of the rest. The spend line that `metaenv.run` prints is an estimate from token counts at $0.10 / $0.50 per
million input / output tokens.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `sites not prepared: ...` | Run `bash scripts/setup/webharbor.sh <sites>`. |
| `playwright install chromium`: "does not support chromium on ubuntu26.04" | Playwright 1.59 predates that release: `export PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-x64` for setup and for every run. |
| Chromium does not start (`libnss3.so`, `libnspr4.so`, `libasound.so.2`) | Install the system libraries (see "System requirements"). |
| Rows with `termination: harness_error` or `agent_crash` and 0 steps | The site or the browser did not come up. See `pids/<site>_<replica>.log` in the scratch directory (the site's server log) and `logs/<stage>/<site>.log`; rerun the stage, which repeats such runs. |
| `database is locked` in a site log | The replicas are on a network file system that the pipeline did not recognise: set `scratch_dir` (or `METAENV_WH_SCRATCH`) to a local disk. |
| `... site replicas need ports up to N` | Lower `workers` or `ports.replica_base`. |
| A probe or task hangs | Probes are killed after 200 s and tasks after `agent.task_timeout`; a timed-out task counts as a failed task, not as an infrastructure failure. |
| HTTP 429 from the API | Lower `workers`: 24 concurrent agents send about 350 requests per minute. |
| `waiting: less than 20 GB free` | Free disk space or set `METAENV_MIN_FREE_GB`. |
| Per-task screenshots and database snapshots are missing | They are deleted after the verifier has read them; set `KEEP_TASK_ARTIFACTS=1` to keep them (about 70 MB per task). |
