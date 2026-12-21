# WebHarbor splits

| File | What it is |
|---|---|
| `pool.txt` | the 56 WebHarbor sites used in the paper (of the 153 sites of the pinned upstream release) |
| `site_domains.json` | our grouping of the upstream sites into 10 domains (travel, shopping, listings, services, finance, health, education, technology, news, entertainment) |
| `folds.json` | the two site folds: `A` (28 sites, 687 tasks) is the source fold, `B` (28 sites, 766 tasks) is the target fold that the paper reports |
| `smoke.json` | the two small sites of `--smoke`: one from fold A (`gov_uk`), one from fold B (`irs_refund`) |

Tasks are not split: every task of a site (`sites/<site>/tasks.jsonl` in the upstream checkout, those with a
`verifier_path`) belongs to the fold of its site.

## How the pool was made

All upstream sites that could be built were run once with the unadapted agent (GPT-6 Luna, low reasoning effort,
15 steps, DOM text). A site entered the pool if that run had

- at least 12 tasks,
- a median of at least 2 named verifier checks per task (sites whose verifiers only return pass/fail cannot give a
  check pass rate),
- an unadapted check pass rate between 0.10 and 0.80,
- at most 3 crashes or harness errors.

The screening record covers 137 sites: 56 passed, 69 did not meet the criteria, and 12 were never screened. The pool is the record of that one
screening run: screening again gives a slightly different set, because the pass-rate criterion depends on a single
stochastic run per site. The release therefore ships the list and does not regenerate it.

## How the folds were made

`python -m metaenv.benchmarks.webharbor.folds` (seed 0): the pool is sorted and grouped by domain; the domains are taken
in alphabetical order; each domain's sites are shuffled with one `random.Random(0)` that is shared by all domains,
and dealt alternately to A and B with a counter that runs on across domains. This balances the folds over domains:

| Domain | A | B |
|---|---|---|
| education | 4 | 3 |
| entertainment | 4 | 4 |
| finance | 2 | 2 |
| health | 1 | 1 |
| listings | 1 | 2 |
| news | 1 | 1 |
| services | 4 | 3 |
| shopping | 5 | 5 |
| technology | 1 | 2 |
| travel | 5 | 5 |

Rerunning the script reproduces the tracked file exactly:

```bash
python -m metaenv.benchmarks.webharbor.folds --check     # prints "folds.json reproduced"
```

Fold B was the fold on which the method was developed; the paper reports the transfer A → B only.

## Scored sites

The paper's WebHarbor number is the mean over 27 of the 28 fold-B sites: `birkenstock` is left out
(`score.exclude_sites` in `configs/webharbor.yaml`), because one condition of the paper's ablation has no adapter
for it. `score.json` reports the mean over all evaluated sites as well (`all_sites`).
