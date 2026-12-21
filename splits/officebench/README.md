# OfficeBench splits

## `folds.json`

Two folds, A and B, of 150 task instances each (300 in total). OfficeBench has 167 task templates
(`tasks/<id>`, `<id>` = `<number of apps>-<index>`), each with 1 to 5 subtask variants; a task instance is one
(template, subtask) pair. Every fold entry lists its workflow families (`families`) and its task templates (`tasks`);
all subtasks of a listed template belong to the fold.

| fold | templates | instances | instances by number of apps (1 / 2 / 3) | workflow families |
|---|---|---|---|---|
| A | 89 | 150 | 41 / 51 / 58 | 18 |
| B | 78 | 150 | 52 / 44 / 54 | 17 |

How it was made: `metaenv/benchmarks/officebench/make_folds.py` on the pinned upstream commit. No random numbers are
involved.

1. A template is described by the kinds of artifact its checks inspect: `answer` (a returned answer), `xlsx`,
   `docx`, `pdf`, `jpg`, `ics` (calendar), `email`, `txt`. Templates with the same set form one workflow family
   (for example `docx+email`, `ics+xlsx`).
2. A family is never divided. Families are assigned largest first (ties by name) to the fold that has fewer
   instances so far (ties to A).
3. Both folds use the same 9 apps: what is held out is the workflow family, not the app.

To regenerate (reproduces the tracked file byte for byte):

```bash
python metaenv/benchmarks/officebench/make_folds.py --source "${METAENV_DATA:-data}/officebench/source" --out /tmp/folds.json
cmp /tmp/folds.json splits/officebench/folds.json
```

Use in the pipeline: the modules deployed on fold A are built from episodes of fold B only, and the reverse; the
reported score is over the 300 instances of both folds.

## Smoke subset

`--smoke` restricts the run to template `1-2` of fold A (5 instances) and template `1-11` of fold B (4 instances);
it is defined in `configs/officebench.yaml` (`smoke.split.tasks`), not in a file here.
