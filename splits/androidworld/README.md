# AndroidWorld splits

| File | Content | Size |
|---|---|---|
| `folds.json` | the two folds used in the paper: for each fold its apps and its task templates | A: 11 app groups, 58 templates; B: 11 app groups, 58 templates |
| `smoke.json` | the subset used by `--smoke` (same format) | 2 templates per fold |

## How `folds.json` was made

`metaenv/benchmarks/androidworld/folds.py`. No randomness is involved.

1. Take the 116 task templates of AndroidWorld's `android_world` family (upstream commit `55ddaf5`).
2. Group them by app. The app is the leading word of the template name, with `Simple<Word>` kept together:
   `MarkorCreateNote` → `Markor`, `SimpleCalendarAddOneEvent` → `SimpleCalendar`. Templates that are named after
   an action rather than an app form their own groups by the same rule (`Open`, `Save`, `Turn`, `Notes`).
3. Go through the groups from the one with the most templates to the one with the fewest (ties by name) and put
   each group into the fold that has fewer templates so far (fold A on a tie).

Result:

- Fold A: Browser, Contacts, Notes, Open, Osm, Save, SimpleCalendar, SimpleSms, Sports, System, Turn
- Fold B: Audio, Camera, Clock, Expense, Files, Markor, Recipe, Retro, SimpleDraw, Tasks, Vlc

To regenerate (after `scripts/setup/androidworld.sh`):

```bash
PYTHONPATH=$METAENV_DATA/androidworld/source conda run -n metaenv-androidworld \
    python metaenv/benchmarks/androidworld/folds.py /tmp/folds.json
```

Rerunning the rule on the 116 template names reproduces the tracked file exactly.

## How the folds are used

Modules for fold A's templates are learned from episodes on fold B only, and the other way round; the score is
over all 116 templates. Each template is run once per task seed (30, 31, 32; AndroidWorld's `--task_random_seed`,
which fixes the template's parameters), so a template has three runs, averaged before templates are averaged.

## `smoke.json`

Four short templates picked by hand (`ContactsAddContact`, `SystemBrightnessMax` in fold A; `CameraTakePhoto`,
`ClockStopWatchRunning` in fold B), so that `--smoke` passes through every stage in a few minutes.
