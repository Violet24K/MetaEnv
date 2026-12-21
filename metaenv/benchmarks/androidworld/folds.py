"""Make the two folds of AndroidWorld apps (splits/androidworld/folds.json).

    python folds.py <output json>          # needs the android_world package on PYTHONPATH

The 116 task templates of the android_world family are grouped by app, the app being the leading word of the
task name (e.g. MarkorCreateNote -> Markor, SimpleCalendarAddOneEvent -> SimpleCalendar, TurnOnWifiAndOpenApp ->
Turn). Apps are taken from the one with the most tasks to the one with the fewest (ties by name) and each goes to
the fold that has fewer tasks so far (fold A on a tie). No randomness is involved.
"""

import collections
import json
import re
import sys


def app_of(task):
    m = re.match(r"(Simple[A-Z][a-z]+|[A-Z][a-z]+)", task)
    return m.group(1)


def split(tasks):
    apps = collections.defaultdict(list)
    for t in sorted(tasks):
        apps[app_of(t)].append(t)
    folds = {"A": [], "B": []}
    for app in sorted(apps, key=lambda a: (-len(apps[a]), a)):  # largest first, to the fold with fewer tasks
        k = min("AB", key=lambda f: sum(len(apps[a]) for a in folds[f]))
        folds[k].append(app)
    return {k: {"apps": sorted(v), "tasks": sorted(t for a in v for t in apps[a])} for k, v in folds.items()}, apps


def main():
    from android_world import registry  # pylint: disable=import-outside-toplevel
    r = registry.TaskRegistry()
    out, apps = split(r.get_registry(r.ANDROID_WORLD_FAMILY))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for k, v in out.items():
        print(k, len(v["tasks"]), "tasks:", ", ".join(f"{a}({len(apps[a])})" for a in v["apps"]))


if __name__ == "__main__":
    main()
