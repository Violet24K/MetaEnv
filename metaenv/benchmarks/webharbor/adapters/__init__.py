"""Agent-side adapters for WebHarbor sites.

An adapter runs inside the agent executor, between the LLM and the browser. It
never modifies the site: every action ends in navigations, form submissions, or
GET requests that the site's own front end issues for a human user, so the
server's validation and state transitions run unchanged.

An adapter contributes
  * extra actions (name -> async handler returning a text result for the agent),
  * prompt text documenting those actions and any site guidance,
  * an optional discovery hook run once on the start page (e.g. a site map).

Raw browser actions remain available in every adapter (completeness fallback).

`generic` (this directory) is the shell every generated adapter extends. Generated adapters are written by the
optimizer into the run directory (<run>/adapters/auto/<tag>.py) and imported as `adapters.auto.<tag>`: the run's
adapter directory is appended to this package's search path.
"""

import importlib
import os

if os.environ.get("METAENV_WH_OUT"):
    __path__.append(os.path.join(os.environ["METAENV_WH_OUT"], "adapters"))


def load(name):
    """`none` -> None; otherwise the Adapter instance defined in adapters/<name>.py."""
    if not name or name == "none":
        return None
    return importlib.import_module(f"adapters.{name}").ADAPTER
