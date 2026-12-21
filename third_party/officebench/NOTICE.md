# OfficeBench

`envs/officebench/Dockerfile` is derived from `docker/Dockerfile` of OfficeBench
(<https://github.com/zlwang-cs/OfficeBench>, commit `b978b808667c32b52ce19a67ce1def1de9ae02b7`), which is licensed
under the Apache License 2.0 (`LICENSE` in this directory). Changes: ubuntu pinned to 22.04, the steps merged,
no API key file copied into the image, Python packages installed from a version-pinned list.

`metaenv/benchmarks/officebench/runner.py` imports upstream's environment, policy, apps and checks from the source tree
fetched by `scripts/setup/officebench.sh`, and re-implements the step loop of upstream's `LLMPolicy.forward` and the
email part of `evaluate_contain` (`checks.py`). No other upstream file is copied into this repository.
