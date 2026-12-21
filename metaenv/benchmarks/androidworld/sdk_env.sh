# Sourced by the setup script and run_parallel.sh. AW_ROOT is the benchmark's data directory (on a local disk):
#   source/  the patched android_world checkout      sdk/  Android SDK      avd/  the AVD (AndroidWorldAvd)
#   tmp/     emulator overlays of -read-only instances (several GB per running emulator)
: "${AW_ROOT:?set AW_ROOT}"
export ANDROID_HOME=$AW_ROOT/sdk ANDROID_SDK_ROOT=$AW_ROOT/sdk ANDROID_AVD_HOME=$AW_ROOT/avd ANDROID_TMP=$AW_ROOT/tmp
export PATH=$AW_ROOT/sdk/cmdline-tools/latest/bin:$AW_ROOT/sdk/emulator:$AW_ROOT/sdk/platform-tools:$PATH
export AW_SRC=${AW_SRC:-$AW_ROOT/source}
export PYTHONPATH=$AW_SRC${PYTHONPATH:+:$PYTHONPATH}
