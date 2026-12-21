#!/usr/bin/env bash
# Set up AndroidWorld for MetaEnv. Idempotent; no sudo. Needs: git, conda, curl, unzip, and hardware virtualization
# (/dev/kvm) reachable either directly (runtime "native") or through docker (runtime "docker").
#
#   1. conda env metaenv-androidworld (Python 3.11, envs/androidworld/requirements.lock.txt): optimizer and scoring;
#      with the native runtime also the emulator runs
#   2. upstream source at the pinned commit + patches/androidworld/android_world.patch -> $AW_ROOT/source
#   3. docker runtime only: image metaenv-androidworld:1.0 (envs/androidworld/Dockerfile, about 2.3 GB)
#   4. Android SDK (platform-tools, emulator, android-33 google_apis x86_64 system image) -> $AW_ROOT/sdk (about 9.5 GB)
#   5. AVD AndroidWorldAvd (pixel_6) -> $AW_ROOT/avd; one writable boot that installs the AndroidWorld apps (about 2 GB)
#
# Environment:
#   METAENV_DATA          default <repository>/data
#   METAENV_AW_ROOT       this benchmark's data directory, default $METAENV_DATA/androidworld. With the docker runtime it
#                     must be on a disk the docker daemon can read (not an NFS home with root squash).
#   METAENV_AW_RUNTIME    docker | native | auto (default auto: native if /dev/kvm is readable and writable, else docker)
#   METAENV_AW_IMAGE      default metaenv-androidworld:1.0
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AW_ROOT="${METAENV_AW_ROOT:-${METAENV_DATA:-$REPO/data}/androidworld}"
ENVDIR="$REPO/envs/androidworld"
CODE="$REPO/metaenv/benchmarks/androidworld"
ENV_NAME=metaenv-androidworld
IMAGE="${METAENV_AW_IMAGE:-metaenv-androidworld:1.0}"
UPSTREAM=https://github.com/google-research/android_world.git
COMMIT=55ddaf5edc6f6c25673aed343907d5b9dca66f84
CMDLINE_TOOLS=https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip
RUNTIME="${METAENV_AW_RUNTIME:-auto}"
if [ "$RUNTIME" = auto ]; then
    if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then RUNTIME=native; else RUNTIME=docker; fi
fi

for tool in git conda curl unzip; do
    command -v "$tool" >/dev/null || { echo "error: $tool is not on PATH" >&2; exit 1; }
done
[ -e /dev/kvm ] || { echo "error: /dev/kvm does not exist; the Android emulator needs KVM" >&2; exit 1; }
if [ "$RUNTIME" = docker ]; then
    docker info >/dev/null 2>&1 || { echo "error: cannot reach the docker daemon (is the user in the docker group?)" >&2; exit 1; }
fi
mkdir -p "$AW_ROOT"/{sdk,avd,tmp,home}
AW_ROOT="$(cd "$AW_ROOT" && pwd)"
echo "AndroidWorld data directory: $AW_ROOT   runtime: $RUNTIME"

echo "== 1/5 conda env $ENV_NAME"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "exists; checking the pinned packages"
    PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" python -m pip install -q -r "$ENVDIR/requirements.lock.txt"
else
    PYTHONNOUSERSITE=1 conda env create -q -y -f "$ENVDIR/environment.yml"
fi

echo "== 2/5 upstream source at ${COMMIT:0:7} + patch -> $AW_ROOT/source"
SRC="$AW_ROOT/source"
[ -d "$SRC/.git" ] || git clone -q "$UPSTREAM" "$SRC"
if [ "$(git -C "$SRC" rev-parse HEAD)" != "$COMMIT" ]; then
    git -C "$SRC" fetch -q origin "$COMMIT" 2>/dev/null || git -C "$SRC" fetch -q origin
    git -C "$SRC" checkout -q --detach "$COMMIT"
fi
if git -C "$SRC" diff --quiet; then
    git -C "$SRC" apply "$REPO/patches/androidworld/android_world.patch"
elif ! git -C "$SRC" apply --reverse --check "$REPO/patches/androidworld/android_world.patch" 2>/dev/null; then
    echo "error: $SRC has local changes that are not our patch; remove the directory and run again" >&2; exit 1
fi
if [ ! -f "$SRC/android_world/task_evals/information_retrieval/proto/state_pb2.py" ]; then
    (cd "$SRC" && for p in $(find android_world -name "*.proto"); do
        PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" python -m grpc_tools.protoc -I. --python_out=. "$p"
    done)
fi

# rt <bash command line>: run it in the runtime (the container, or the conda env) with the SDK environment.
if [ "$RUNTIME" = docker ]; then
    echo "== 3/5 docker image $IMAGE"
    docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" "$ENVDIR"
    STAGE="$AW_ROOT/work/setup/code/metaenv/benchmarks"
    rm -rf "$STAGE" && mkdir -p "$STAGE" && cp -r "$CODE" "$STAGE/androidworld"
    RTCODE="$STAGE/androidworld"
    METAENV_AW_IMAGE="$IMAGE" bash "$CODE/container.sh" up
    rt() { bash "$CODE/container.sh" exec "source $RTCODE/sdk_env.sh && $*"; }
else
    echo "== 3/5 native runtime: no image"
    RTCODE="$CODE"
    rt() { PYTHONNOUSERSITE=1 conda run --no-capture-output -n "$ENV_NAME" bash -c "source $RTCODE/sdk_env.sh && $*"; }
fi

echo "== 4/5 Android SDK -> $AW_ROOT/sdk"
if [ ! -x "$AW_ROOT/sdk/cmdline-tools/latest/bin/sdkmanager" ]; then
    mkdir -p "$AW_ROOT/sdk/cmdline-tools"
    curl -fsSL -o "$AW_ROOT/sdk/clt.zip" "$CMDLINE_TOOLS"
    unzip -q -o "$AW_ROOT/sdk/clt.zip" -d "$AW_ROOT/sdk/cmdline-tools"
    rm -rf "$AW_ROOT/sdk/cmdline-tools/latest"
    mv "$AW_ROOT/sdk/cmdline-tools/cmdline-tools" "$AW_ROOT/sdk/cmdline-tools/latest"
    rm "$AW_ROOT/sdk/clt.zip"
fi
if [ ! -x "$AW_ROOT/sdk/emulator/emulator" ] || [ ! -d "$AW_ROOT/sdk/system-images/android-33/google_apis/x86_64" ]; then
    rt 'yes | sdkmanager --licenses > /dev/null; sdkmanager "platform-tools" "emulator" "platforms;android-33" "system-images;android-33;google_apis;x86_64" > /dev/null'
fi
rt 'emulator -accel-check' || { echo "error: the emulator cannot use KVM in this runtime" >&2; exit 1; }

echo "== 5/5 AVD AndroidWorldAvd with the AndroidWorld apps -> $AW_ROOT/avd"
if [ ! -d "$AW_ROOT/avd/AndroidWorldAvd.avd" ]; then
    rt 'echo no | avdmanager create avd -n AndroidWorldAvd -k "system-images;android-33;google_apis;x86_64" -d pixel_6 > /dev/null'
fi
if [ ! -f "$AW_ROOT/avd/.apps_installed" ]; then
    # Boot the AVD writable once and let upstream's setup install and configure the apps (downloads the APKs;
    # 10-20 minutes). Every later run starts read-only copies of this device.
    rt "(emulator -avd AndroidWorldAvd -no-window -no-snapshot -no-boot-anim -no-audio -gpu swiftshader_indirect -grpc 8554 > $AW_ROOT/avd/setup_emulator.log 2>&1 &)
        for t in \$(seq 1 120); do [ \"\$(adb -s emulator-5554 shell getprop sys.boot_completed 2>/dev/null | tr -d '\\r')\" = 1 ] && break; sleep 5; done
        adb -s emulator-5554 root > /dev/null; sleep 5
        cd $SRC && python $RTCODE/setup_apps.py > $AW_ROOT/avd/setup_apps.log 2>&1; ok=\$?
        adb -s emulator-5554 emu kill > /dev/null 2>&1
        for t in \$(seq 1 60); do pgrep -u \$(id -u) -f '[q]emu-system' > /dev/null || break; sleep 2; done
        exit \$ok" || { echo "error: app setup failed; see $AW_ROOT/avd/setup_apps.log" >&2; exit 1; }
    touch "$AW_ROOT/avd/.apps_installed"
fi

[ "$RUNTIME" = docker ] && bash "$CODE/container.sh" down
echo "AndroidWorld ready: $AW_ROOT (runtime $RUNTIME)"
