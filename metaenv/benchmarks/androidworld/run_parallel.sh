#!/bin/bash
# Run the T3A agent on a list of AndroidWorld tasks with N emulators in parallel.
#   AW_ROOT=<data dir> OUT=<run dir> TASKS=TaskA,TaskB,... N=5 SEED=30 bash run_parallel.sh
# Needs the Android SDK and an AVD on which the apps have been installed once (scripts/setup/androidworld.sh).
# The instances start -read-only from that AVD, so each gets a throwaway copy of the set-up device. Instance i
# uses emulator slot k = BASE+i: console port 5554+2k, gRPC port 8554+k, so runs with disjoint BASE ranges can go
# at the same time. Re-running with the same OUT resumes: run.py skips tasks already in the shard's checkpoint dir.
#   AW_MODEL, AW_EFFORT            model and reasoning effort of the agent (gpt-6-luna, low)
#   AW_FORMAT_RETRIES, AW_ANSWER_ENDS   the Layer-1 protocol module of T3A (defaults 2 and 1; 0 and 0 = upstream T3A)
#   AW_OS_MODULE                   path of a learned Layer-2 module (unset: none)
#   KEEP_EMU=1                     leave the emulators running at the end (next run boots nothing)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/sdk_env.sh"
N=${N:-5}; BASE=${BASE:-0}; AGENT=${AGENT:-t3a_openai}; O=${OUT:?set OUT}; CORES=${CORES:-2}
export AW_MODEL=${AW_MODEL:-gpt-6-luna} AW_EFFORT=${AW_EFFORT:-low}
mkdir -p $O; O=$(cd $O && pwd)
SEED=${SEED:-30}

IFS=, read -ra ALL <<< "${TASKS:?set TASKS}"
echo "$(basename $O): ${#ALL[@]} tasks on $N emulators (slots $BASE..$((BASE+N-1))), agent $AGENT, model $AW_MODEL, module ${AW_OS_MODULE:-none}"

# No netsim. By default every emulator streams wifi and bluetooth through ONE shared netsimd. That process was the
# cause of every mass crash we saw: it exits with the emulator that started it, and when it is run standalone it
# logs each simulated bluetooth LE scan at debug level (44 GB in 20 min with 16 emulators) and then fails with
# "Buffers full", which aborts every connected emulator at once.
# -feature -WiFiPacketStream gives wifi through the emulator's own network stack; with --instance=<slot> the
# netsimd it would spawn exits at once, so the emulator runs without bluetooth emulation ("Unable to connect to
# packet streamer"). Only AndroidWorld's bluetooth toggle tasks depend on bluetooth.
emu_net_flags() {  # $1 = slot
  echo "-feature -WiFiPacketStream -netsim-args --instance=$1"
}
# Emulator overlays (-read-only copies) go to $ANDROID_TMP; remove what dead emulators left there.
mkdir -p $ANDROID_TMP
pgrep -u $(id -u) -f "[q]emu-system" > /dev/null || rm -rf ${ANDROID_TMP:?}/emulator-*

start_emulators() {  # start the instances that are not running, wait until all have booted
  local i cport gport t
  for i in $(seq 0 $((N-1))); do
    cport=$((5554+2*(BASE+i))); gport=$((8554+BASE+i))
    if ! adb devices | grep -q "emulator-$cport.*device"; then
      adb -s emulator-$cport emu kill > /dev/null 2>&1
      nohup emulator -avd AndroidWorldAvd -read-only -no-window -no-snapshot -no-boot-anim -no-audio \
        -memory 4096 -cores $CORES -gpu swiftshader_indirect $(emu_net_flags $((BASE+i))) -port $cport -grpc $gport >> $O/emu_$i.log 2>&1 &
      sleep 4  # stagger boots
    fi
  done
  for i in $(seq 0 $((N-1))); do
    cport=$((5554+2*(BASE+i)))
    for t in $(seq 1 120); do
      [ "$(adb -s emulator-$cport shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ] && break; sleep 5
    done
    adb -s emulator-$cport root > /dev/null
  done
}
start_emulators

run_shards() {  # $@ = task names; shard i runs every N-th task on emulator i
  local all=("$@") pids="" i j shard
  for i in $(seq 0 $((N-1))); do
    shard=""; for j in "${!all[@]}"; do [ $((j % N)) = $i ] && shard="$shard,${all[$j]}"; done
    [ -z "$shard" ] && continue
    (cd $AW_SRC && timeout ${SHARD_TIMEOUT:-3600} python run.py \
       --suite_family=android_world --agent_name=$AGENT --console_port=$((5554+2*(BASE+i))) --grpc_port=$((8554+BASE+i)) --task_random_seed=$SEED --tasks=${shard#,} \
       --output_path=$O/run_$i --checkpoint_dir=$O/ckpt_$i >> $O/shard_$i.log 2>&1) &
    pids="$pids $!"
  done
  wait $pids  # only the shards: the emulators are background jobs of this shell too
}

run_shards "${ALL[@]}"
# An emulator can die mid-run (seen once: no OOM, last lines from the WebView renderer). run.py then records an
# exception for every remaining task of that shard. Move those checkpoints aside and rerun them, at most three times.
for round in 1 2 3; do
  FAILED=$(python "$HERE/results.py" $O --infra-failed)
  [ -z "$FAILED" ] && break
  echo "rerun round $round: $FAILED"
  # Restart the emulators, not just the shards: the usual cause is an instance whose accessibility forwarder never
  # reached the host (every task fails before the first step), and that instance still shows as a running device,
  # so start_emulators alone would reuse it and the rerun would fail the same way.
  for i in $(seq 0 $((N-1))); do adb -s emulator-$((5554+2*(BASE+i))) emu kill > /dev/null 2>&1; done
  for t in $(seq 1 30); do adb devices | grep -qE "emulator-($(seq -s'|' $((5554+2*BASE)) 2 $((5554+2*(BASE+N-1)))))\b" || break; sleep 2; done
  start_emulators
  IFS=, read -ra RE <<< "$FAILED"
  run_shards "${RE[@]}"
done
[ "${KEEP_EMU:-0}" = 1 ] || for i in $(seq 0 $((N-1))); do adb -s emulator-$((5554+2*(BASE+i))) emu kill > /dev/null 2>&1; done
python "$HERE/results.py" $O
python "$HERE/slim.py" $O  # drop the per-step screenshots (text-only agent; ~95% of the checkpoint size)
