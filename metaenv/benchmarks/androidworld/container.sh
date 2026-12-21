#!/bin/bash
# The AndroidWorld runtime container, for hosts where /dev/kvm is reachable through docker (the usual case when the
# user is in group docker but not in group kvm). One long-lived container holds the emulators, adb and python.
# It runs as the calling user plus the group that owns /dev/kvm, so no file is root-owned, and it mounts exactly
# one directory, AW_ROOT (at the same path), which must be on a disk the docker daemon can read.
#   AW_ROOT=<dir> bash container.sh up                 start the container if it is not running
#   AW_ROOT=<dir> bash container.sh exec <command...>  run a bash command line in it (working directory AW_ROOT)
#   bash container.sh down                             remove the container (and every emulator in it)
# Environment: METAENV_AW_IMAGE (metaenv-androidworld:1.0), METAENV_AW_CONTAINER (metaenv-androidworld), METAENV_AW_NETWORK
# (metaenv-androidworld-net), METAENV_AW_SUBNET (fd00:a11:2::/64), METAENV_AW_SHM (16g). Variables named in AW_PASS_ENV
# (space-separated) are passed into `exec` from the caller's environment; OPENAI_API_KEY always is.
set -eu
NAME=${METAENV_AW_CONTAINER:-metaenv-androidworld}; IMAGE=${METAENV_AW_IMAGE:-metaenv-androidworld:1.0}
NET=${METAENV_AW_NETWORK:-metaenv-androidworld-net}

case ${1:?up | exec | down} in
  up)
    A=${AW_ROOT:?set AW_ROOT}
    [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = true ] && exit 0
    docker rm -f $NAME > /dev/null 2>&1 || true
    mkdir -p $A/home $A/tmp
    # The emulator opens its modem on ::1; name resolution refuses ::1 unless the container has an IPv6 address.
    docker network inspect $NET > /dev/null 2>&1 || docker network create --ipv6 --subnet ${METAENV_AW_SUBNET:-fd00:a11:2::/64} $NET > /dev/null
    docker run -d --init --name $NAME --network $NET --device /dev/kvm --user $(id -u):$(id -g) \
      --group-add $(stat -c %g /dev/kvm) --shm-size ${METAENV_AW_SHM:-16g} -e HOME=$A/home -e USER=$(id -un) -e AW_ROOT=$A \
      -v $A:$A -w $A $IMAGE sleep infinity > /dev/null ;;
  exec)
    shift
    flags="-e OPENAI_API_KEY"
    for v in ${AW_PASS_ENV:-}; do flags="$flags -e $v"; done
    docker exec $flags $NAME bash -c "$*" ;;
  down) docker rm -f $NAME > /dev/null 2>&1 || true ;;
esac
