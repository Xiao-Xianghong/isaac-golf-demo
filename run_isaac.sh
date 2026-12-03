#!/usr/bin/env bash
set -euo pipefail
if (( $# == 0 )); then
    printf 'Usage: %s /path/to/isaac-sim [Isaac Sim options]\n' "$0" >&2
    exit 2
fi
isaac_root="$(cd -- "$1" && pwd)"
shift
exec "$isaac_root/isaac-sim.sh" \
    --enable omni.behavior.scripting.core \
    --enable isaacsim.robot_motion.motion_generation \
    --enable isaacsim.core.experimental.prims \
    --enable omni.replicator.core "$@"
