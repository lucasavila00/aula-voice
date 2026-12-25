#!/bin/bash
# Arm 77: arm 76 with a larger goal, the movement of v0.0.5-george in place of the teacher's (--movement-more 1.6).
# The rule envelope_movement of v0.0.5-george makes the movement larger than the teacher's, most of all in the small glides.
#   bash scripts/arm77.sh <set folder> <arm 44 milestone> <run folder> <log>
# All else is that of scripts/arm76.sh. The run is 5,000 steps.
set -euo pipefail
export MORE=1.6 STEPS="${STEPS:-5000}"
exec bash "$(dirname "$0")/arm76.sh" "$@"
