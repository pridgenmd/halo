#!/usr/bin/env bash
# From the restored project, score one mounted merged checkpoint on one node.
set -euo pipefail
: "${SIM:?set simulator launcher}" "${HALO_SRC:?set Halo checkout}" "${HALO_SCRATCH:?set shared mount}"
export NATIVE=${NATIVE:-$(dirname "$SIM")/s960-geometry}
weights=$(cd "${1:?supply a checkpoint under HALO_SCRATCH}" && pwd -P)
output=${2:?supply a new evaluation directory}
shift 2
mkdir "$output"
RUN=$(cd "$output" && pwd -P)
export RUN
source competition_prep/final_handoff/funded_functions.sh
load_export "$weights" "$RUN/serving"
"$SIM" -B -m competition_prep.needle_transfer.submission_eval score "$RUN/evaluation" \
    --model "$MODEL_ID" --endpoint "$CHAT" "$@"
