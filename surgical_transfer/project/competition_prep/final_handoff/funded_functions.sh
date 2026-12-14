# Source in Bash from the restored project, inside the funded Halo environment.
S960_HANDOFF_PROJECT=$(pwd -P)
export S960_HANDOFF_PROJECT S960_HANDOFF_NATIVE="$NATIVE"
export PYTHONPATH="$S960_HANDOFF_PROJECT:$HALO_SRC"
export VLLM_CUDA_DEVICES=${VLLM_CUDA_DEVICES:-0,1} VLLM_TP=${VLLM_TP:-2} VLLM_PORT=${VLLM_PORT:-8000}
export VLLM_TOOL_CALLING_FLAGS='' VLLM_REASONING_PARSER=gemma4 VLLM_EXTRA_ARGS='--max-model-len 4096'
SERVER=http://localhost:$VLLM_PORT
CHAT="$SERVER/v1/chat/completions"
CP=competition_prep
EXPORTS=competition_prep.final_handoff.worker_exports
STUDY=competition_prep.training.study
REVIEW=competition_prep.needle_transfer.review
DOSES=competition_prep.needle_transfer.adapt
COMP=competition_prep.components.train
SOLO=competition_prep.bidirectional_blocks.run
PROBE=gpu_prep_s960.handoff.grpo_readiness.sync_probe
BASELINE="$RUN/psm1"
LIVE="$RUN/grpo"
train4() {
    CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
        torchrun --standalone --nproc-per-node=4 --module "$@"
}
compose() {
    docker compose -p s960-rollout -f "$HALO_SRC/docker-compose.vllm.yml" "$@"
}
load_export() {
    local weights=$1 receipt=$2
    mkdir "$receipt"
    export VLLM_MODEL="$weights"
    compose up -d --wait --force-recreate vllm-server
    compose logs --no-color vllm-server > "$receipt/engine.log"
    curl -fsS "$SERVER/v1/models" > "$receipt/models.json"
    MODEL_ID=$(python -c 'import json,sys
ids=[v["id"] for v in json.load(open(sys.argv[1]))["data"]]
if sys.argv[2] not in ids: raise SystemExit(f"Expected {sys.argv[2]}, got {ids}")
print(sys.argv[2])' "$receipt/models.json" "$weights")
    export MODEL_ID
}
release_group() {
    python -m gpu_prep_s960.handoff.grpo_readiness.release_group \
        --practice-case P01 --group-size 4 --sim-python "$SIM" --native-library "$NATIVE" \
        --endpoint "$CHAT" --model "$MODEL_ID" --out "$1"
}
capture() {
    python -m "$PROBE" capture --stage "$1" --model "$MODEL_ID" \
        --endpoint "$SERVER/v1/completions" --evidence "$2" --out "$3"
}
merge_export() {
    python -m "$EXPORTS" merge "$1" "$2" "$PROCESSOR" "$HALO_SRC"
}
fit() {
    local module=$1 plan=$2
    train4 "$module" train "$plan/sft.yaml"
    python -m competition_prep.training.check "$plan/sft" --update > "$plan/update.json"
    python -m "$module" coverage "$plan" > "$plan/coverage.json"
    python -c 'import json,sys
c=json.load(open(sys.argv[1]))
if c.get("supervised_tokens",c.get("loss_tokens",0))<=0: raise SystemExit("No supervised action tokens")' "$plan/coverage.json"
    merge_export "$plan" sft
}
dev() {
    if ! "$SIM" -B -m competition_prep.needle_transfer.evaluate "$1" --panel development --case 1 \
        --model "$MODEL_ID" --endpoint "$CHAT"; then
        python -c 'import json,sys
r=json.load(open(sys.argv[1]))
if (r["failure_kind"],r["model"],r["panel"]) != ("model_action",sys.argv[2],"development"): raise SystemExit(1)
print(json.dumps(r))' "$1/attempt-failure.json" "$MODEL_ID"
    fi
}
cell() {
    local panel=$1 branch=$2 dose=$3 receipt="$RUN/load-$1-$2-$3"
    local weights
    weights=$(python -c 'import json,sys
from pathlib import Path
from competition_prep.final_handoff.worker_exports import panel_assets
from competition_prep.training.study import checkpoint_identity
m=json.load(open(sys.argv[1]))
c=m["cells"][sys.argv[2]]
if m["assets"]!=panel_assets() or checkpoint_identity(Path(c["path"]))!=c: raise SystemExit("Freeze changed")
print(c["path"])' "$RUN/$panel-freeze.json" "$branch/$dose")
    load_export "$weights" "$receipt"
    dev "$receipt/development" > "$receipt/dev.json"
    local number path
    for number in {1..16}; do
        printf -v path '%s/%s/%s/%s/%02d' "$RUN" "$panel" "$branch" "$dose" "$number"
        if [[ -e "$path" ]]; then echo "Existing first attempt at $path" >&2; return 1; fi
        if ! "$SIM" -B -m competition_prep.needle_transfer.evaluate "$path" --panel "$panel" \
            --case "$number" --endpoint "$CHAT" --model "$MODEL_ID" > "$receipt/case-$number.log" 2>&1; then
            # A bad policy command consumes this first attempt. A worker fault needs diagnosis.
            python -c 'import json, sys
record = json.load(open(sys.argv[1]))
expected = ("failed", 2, "model_action", sys.argv[2], int(sys.argv[3]), sys.argv[4])
actual = tuple(record.get(k) for k in ("status", "schema_version", "failure_kind", "panel", "case", "model"))
if actual != expected:
    raise SystemExit(f"Paused cell after case {sys.argv[3]}. Inspect {sys.argv[1]}.")' \
                "$path/attempt-failure.json" "$panel" "$number" "$MODEL_ID" || return 1
        fi
    done
}
