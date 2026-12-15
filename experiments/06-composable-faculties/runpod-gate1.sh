#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Leave at least 20 minutes before the Pod stop deadline.
: "${TRAIN_UNTIL:?Set TRAIN_UNTIL to the UTC Unix epoch when training must stop}"
data=runs/census/simulator
output="$data/overnight"
mkdir -p "$output"
export PYTHONUNBUFFERED=1

finish() {
    status=$?
    printf '%s\n' "$status" > "$output/exit-status.tmp"
    mv "$output/exit-status.tmp" "$output/exit-status"
}
trap finish EXIT

run() {
    local remaining
    remaining=$((TRAIN_UNTIL - $(date +%s)))
    if (( remaining <= 0 )); then
        return 124
    fi
    timeout --kill-after=30s "${remaining}s" python -m atlas.census.simulator "$@"
}

python -c 'import torch, numpy, safetensors; assert torch.cuda.is_available(); print(torch.__version__, numpy.__version__, safetensors.__version__, torch.cuda.get_device_name())'
run verify
cp "$data/verify.json" "$output/verify.json"

run run --device cuda --candidates triangle --seeds 0 --lr 0.003 \
    --pool train_8_16 --steps 100 --val-count 64 --test-count 32 --interventions 32 \
    --controls --tag=-cuda-smoke --out "$output/smoke.json"

python - "$output/smoke.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    data = json.load(stream)
teacher = data["controls"]["teacher"]["test"]
persistence = data["controls"]["persistence"]["test"]
assert teacher["graph_exact"] == 1.0
assert len(teacher["interventions"]) == 4
assert all(x["recomputed"] > 0 and x["recomputed_right"] == 1.0
           for x in teacher["interventions"].values())
assert all(x["recomputed_right"] == 0.0 for x in persistence["interventions"].values())
PY

for arm in triangle:train_8_16 triangle:train16 step:train_8_16 triangle:n160; do
    candidate=${arm%:*}
    condition=${arm#*:}
    pool=(--pool "$condition")
    if [[ "$condition" == n160 ]]; then
        pool=(--pool train16 --train-count 160)
    fi
    tag="-cuda-${condition}"
    for seed in 0 1; do
        run run --device cuda --candidates "$candidate" --seeds "$seed" --lr 0.003 \
            --steps 3000 --val-count 256 --test-count 1024 --interventions 256 \
            "${pool[@]}" --tag="$tag" --out "$output/$candidate-$condition-seed$seed.json"
        cp "$data/$candidate-seed$seed$tag.pt" "$output/"
    done
done
