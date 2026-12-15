#!/usr/bin/env bash
# Run after runpod-gate1.sh has been launched. Start both from the same checkout.
set -euo pipefail
: "${TRAIN_UNTIL:?Set the UTC Unix epoch cutoff for all experiments}"
output=runs/census/simulator/overnight
mkdir -p "$output"
export PYTHONUNBUFFERED=1
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/.deps"

finish() {
    status=$?
    printf '%s\n' "$status" > "$output/overnight-status.tmp"
    mv "$output/overnight-status.tmp" "$output/overnight-status"
}
trap finish EXIT

phase() {
    local name=$1 cap=$2 remaining status=0
    shift 2
    remaining=$((TRAIN_UNTIL - $(date +%s)))
    if (( remaining <= 0 )); then
        return 0
    fi
    if (( cap < remaining )); then
        remaining=$cap
    fi
    printf '%s start %s cap=%s\n' "$(date -u +%FT%TZ)" "$name" "$remaining" >> "$output/stages.log"
    timeout --kill-after=30s "${remaining}s" "$@" > "$output/$name.log" 2>&1 || status=$?
    printf '%s exit %s status=%s\n' "$(date -u +%FT%TZ)" "$name" "$status" >> "$output/stages.log"
}

while [[ ! -f "$output/exit-status" ]] && (( $(date +%s) < TRAIN_UNTIL )); do
    sleep 20
done

# The communication ceiling is independent of the CLRS gate.
phase qwen-oracle 3000 env PYTHONPATH="$PWD/.llm:$PYTHONPATH" python -m atlas.glass.mapping_oracle \
    --offline --out "$output/qwen-oracle.json"
phase qwen-transfer 2400 env PYTHONPATH="$PWD/.llm:$PYTHONPATH" python -m atlas.glass.mapping_transfer \
    --offline --out "$output/qwen-transfer.json"

if [[ -f "$output/exit-status" && "$(cat "$output/exit-status")" == 0 ]]; then
    phase gate1-shift-training 2400 python -m atlas.census.simulator run --device cuda \
        --candidates triangle --pool train_8_16 --steps 3000 --seeds 0 1 --lr 0.003 \
        --causal-weight 0.5 --tag=-cuda-shift-training --out "$output/gate1-shift-training.json"
    for seed in 0 1; do
        path="runs/census/simulator/triangle-seed$seed-cuda-shift-training.pt"
        if [[ -f "$path" ]]; then cp "$path" "$output/"; fi
    done
    phase gate1-extended-sizes 2100 python -m atlas.census.simulator run --device cuda \
        --candidates triangle step --pool train_8_32 --steps 3000 --seeds 0 1 --lr 0.003 \
        --tag=-cuda-extended --out "$output/gate1-extended-sizes.json"
    for path in runs/census/simulator/*-cuda-extended.pt; do
        if [[ -f "$path" ]]; then cp "$path" "$output/"; fi
    done
fi

phase dynamics-reference 2500 python -m atlas.census.dynamics --device cuda \
    --pretrain-steps 1200 --adapt-steps 120 --out "$output/dynamics-reference.json"
for seed in 6101 6102; do
    phase "conditional-$seed" 2200 python -m atlas.census.conditional_dynamics --seed "$seed" \
        --steps 650 --out "$output/conditional-$seed.json"
done

if [[ -f "$output/exit-status" && "$(cat "$output/exit-status")" == 0 ]]; then
    for candidate in replica memory; do
        for condition in train16 train_8_16 train_8_32 n160; do
            pool=(--pool "$condition")
            if [[ "$condition" == n160 ]]; then pool=(--pool train16 --train-count 160); fi
            tag="-cuda-${condition}"
            phase "gate1-$candidate-$condition" 2400 python -m atlas.census.simulator run --device cuda \
                --candidates "$candidate" --steps 3000 --seeds 0 1 --lr 0.003 \
                "${pool[@]}" --tag="$tag" --out "$output/gate1-$candidate-$condition.json"
            for path in runs/census/simulator/"$candidate"-seed*"$tag.pt"; do
                if [[ -f "$path" ]]; then cp "$path" "$output/"; fi
            done
        done
    done
fi

if [[ -f experiments/06-composable-faculties/runpod-followups.sh ]]; then
    source experiments/06-composable-faculties/runpod-followups.sh
fi
