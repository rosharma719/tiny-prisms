#!/usr/bin/env bash
# Sourced by runpod-overnight.sh to reuse its deadline and phase log.

if [[ ! -s "$output/qwen-oracle.json" ]]; then
    phase qwen-oracle-retry 3000 env PYTHONPATH="$PYTHONPATH:$PWD/.llm" python -m atlas.glass.mapping_oracle \
        --offline --out "$output/qwen-oracle.json"
fi
if [[ ! -s "$output/qwen-transfer.json" ]]; then
    phase qwen-transfer-retry 2400 env PYTHONPATH="$PYTHONPATH:$PWD/.llm" python -m atlas.glass.mapping_transfer \
        --offline --out "$output/qwen-transfer.json"
fi
phase qwen-extra-interfaces 2300 env PYTHONPATH="$PYTHONPATH:$PWD/.llm" python -m atlas.glass.mapping_oracle \
    --offline --prompt-format calibrated --extra-interfaces --out "$output/qwen-extra-interfaces.json"
phase qwen-oracle-calibrated 1800 env PYTHONPATH="$PYTHONPATH:$PWD/.llm" python -m atlas.glass.mapping_oracle \
    --offline --prompt-format calibrated --out "$output/qwen-oracle-calibrated.json"
phase qwen-transfer-calibrated 2100 env PYTHONPATH="$PYTHONPATH:$PWD/.llm" python -m atlas.glass.mapping_transfer \
    --offline --prompt-format calibrated --out "$output/qwen-transfer-calibrated.json"

if [[ -f "$output/exit-status" && "$(cat "$output/exit-status")" == 0 ]]; then
    for condition in train16 n160; do
        pool=(--pool train16)
        if [[ "$condition" == n160 ]]; then pool+=(--train-count 160); fi
        tag="-cuda-$condition"
        phase "gate1-step-$condition" 1300 python -m atlas.census.simulator run --device cuda \
            --candidates step --steps 3000 --seeds 0 1 --lr 0.003 \
            "${pool[@]}" --tag="$tag" --out "$output/gate1-step-$condition.json"
        for path in runs/census/simulator/step-seed*"$tag.pt"; do
            if [[ -f "$path" ]]; then cp "$path" "$output/"; fi
        done
    done
fi

if [[ -f "$output/gate1-shift-training.json" ]]; then
    matched_steps=$(python - "$output" <<'PY'
import json, statistics, sys
from pathlib import Path

base = Path(sys.argv[1])
edited = json.loads((base / "gate1-shift-training.json").read_text())["final"]
natural = []
for seed in (0, 1):
    path = base / f"triangle-train_8_16-seed{seed}.json"
    if path.exists():
        natural.extend(json.loads(path.read_text())["final"].values())
if len(edited) != 2 or len(natural) != 2:
    print(0)
else:
    edited_time = statistics.mean(row["seconds"] for row in edited.values())
    natural_time = statistics.mean(row["seconds"] for row in natural)
    print(min(9000, round(3000 * edited_time / natural_time)))
PY
)
    if (( matched_steps > 3000 )); then
        phase gate1-matched-natural 2100 python -m atlas.census.simulator run --device cuda \
            --candidates triangle --pool train_8_16 --steps "$matched_steps" --seeds 0 1 --lr 0.003 \
            --tag=-cuda-matched-natural --out "$output/gate1-matched-natural.json"
        for path in runs/census/simulator/triangle-seed*-cuda-matched-natural.pt; do
            if [[ -f "$path" ]]; then cp "$path" "$output/"; fi
        done
    fi
    phase gate1-loop1-focus 1700 python -m atlas.census.simulator run --device cuda \
        --candidates triangle --pool train_8_16 --steps 3000 --seeds 0 1 --lr 0.003 \
        --causal-weight 0.5 --causal-loop1-ratio 3 --tag=-cuda-loop1-focus --out "$output/gate1-loop1-focus.json"
    if [[ -f runs/census/simulator/triangle-seed0-cuda-loop1-focus.pt &&
          -f runs/census/simulator/triangle-seed1-cuda-loop1-focus.pt ]]; then
        cp runs/census/simulator/triangle-seed{0,1}-cuda-loop1-focus.pt "$output/"
        phase gate1-loop1-fresh 360 python -m atlas.census.fresh_causal_panel --out "$output/gate1-loop1-fresh.json" \
            runs/census/simulator/triangle-seed{0,1}-cuda-loop1-focus.pt
    fi
fi

phase gate1-inference 900 python -m atlas.census.simulator bench --device cuda --out "$output/gate1-inference.json"

if qualified=$(python - "$output" <<'PY'
import json
from pathlib import Path
import sys

base = Path(sys.argv[1])
arms = {}
def passes(test):
    edits = test["interventions"]
    return (test["agreement"][-1] >= .99 and test["graph_exact"] >= .95
            and len(edits) == 4
            and all(x["recomputed"] > 0 and x["recomputed_right"] >= .90 for x in edits.values()))

fresh_path = base / "gate1-loop1-fresh.json"
fresh = json.loads(fresh_path.read_text()) if fresh_path.exists() else {}
for path in sorted(base.glob("*.json")):
    data = json.loads(path.read_text())
    settings = data.get("settings", {})
    if settings.get("steps") != 3000 or settings.get("test_count") != 1024:
        continue
    for key, result in data.get("final", {}).items():
        candidate, seed = key.split("/")
        if seed not in ("seed0", "seed1"):
            continue
        tag = settings["tag"]
        test = result["test"]
        qualified = passes(test)
        if tag == "-cuda-loop1-focus":
            on_fresh = fresh.get(f"{candidate}-{seed}{tag}")
            qualified = qualified and bool(on_fresh) and passes(on_fresh)
        arm = arms.setdefault((candidate, tag), {"settings": settings, "seeds": {}})
        arm["seeds"][seed] = qualified

eligible = [(candidate, tag, arm) for (candidate, tag), arm in arms.items()
            if arm["seeds"] == {"seed0": True, "seed1": True}]
report = {"arms": {f"{k[0]}{k[1]}": v["seeds"] for k, v in arms.items()},
          "qualified_two_seed": [f"{candidate}{tag}" for candidate, tag, _ in eligible]}
(base / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
if not eligible:
    sys.exit(1)
candidate, tag, arm = eligible[0]
config = arm["settings"]
print(candidate, tag, config["pool"], config.get("train_count") or 0, config.get("causal_weight", 0.0),
      config.get("causal_loop1_ratio", 1))
PY
); then
    read -r candidate tag pool count causal ratio <<< "$qualified"
    selection=(--pool "$pool")
    if (( count > 0 )); then selection+=(--train-count "$count"); fi
    phase gate1-confirm 1200 python -m atlas.census.simulator run --device cuda \
        --candidates "$candidate" --seeds 2 --steps 3000 --lr 0.003 --causal-weight "$causal" --causal-loop1-ratio "$ratio" \
        "${selection[@]}" --tag="$tag" --out "$output/gate1-confirm.json"
    if [[ -f "runs/census/simulator/$candidate-seed2$tag.pt" ]]; then
        phase gate1-fresh-graphs 300 python -m atlas.census.fresh_causal_panel \
            runs/census/simulator/"$candidate"-seed{0,1,2}"$tag.pt" --out "$output/gate1-fresh-graphs.json"
    fi
    if python - "$output/gate1-confirm.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    sys.exit(1)
results = json.loads(p.read_text())["final"]
if not results:
    sys.exit(1)
test = next(iter(results.values()))["test"]
edits = test["interventions"]
sys.exit(not (test["agreement"][-1] >= .99 and test["graph_exact"] >= .95 and len(edits) == 4
              and all(x["recomputed"] > 0 and x["recomputed_right"] >= .90 for x in edits.values())))
PY
    then
        cp "runs/census/simulator/$candidate-seed2$tag.pt" "$output/"
        phase bellman-ford-acquisition 3000 python -m atlas.census.transfer_acquisition \
            --candidate "$candidate" --checkpoint "runs/census/simulator/$candidate-seed0$tag.pt" \
            --out "$output/bellman-ford-acquisition.json"
    fi
fi

if python - "$output" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
passed = []
for name in ("qwen-oracle-calibrated.json", "qwen-extra-interfaces.json"):
    path = root / name
    if not path.exists():
        continue
    results = json.loads(path.read_text())["seeds"]
    if len(results) < 3:
        continue
    labels = set.intersection(*(set(seed["prefixes"]) for seed in results.values()))
    for label in sorted(labels):
        cells = [seed["prefixes"][label] for seed in results.values()]
        if all(x["query"]["correct"] / x["query"]["items"] >= .80
               and x["composition"]["correct"] / x["composition"]["items"] >= .70
               and x["composition_wrong_code"]["correct"] / x["composition_wrong_code"]["items"] <= .40
               for x in cells):
            passed.append(label)
(root / "qwen-oracle-gate.json").write_text(json.dumps({"qualified": passed}, indent=2) + "\n")
sys.exit(not passed)
PY
then
    phase rearc-code-oracle 2400 python -m atlas.glass.rearc_code_oracle --out "$output/rearc-code-oracle.json"
fi
