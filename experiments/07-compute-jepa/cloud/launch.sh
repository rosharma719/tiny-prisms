#!/usr/bin/env bash
# Run the Compute-JEPA plan. Without --go it only builds a tiny corpus, times
# short runs and prints the projected hours and cost. Add --go to run it all.
# Safe to run again after a stop: finished work is skipped and runs resume.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
mkdir -p runs/cloud
python -u -m atlas.computejepa.cloud_run --work runs/cloud "$@" 2>&1 | tee -a runs/cloud/launcher.log
