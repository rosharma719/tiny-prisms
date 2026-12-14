#!/usr/bin/env bash
# Pretrain (4 methods x 3 seeds) then run the matched-budget few-shot stage (5 methods x 3 seeds).
# Usage: run_all.sh <upstream contextrnn dir> <out dir> [parallel jobs]
set -u
U=$1; OUT=$2; P=${3:-3}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT/logs
pre() { python3 $HERE/repro.py pretrain $1 $2 --upstream $U --out $OUT > $OUT/logs/pre_$1_$2.log 2>&1; echo "pre $1 $2 $?"; }
fs()  { python3 $HERE/repro.py fewshot  $1 $2 --upstream $U --out $OUT > $OUT/logs/fs_$1_$2.log 2>&1; echo "fs $1 $2 $?"; }
export -f pre fs; export U OUT HERE
for s in 0 1 2; do for m in contextrnn owp adam_ft hyper; do echo "$m $s"; done; done | xargs -P $P -n 2 bash -c 'pre "$0" "$1"'
for s in 0 1 2; do for m in contextrnn owp adam_ft hyper adam_scratch; do echo "$m $s"; done; done | xargs -P $P -n 2 bash -c 'fs "$0" "$1"'
