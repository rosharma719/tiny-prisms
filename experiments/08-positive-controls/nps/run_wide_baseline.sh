#!/usr/bin/env bash
# Capacity check: the no-rules baseline with nhid=352, which gives it about as many
# trained parameters as NPS actually uses (~69K; NPS builds 2.1M but most modules are
# unused on this task). Same script and settings otherwise. Seeds 1-3.
set -u
U=$1; RUNS=$2; HERE=$(cd "$(dirname "$0")" && pwd)
COMMON="--comm False --grad no --transformer yes --application_option 3.0.-1 --use_attention --alternate_training no --n_templates 2 --algo lstm --use_entropy False --lr 0.0001 --drop 0.5 --nhid 352 --num_blocks 4 --topk 4 --nlayers 1 --emsize 300 --log-interval 50 --perm_inv False --epochs 100 --train_len 50 --test_len 200 --gumble_anneal_rate 0.01 --rule_time_steps 1 --rule_emb_dim 32 --batch_size 50 --use_biases False"
for seed in 1 2 3; do d=0-32-352-$seed-False; mkdir -p $RUNS/$d
  python3 $HERE/run_upstream.py $U $RUNS main.py --use_rules $COMMON --generalize False --num_rules 0 --seed $seed --save_dir $d > $RUNS/$d/train.log 2>&1
  python3 $HERE/run_upstream.py $U $RUNS eval.py --use_rules $COMMON --split mcd1 --timesteps 10 --num_rules 0 --seed $seed --save_dir $d > $RUNS/$d/eval.log 2>&1
  echo "done $d $(date -u +%H:%M)"; done
