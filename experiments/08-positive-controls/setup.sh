#!/usr/bin/env bash
# Fetch the two upstream code releases at the commits used here (neither repo has a
# license file, so they are not copied into this repository), and the Python deps.
# Usage: setup.sh <dir to clone into>
set -eu
D=$1; mkdir -p $D; cd $D
git clone https://github.com/dunckerlab/contextrnn.git && git -C contextrnn checkout 4f8abe758e0ee6bcdcc8e333edd87428f3188b52
git clone https://github.com/anirudh9119/neural_production_systems.git && git -C neural_production_systems checkout 9fef8f35bc286e24adb08d279fca145a2804ae14
# torch from PyPI; opt_einsum matters: without it CXTRNN's 4-way einsum builds a
# batch x hidden x hidden x rank tensor every step and pretraining is ~20x slower.
pip install torch numpy scipy scikit-learn matplotlib tqdm opt_einsum
