"""Run the upstream NPS arithmetic scripts (main.py / eval.py) on CPU without editing them.

Upstream: github.com/anirudh9119/neural_production_systems @ 9fef8f35 (synthetic/).
Shims only: tensor.cuda() becomes a no-op (the model hard-codes .cuda()), np.float is
restored (removed from numpy), DataLoader workers capped. Usage:
  python run_upstream.py <upstream_synthetic_dir> <run_dir> main.py|eval.py [args...]
"""
import os, runpy, sys
import numpy as np
import torch
import torch.utils.data as tud

upstream, run_dir, script, *args = sys.argv[1:]
np.float = float
torch.Tensor.cuda = lambda self, *a, **k: self
_DL = tud.DataLoader
def _dl(*a, **k):
    k['num_workers'] = 0
    return _DL(*a, **k)
tud.DataLoader = _dl
torch.set_num_threads(int(os.environ.get('NPS_THREADS', '1')))
sys.path.insert(0, upstream)
os.chdir(run_dir)
sys.argv = [script] + args
runpy.run_path(os.path.join(upstream, script), run_name='__main__')
