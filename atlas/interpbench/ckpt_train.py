"""Run upstream InterpBench training with periodic and best-so-far checkpoints.

Upstream (circuits_benchmark main.py + iit BaseModelPair.train) saves the low-level model only
after training returns, so a run stopped by a pod cap leaves no weights. This wrapper patches the
per-epoch logging hook (called once per epoch with the fresh validation metrics) to save:
  <ckpt_dir>/epoch{N}.pth           every --every epochs (default 25)
  <ckpt_dir>/best.pth + best.json   whenever the minimum accuracy metric (strict accuracy is the
                                    binding one in practice) reaches a new maximum
Qualification is unchanged: early stopping and the final save remain upstream's.

Usage (from the InterpBench src directory, same arguments as `python main.py ...`):
    CKPT_DIR=../seed2/ckpt CKPT_EVERY=25 python /path/to/ckpt_train.py train iit -i 7 ...
"""
import json
import os
import runpy
import sys
from pathlib import Path

import torch
from iit.model_pairs.base_model_pair import BaseModelPair
from iit.utils.metric import MetricType

CKPT = Path(os.environ.get("CKPT_DIR", "ckpt"))
EVERY = int(os.environ.get("CKPT_EVERY", "25"))
_original = BaseModelPair._print_and_log_metrics
_best = {"score": float("-inf")}


def _patched(self, epoch, metrics, *args, **kwargs):
    out = _original(self, epoch, metrics, *args, **kwargs)
    CKPT.mkdir(parents=True, exist_ok=True)
    accs = {m.get_name(): m.get_value() for m in self.test_metrics
            if m.type == MetricType.ACCURACY and isinstance(m.get_value(), float)}
    score = min(accs.values()) if accs else float("-inf")
    if (epoch + 1) % EVERY == 0:
        torch.save(self.ll_model.state_dict(), CKPT / f"epoch{epoch + 1}.pth")
    if score > _best["score"]:
        _best["score"] = score
        torch.save(self.ll_model.state_dict(), CKPT / "best.pth")
        (CKPT / "best.json").write_text(json.dumps({"epoch": epoch + 1, "val_accuracies": accs}))
    return out


BaseModelPair._print_and_log_metrics = _patched

if __name__ == "__main__":
    sys.argv = ["main.py", *sys.argv[1:]]
    runpy.run_path("main.py", run_name="__main__")
