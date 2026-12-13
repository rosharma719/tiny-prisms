"""Frozen SmolLM2 CPU/MPS forward and generation calibration."""

import argparse
import json
import resource
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    path = ROOT / "assets" / "smollm2"
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
        dtype=torch.float32 if args.device == "cpu" else torch.float16,
    ).eval().to(args.device)
    if args.device == "mps":
        torch.mps.synchronize()
    loading = perf_counter() - started
    batch = tokenizer("The sequence of square numbers is 1, 4, 9, 16,", return_tensors="pt").to(args.device)
    with torch.inference_mode():
        model(**batch)
        if args.device == "mps":
            torch.mps.synchronize()
        started = perf_counter()
        result = model.generate(**batch, min_new_tokens=24, max_new_tokens=24, do_sample=False)
        if args.device == "mps":
            torch.mps.synchronize()
    elapsed = perf_counter() - started
    row = dict(device=args.device, parameters=sum(p.numel() for p in model.parameters()),
               load_seconds=loading, seconds=elapsed, generated_tokens=24,
               tokens_per_second=24 / elapsed, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               completion=tokenizer.decode(result[0, batch["input_ids"].size(1):].tolist()))
    if args.device == "mps":
        row["mps_driver_bytes_after_generate"] = torch.mps.driver_allocated_memory()
    info = json.dumps(row, indent=2)
    (ROOT / f"smollm2-{args.device}.json").write_text(info + "\n")
    print(info)


if __name__ == "__main__":
    main()
