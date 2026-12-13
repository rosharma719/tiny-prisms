"""Compare native and pyvene activation interchange on public MIB contrasts."""

import hashlib
import json
from importlib.metadata import version

import torch

from .benchmark import OUT
from .qualify import qwen_checkpoint

DATA = OUT / "upstream/mib-arithmetic/test.jsonl"
CHECKSUM = "84373e6ee8d3eb440bb29ee365e20de58d8b700ba0869b763b64eb478752d954"


@torch.inference_mode()
def main():
    from pyvene import IntervenableModel

    torch.set_num_threads(3)
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise RuntimeError("Unexpected MIB arithmetic file")
    rows = [json.loads(line) for line in raw.splitlines()]
    model, tokenizer, _ = qwen_checkpoint(torch.device("cpu"))
    model.eval()
    layer = len(model.model.layers) // 2
    block = model.model.layers[layer]
    pyvene = IntervenableModel(
        {"layer": layer, "component": "block_output", "unit": "pos"}, model=model
    )

    def native(base, donor):
        saved = []

        def capture(_block, _args, output):
            saved.append(output[:, -1, :])

        def patch(_block, _args, output):
            patched = output.clone()
            patched[:, -1, :] = saved[0]
            return patched

        with block.register_forward_hook(capture):
            source = model(**donor, use_cache=False).logits[0, -1]
        with block.register_forward_hook(patch):
            output = model(**base, use_cache=False).logits[0, -1]
        return source, output

    result = []
    for row in rows:
        if row["num_digit"] != 2:
            continue
        target = row["ones_carry_counterfactual"]
        truth, changed = [
            tokenizer.encode(str(example["label"]), add_special_tokens=False)[0]
            for example in (row, target)
        ]
        if truth == changed:
            continue
        base, donor = [
            tokenizer(example["prompt"], return_tensors="pt")
            for example in (row, target)
        ]
        source, patched = native(base, donor)
        baseline = model(**base, use_cache=False).logits[0, -1]
        a = base["input_ids"].shape[-1] - 1
        b = donor["input_ids"].shape[-1] - 1
        _, reference = pyvene(
            base,
            sources=[donor],
            unit_locations={"sources->base": ([[[b]]], [[[a]]])},
        )
        reference = reference.logits[0, -1]
        result.append(
            {
                "id": row["idx"],
                "qualified": bool(
                    baseline.argmax() == truth and source.argmax() == changed
                ),
                "patched_exact": bool(patched.argmax() == changed),
                "max_abs_logit_difference": (patched - reference).abs().max().item(),
                "top_token_agrees": bool(patched.argmax() == reference.argmax()),
            }
        )
        if len(result) == 32:
            break
    report = {"pyvene": version("pyvene"), "layer": layer, "rows": result}
    (OUT / "mib-pyvene-parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        len(result),
        sum(r["top_token_agrees"] for r in result),
        max(r["max_abs_logit_difference"] for r in result),
        sum(r["qualified"] for r in result),
        sum(r["qualified"] and r["patched_exact"] for r in result),
        flush=True,
    )


if __name__ == "__main__":
    main()
