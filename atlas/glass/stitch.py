"""Small-to-large affine residual stitching on pinned Qwen and WikiText assets."""

import argparse
import json
from contextlib import ExitStack
from time import perf_counter

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas.iteration3.assets import MANIFEST, ROOT, verify

from .benchmark import OUT

SOURCE = ROOT / "assets/qwen-calibration"
TARGET = OUT / "upstream/qwen2.5-1.5b"
CORPUS = ROOT / "assets/wikitext/wikitext2-raw-test.parquet"


def token_blocks(tokenizer):
    text = "\n".join(pq.read_table(CORPUS, columns=["text"])["text"].to_pylist())
    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    # Fixed separated windows from the public text, before opening any model output.
    return [
        torch.tensor(ids[start : start + 128]).reshape(1, -1)
        for offset in (1024, 65536)
        for start in range(offset, offset + 2048, 128)
    ]


def load(path, device):
    return (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.float16 if device.type == "mps" else torch.float32,
        )
        .to(device)
        .eval()
    )


@torch.inference_mode()
def hidden(model, blocks, boundaries, device):
    captured = {layer: [] for layer in boundaries}

    def hook(layer):
        def capture(_module, args):
            captured[layer].append(args[0].squeeze(0).float().cpu())

        return capture

    with ExitStack() as stack:
        for layer in boundaries:
            stack.enter_context(
                model.model.layers[layer].register_forward_pre_hook(hook(layer))
            )
        for tokens in blocks:
            model.model(input_ids=tokens.to(device), use_cache=False)
    return captured


def compressed_basis(states):
    u, _, _ = torch.linalg.svd(states - states.mean(0), full_matrices=False)
    return u[:, :32]


def fit(x, y):
    mean_x, mean_y = x.mean(0), y.mean(0)
    centered = x - mean_x
    covariance = centered.T @ centered
    penalty = 0.01 * covariance.trace() / len(covariance)
    weight = torch.linalg.solve(
        covariance + penalty * torch.eye(len(covariance)), centered.T @ (y - mean_y)
    )
    return weight, mean_y - mean_x @ weight


@torch.inference_mode()
def score(model, boundary, blocks, replacements, device):
    scores = []
    for block, replacement in zip(blocks, replacements, strict=True):
        tokens = block.to(device)
        if replacement is None:
            logits = model(input_ids=tokens, use_cache=False).logits
        else:

            def patch(_module, args, replacement=replacement):
                return (replacement[None].to(args[0]), *args[1:])

            with model.model.layers[boundary].register_forward_pre_hook(patch):
                logits = model(input_ids=tokens, use_cache=False).logits
        labels = tokens[0, 1:]
        prediction = logits[0, :-1].float()
        scores.append(
            {
                "nll": F.cross_entropy(prediction, labels).item(),
                "correct": prediction.argmax(-1).eq(labels).sum().item(),
                "tokens": labels.numel(),
            }
        )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    target_tok = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    if tokenizer.get_vocab() != target_tok.get_vocab():
        raise RuntimeError("The two models require a separate token alignment")
    verify(
        TARGET / "model.safetensors",
        MANIFEST["assets"]["Qwen/Qwen2.5-1.5B"]["files"][0],
    )
    verify(CORPUS, MANIFEST["assets"]["Salesforce/wikitext"]["files"][0])
    blocks = token_blocks(tokenizer)
    source = load(SOURCE, device)
    source_layer = len(source.model.layers) // 2
    x = hidden(source, blocks, (source_layer,), device)[source_layer]
    n_fit = len(blocks) // 2
    test = blocks[n_fit:]
    native = [None] * len(test)
    report = {
        "layers": {"source": source_layer},
        "fit_tokens": 128 * n_fit,
        "scores": {"small": score(source, source_layer, test, native, device)},
    }
    del source
    if args.device == "mps":
        torch.mps.empty_cache()
    target = load(TARGET, device)
    depth = len(target.model.layers)
    target_layers = [depth * n // 6 for n in range(1, 6)]
    target_layer = depth // 2
    report["layers"]["target"] = target_layer
    candidates = hidden(target, blocks, target_layers, device)
    x_fit = torch.cat(x[:n_fit])
    subspace = compressed_basis(x_fit[::4])
    fit_by_layer = {layer: torch.cat(xs[:n_fit]) for layer, xs in candidates.items()}
    similarity = {
        layer: torch.linalg.svdvals(subspace.T @ compressed_basis(rows[::4]))
        .mean()
        .item()
        for layer, rows in fit_by_layer.items()
    }
    selected = max(similarity, key=similarity.__getitem__)
    report["layers"]["svcca_selected"] = selected
    report["calibration_svcca"] = similarity
    permutation = torch.randperm(
        len(x_fit), generator=torch.Generator().manual_seed(89422)
    )
    report["scores"]["large"] = score(target, target_layer, test, native, device)
    # Verify the measuring hook by reinstalling the target's own cached states.
    report["scores"]["identity"] = score(
        target, target_layer, test, candidates[target_layer][n_fit:], device
    )
    sites = {"": target_layer}
    if selected != target_layer:
        sites["-svcca"] = selected
    for suffix, layer in sites.items():
        y_fit = fit_by_layer[layer]
        for name, labels in (("aligned", y_fit), ("shuffled", y_fit[permutation])):
            w, bias = fit(x_fit, labels)
            report["scores"][name + suffix] = score(
                target, layer, test, [states @ w + bias for states in x[n_fit:]], device
            )
    report["seconds"] = perf_counter() - started
    (OUT / "qwen-feature-stitch.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, rows in report["scores"].items():
        print(
            name,
            sum(r["nll"] for r in rows) / len(rows),
            sum(r["correct"] for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    main()
