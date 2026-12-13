"""Localize weight-dependent contributions to the panel alignment's donor state."""

import argparse
from collections import Counter
from contextlib import ExitStack
from time import perf_counter

import torch
from torch.nn import functional as F

from atlas.iteration3.donor_transfer import pack
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration4.factorial import cached_choices
from atlas.iteration5 import OUT as ITERATION_5
from atlas.iteration5.factorial import KEY

from . import save
from .align import LOOP, capture, split


def modules(model):
    sites = {}
    for index in range(model.config.loop_start_layer, model.config.loop_end_layer):
        block = model.blocks[index]
        sites[f"blocks.{index}.attention.out_proj"] = block.attention.out_proj
        sites[f"blocks.{index}.ff.fc_out"] = block.ff.fc_out
    return sites


@torch.inference_mode()
def intervene_donor(model, donor, positions, arms, sites, device):
    from common import encode_context

    args, separators, ends = pack([donor] * len(arms), device)
    end = separators[0] + 1
    assert end == positions["joint"].stop
    _, sep = encode_context([], {"input": donor["test"][0]["input"]})
    assert positions["demos"].stop == end - sep
    traced = []

    def modify(changes):
        count = 0

        def hook(_module, _inputs, hidden):
            nonlocal count
            count += 1
            if count != LOOP:
                return None
            result = hidden.clone()
            for row, mode, basis, strength in changes:
                output = hidden[row, positions["joint"]]
                if mode == "scalar":
                    result[row, positions["joint"]] = output * (1 - strength)
                else:
                    activation = output.float()
                    result[row, positions["joint"]] = (
                        activation - strength * ((activation @ basis) @ basis.T)
                    ).to(output.dtype)
            return result

        return hook

    requested = {}
    for index, (_, (site, mode, basis, strength)) in enumerate(arms.items()):
        if site is not None:
            requested.setdefault(site, []).append((index, mode, basis, strength))
    with ExitStack() as stack:
        for site, changes in requested.items():
            stack.enter_context(sites[site].register_forward_hook(modify(changes)))
        block = model.blocks[model.config.loop_end_layer - 1]
        stack.enter_context(
            block.register_forward_hook(
                lambda _module, _args, hidden: traced.append(
                    hidden[:, positions["joint"]].cpu()
                )
            )
        )
        logits = model(**args)["logits"]
    if len(traced) != 6:
        raise ValueError("Expected six recurrent module executions")
    states = traced[LOOP - 1]
    factual = {}
    for i, label in enumerate(arms):
        target = args["input_ids"][i, separators[i] + 1 : ends[i]].long()
        scores = logits[i, separators[i] : ends[i] - 1].float()
        factual[label] = {
            "exact": bool(scores.argmax(-1).eq(target).all()),
            "nll": F.cross_entropy(scores, target).item(),
        }
    return states, factual


@torch.inference_mode()
def evaluate_cases(model, rows, arms, sites, basis, random, device):
    results = []
    for seed, _, scenes, pairs, base, _, positions in rows:
        donor, answers, _ = pairs[KEY]
        states, factual = intervene_donor(model, donor, positions, arms, sites, device)
        original = base[LOOP - 1, positions["joint"]].float()

        def project(delta, space):
            return (delta @ space) @ space.T

        treatments = {}
        magnitude = {}
        clean = states[0].float()
        for index, label in enumerate(arms):
            update = project(states[index].float() - original, basis)
            treatments[label] = {LOOP: ("joint", original + update)}
            magnitude[label] = float(
                project(states[index].float() - clean, basis).square().mean().sqrt()
            )
        erased = project(original, basis)
        random_erase = project(original, random)
        random_erase *= erased.norm(dim=-1, keepdim=True) / random_erase.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        treatments["natural"] = {}
        treatments["erase_alignment"] = {LOOP: ("joint", original - erased)}
        treatments["erase_random"] = {LOOP: ("joint", original - random_erase)}
        outcomes = cached_choices(
            model, scenes["original"], answers, treatments, positions, device
        )
        results.append(
            {
                "seed": seed,
                "donor_factual": factual,
                "alignment_change_rms": magnitude,
                "outcomes": outcomes,
            }
        )
    return results


def summarize(rows):
    summary = {}
    for arm in rows[0]["outcomes"]:
        labels = Counter(
            r["outcomes"][arm]["matches"][0]
            if r["outcomes"][arm]["matches"]
            else "off_target"
            for r in rows
        )
        factual = [
            r["donor_factual"][arm]["exact"] for r in rows if arm in r["donor_factual"]
        ]
        summary[arm] = {
            "outcomes": dict(labels),
            "donor_exact": sum(factual) if factual else None,
            "donor_n": len(factual),
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--screen", type=int, default=8)
    p.add_argument("--test", type=int, default=12)
    args = p.parse_args()
    torch.set_num_threads(3)
    start = perf_counter()
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    state = torch.load(
        ITERATION_5 / "das-selected.pt", map_location="cpu", weights_only=True
    )
    from .align import lowrank

    layer = lowrank(int(state["embed_dim"]), 128)
    layer.load_state_dict(state)
    with torch.no_grad():
        basis = layer.rotate_layer.weight.detach().clone()
    generator = torch.Generator().manual_seed(489451)
    random = torch.linalg.qr(torch.randn(basis.shape, generator=generator))[0]
    sites = modules(model)
    arms = {
        "clean": (None, "none", None, 0.0),
        **{name: (name, "scalar", None, 0.50) for name in sites},
    }
    screen, _ = split(model, "panel", 990000, args.screen, device)
    result = {
        "sites": list(sites),
        "screen": evaluate_cases(
            model, capture(model, screen, device), arms, sites, basis, random, device
        ),
    }
    result["screen_summary"] = discovery = summarize(result["screen"])
    clean = discovery["clean"]["outcomes"].get("alternate", 0)
    factual = discovery["clean"]["donor_exact"]
    nominees = sorted(
        sites,
        key=lambda name: (
            clean
            - discovery[name]["outcomes"].get("alternate", 0)
            - (factual - discovery[name]["donor_exact"]),
            sum(row["alignment_change_rms"][name] for row in result["screen"]),
        ),
        reverse=True,
    )[:2]
    result["nominated"] = nominees
    save("localize", result)
    print("localization nominations", nominees, flush=True)

    tested, _ = split(model, "panel", 991000, args.test, device)
    arms = {"clean": (None, "none", None, 0.0)}
    sizes = {}
    for name in nominees:
        weight = sites[name].weight.detach().float().cpu()
        # Scaling a projected output is a row-space edit to the linear map and its bias.
        bias = sites[name].bias
        if bias is not None:
            weight = torch.cat(
                (weight, bias.detach().float().cpu().unsqueeze(1)), dim=1
            )
        targeted = (basis.T @ weight).norm().item()
        incidental = (random.T @ weight).norm().item()
        strength = min(1.0, incidental / targeted)
        sizes[name] = {
            "target_strength": strength,
            "random_strength": strength * targeted / incidental,
            "relative_weight_change": strength * targeted / weight.norm().item(),
        }
        arms[f"{name}-scalar"] = (name, "scalar", None, 0.50)
        arms[f"{name}-targeted"] = (name, "basis", basis.to(device), strength)
        arms[f"{name}-random"] = (
            name,
            "basis",
            random.to(device),
            sizes[name]["random_strength"],
        )
    result["projected_weight_scale"] = sizes
    result["test"] = evaluate_cases(
        model, capture(model, tested, device), arms, sites, basis, random, device
    )
    result["test_summary"] = summarize(result["test"])
    result["seconds"] = perf_counter() - start
    save("localize", result)


if __name__ == "__main__":
    main()
