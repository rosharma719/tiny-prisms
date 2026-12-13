"""Stress real mdlARC tensors with released Theta residuals and matched noise."""

import argparse
import json
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from theta import WeightSpacePipeline
from theta.lape import layer_string
from theta.pipeline_weight_space import EncodedModel

from .assets import ROOT
from .donor_transfer import iter_scores
from .donors import load_mdlarc, load_mdlarc_checkpoint
from .reconstruct import LAPE_PATH
from .transfer_data import OUT, write_json

KEYS = ("blocks.2.attention.target_demo_gate.weight", "lm_head.weight")
SCALES = (.25, .5, 1, 2, 4)


def summarize(rows, baseline):
    exact, nll, kl, state = [], [], [], []
    for key, row in rows.items():
        ref = baseline[key]
        exact.append(row["exact"])
        nll.append(row["nll"])
        old = ref["output_logits"].log_softmax(-1)
        new = row["output_logits"].log_softmax(-1)
        kl.append((old.exp() * (old-new)).sum(-1).mean())
        state.append((row["states"]-ref["states"]).norm(dim=-1) / ref["states"].norm(dim=-1).clamp_min(1e-12))
    return dict(exact=sum(exact), total=len(exact), mean_nll=sum(nll)/len(nll),
                mean_token_kl=torch.stack(kl).mean().item(),
                mean_state_relative_distance_by_loop=torch.stack(state).mean(dim=0).tolist())


@torch.no_grad()
def run(device):
    started = perf_counter()
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
    pipe = WeightSpacePipeline.from_pretrained(ROOT / "assets/theta", local_files_only=True)
    descriptions = load_file(LAPE_PATH)
    candidates = json.loads((OUT / "arc-mini-screened.json").read_text())
    family_order = list(dict.fromkeys(x["family"] for x in candidates.values()))
    calibration = {key: value for key, value in candidates.items()
                   if value["family"] in family_order[:8] and key.endswith("-04")}
    holdout = {key: value for key, value in candidates.items()
               if value["family"] in family_order[8:24] and key.endswith("-05")}

    def evaluate(data):
        return dict(iter_scores(model, data, 6, device, True))

    clean_eval = evaluate(holdout)
    clean_fit = evaluate(calibration)
    output = dict(baseline=summarize(clean_eval, clean_eval), interventions={}, search={},
                  fit_ids=list(calibration), evaluation_ids=list(holdout))
    generator = torch.Generator().manual_seed(41805)
    for key in KEYS:
        parameter = model.get_parameter(key)
        original = parameter.detach().cpu().clone()
        source = torch.nn.Linear(original.size(1), original.size(0), bias=False)
        source.weight.copy_(original.float())
        lape = {"weight": descriptions[layer_string(key, tuple(original.shape))]}
        encoded = pipe.encode(source, lape=lape, batch_size=4)

        def decode(latents):
            obj = EncodedModel(latents=latents, state_dict=encoded.state_dict)
            return pipe.decode(obj, lape=lape, batch_size=4).state_dict["weight"].float()

        rebuilt = decode(encoded.latents)
        residual = rebuilt - original.float()
        magnitude = residual.norm()
        noise = torch.randn(original.shape, generator=generator)
        noise = F.normalize(noise.flatten(), dim=0).reshape_as(noise) * magnitude
        options = []
        try:
            for name, direction in (("theta", residual), ("matched_noise", noise)):
                for scale in SCALES:
                    parameter.copy_(original.float() + scale * direction)
                    row = summarize(evaluate(holdout), clean_eval)
                    row.update(kind=name, scale=scale, relative_error=float(scale*magnitude/original.float().norm()))
                    options.append(row)
                    print(key, name, scale, row["exact"], row["mean_nll"], flush=True)
            output["interventions"][key] = options
            if key == "lm_head.weight":
                # Derivative-free search of local latent directions with common candidate budgets.
                z = [t.detach().cpu() for t in encoded.latents]
                fit = []
                weights = []
                for i, scale in enumerate((0, .04, -.04, .12, -.12)):
                    if i % 2:
                        directions = [F.normalize(torch.randn(t.shape, generator=generator).flatten(), dim=0).reshape_as(t)
                                      for t in z]
                    candidate = z if i == 0 else [t + scale * direction * t.norm()
                                                  for t, direction in zip(z, directions, strict=True)]
                    weight = rebuilt if i == 0 else decode(candidate)
                    parameter.copy_(weight)
                    fit.append(dict(candidate=i, relative_error=float((weight-original.float()).norm()/original.float().norm()),
                                    calibration=summarize(evaluate(calibration), clean_fit)))
                    weights.append(weight)
                choices = dict(initial=0, functional=min(range(len(fit)), key=lambda i: fit[i]["calibration"]["mean_nll"]),
                               weight=min(range(len(fit)), key=lambda i: fit[i]["relative_error"]))
                assessment = {}
                for name, index in choices.items():
                    parameter.copy_(weights[index])
                    assessment[name] = summarize(evaluate(holdout), clean_eval)
                output["search"] = dict(fit=fit, choices=choices, evaluation=assessment)
        finally:
            parameter.copy_(original)
        output["seconds"] = perf_counter()-started
        write_json("theta-sensitivity.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(torch.device(args.device))


if __name__ == "__main__":
    main()
