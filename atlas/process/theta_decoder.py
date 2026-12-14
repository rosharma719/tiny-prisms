"""Use the pinned Theta decoder with gradients on its latent windows."""

from time import perf_counter

import torch
from torch import nn

from .experiment import loss
from .models import local_transitions, rollout
from .teacher_weights import ArrayMLP, MLP, pack_mlp


def functional_loss(weights, support):
    """Use the teacher's final outputs, natural transitions, and edited transitions."""
    natural = local_transitions(MLP.transition, weights, support[:, :, :, 0])
    edited = local_transitions(MLP.transition, weights, support[:, :, :, 2])
    final = rollout(MLP.transition, weights, support[:, :, 0, 0])[:, :, -1]
    return loss(natural, support[:, :, :, 1]) + loss(edited, support[:, :, :, 3]) + loss(
        final, support[:, :, -1, 1]
    )


class ThetaDecoder:
    def __init__(self, pipe, lape):
        from theta.windowing import Window, to_state_dict

        self.pipe = pipe
        self.lape = lape
        self.Window = Window
        self.untokenize = to_state_dict
        self.model = ArrayMLP().eval()
        zeros = {key: torch.zeros_like(value) for key, value in self.model.state_dict().items()}
        windows = pipe.prepare_state(zeros, lape)
        self.template = zeros
        self.positions = torch.stack([window.pos for window in windows])
        self.signals = {
            name: torch.stack([window.signals[name] for window in windows])
            for name in windows[0].signals
        }
        self.masks = [window.mask for window in windows]

    def encode(self, weights):
        self.model.set_packed(weights)
        encoded = self.pipe.encode(self.model, lape=self.lape)
        return encoded, torch.stack(encoded.latents).detach().clone()

    def decode(self, latent):
        values = self.pipe.model.decode(latent, self.positions, signals=self.signals)
        state = self.untokenize(
            [self.Window(tokens=tokens, mask=mask, pos=position) for tokens, mask, position in zip(
                values, self.masks, self.positions, strict=True
            )],
            self.template,
            self.pipe.tokenizer,
        )
        return pack_mlp(state)

    def refine(self, starting, original, objective, steps, rate):
        latent = nn.Parameter(starting.clone())
        optimizer = torch.optim.Adam([latent], lr=rate)
        with torch.no_grad():
            best = original
            lowest = objective(best).item()
        for _ in range(steps):
            optimizer.zero_grad()
            weights = self.decode(latent)
            value = objective(weights)
            if value.item() < lowest:
                best, lowest = weights.detach(), value.item()
            value.backward()
            optimizer.step()
        with torch.no_grad():
            weights = self.decode(latent)
            if objective(weights).item() < lowest:
                best = weights
        return best.detach()


def theta_population(pipe, lape, teachers, support, args):
    decoder = ThetaDecoder(pipe, lape)
    variants = {"theta": [], "theta_weight_refined": [], "theta_function_refined": [],
                "theta_direct_function_tune": []}
    for i, (teacher, observations) in enumerate(zip(teachers, support, strict=True), 1):
        print(f"Theta teacher {i}/{len(teachers)}", flush=True)
        encoded, latent = decoder.encode(teacher)
        original = pack_mlp(pipe.decode(encoded, lape=lape).state_dict)
        with torch.no_grad():
            torch.testing.assert_close(decoder.decode(latent), original, atol=1e-6, rtol=1e-5)
        variants["theta"].append(original.clone())
        variants["theta_weight_refined"].append(
            decoder.refine(latent, original, lambda weights: (weights - teacher).square().mean(),
                           args.refine_steps, args.latent_lr)
        )

        def functional(weights):
            return functional_loss(weights.unsqueeze(0), observations.unsqueeze(0))

        variants["theta_function_refined"].append(
            decoder.refine(latent, original, functional, args.refine_steps, args.latent_lr)
        )
        weights = nn.Parameter(original.clone())
        optimizer = torch.optim.Adam([weights], lr=0.03)
        for _ in range(args.refine_steps):
            optimizer.zero_grad()
            functional(weights).backward()
            optimizer.step()
        variants["theta_direct_function_tune"].append(weights.detach())
    return {name: torch.stack(weights) for name, weights in variants.items()}


def timed_theta(lape_name, teachers, support, args):
    from theta import WeightSpacePipeline

    from atlas.thetabridge.lape import THETA, THETA_REVISION, lape_for, load

    start = perf_counter()
    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    pipe.to(args.theta_device)
    pipe.model.requires_grad_(False)
    lape = lape_for(ArrayMLP(), load(lape_name))
    methods = theta_population(pipe, lape, teachers, support, args)
    return methods, {"checkpoint": THETA, "revision": THETA_REVISION,
                     "total_seconds": perf_counter() - start}
