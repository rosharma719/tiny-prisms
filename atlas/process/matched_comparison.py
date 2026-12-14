"""Compare compact encoders pretrained on exactly the same MLP teacher population."""

import torch
from torch import nn

from .experiment import fit
from .models import LATENT, rollout
from .neural_teacher import observe, timed, train_reference
from .tasks import STATES
from .teacher_weights import MLP
from .theta_decoder import functional_loss


class LocalWeightAutoencoder(nn.Module):
    """Shared per-transition weight encoder and decoder for a fixed MLP layout."""

    def __init__(self, weights):
        super().__init__()
        reference = weights.flatten(0, 1)
        self.register_buffer("mean", reference.mean(0))
        self.register_buffer("scale", reference.std(0, unbiased=False).clamp_min(0.01))
        self.encoder = nn.Sequential(nn.Linear(MLP.count, 40), nn.GELU(), nn.Linear(40, LATENT))
        self.decoder = nn.Sequential(nn.Linear(LATENT, 40), nn.GELU(), nn.Linear(40, MLP.count))

    def decode(self, latent):
        return self.decoder(latent) * self.scale + self.mean

    def encode(self, weights):
        return self.encoder((weights - self.mean) / self.scale)


def train_local(weights, args, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = LocalWeightAutoencoder(weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(args.steps):
        examples = weights[torch.randint(len(weights), (args.batch,), generator=rng)]
        expected = (examples - model.mean) / model.scale
        predicted = model.decoder(model.encode(examples))
        optimizer.zero_grad()
        (expected - predicted).square().mean().backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


def matched_methods(lab, teachers, support, args):
    rng = torch.Generator().manual_seed(args.seed + 520_000)
    programs = lab.train[torch.randperm(len(lab.train), generator=rng)[:args.population]]
    print(f"Fitting {len(programs)} shared pretraining teachers", flush=True)
    population, teacher_seconds = timed(train_reference, lab, programs, MLP, args.teacher_steps, rng)

    def episodes(generator):
        ids = torch.randint(len(population), (args.batch,), generator=generator)
        weights = population[ids]
        order = torch.rand((args.batch, len(lab.train_inputs)), generator=generator).argsort(dim=-1)
        chosen = lab.train_inputs[order[:, :args.shots + args.train_queries]]
        observations = observe(MLP, weights, STATES[chosen], generator)
        demos, query = observations.split((args.shots, args.train_queries), dim=1)
        states = torch.cat((query[:, :, :1, 0], query[:, :, :, 1]), dim=2)
        edited = query[:, :, :, 2]
        continuation = rollout(MLP.transition, weights, edited[:, :, 1], start=1)[:, :, -1].argmax(-1)
        return demos, states, edited, query[:, :, :, 3], continuation

    print("Fitting compact weight and process autoencoders on the shared population", flush=True)
    weight_ae, weight_seconds = timed(train_local, population, args, args.seed)
    compiler, process_seconds = timed(fit, lab, "causal", args, args.seed, episodes=episodes)
    with torch.no_grad():
        initial = weight_ae.encode(teachers)
        direct = weight_ae.decode(initial)
        compiled = compiler.weights(compiler.encoder(support, "causal"), 0)

    latent = nn.Parameter(initial.detach())
    optimizer = torch.optim.Adam([latent], lr=args.latent_lr)
    for _ in range(args.refine_steps):
        optimizer.zero_grad()
        functional_loss(weight_ae.decode(latent), support).backward()
        optimizer.step()
    with torch.no_grad():
        refined = weight_ae.decode(latent)
    return {
        "matched_weight_ae": direct, "matched_weight_ae_refined": refined, "matched_process": compiled,
    }, {
        "shared_programs": programs.tolist(), "shared_teacher_seconds": teacher_seconds,
        "weight_parameters": sum(value.numel() for value in weight_ae.parameters()),
        "process_parameters": sum(value.numel() for value in compiler.parameters()),
        "weight_training_seconds": weight_seconds, "process_training_seconds": process_seconds,
    }
