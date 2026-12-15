"""Transfer a donor state captured before a randomized second mapping is revealed."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from atlas.glass.mapping_oracle import Recipient, SYMBOLS, encode, lookup


def panel(rng, families, counterfactual=False, prompt_format="original"):
    donor, recipient, alternative = [], [], []
    first_targets = []
    for _ in range(families):
        first = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
        for source in range(len(SYMBOLS)):
            order = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
            listing = ", ".join(f"{SYMBOLS[j]} -> {SYMBOLS[first[j]]}" for j in order)
            middle = first[source]
            prompt = f"F: {listing}. Apply F to {SYMBOLS[source]}. Result:"
            if prompt_format == "calibrated":
                prompt = lookup(first, order, SYMBOLS[source])
            donor.append((prompt, middle, None, None))
            first_targets.append(middle)
            second = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
            choices = [second, second[1:] + second[:1]] if counterfactual else [second]
            for index, mapping in enumerate(choices):
                table = ", ".join(f"{SYMBOLS[j]} -> {SYMBOLS[mapping[j]]}" for j in order)
                item = (f"Apply hidden F to {SYMBOLS[source]}, then G. G: {table}. Result:",
                        mapping[middle], f"Apply G to {{}}. G: {table}. Result:", None)
                if prompt_format == "calibrated":
                    item = (lookup(mapping, order, f"F({SYMBOLS[source]}) from the hidden dictionary"),
                            mapping[middle], lookup(mapping, order, "{}"), None)
                (recipient if index == 0 else alternative).append(item)
    return donor, recipient, alternative, first_targets


@torch.no_grad()
def capture(model, batch, layer):
    ids, mask, target = batch
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    captured = []

    def save(_layer, _inputs, value):
        captured.append(value[:, -1].float())

    handle = model.model.model.layers[layer].register_forward_hook(save)
    scores = []
    try:
        for i in range(0, len(ids), 16):
            out = model.model(input_ids=ids[i:i + 16], attention_mask=mask[i:i + 16],
                              position_ids=positions[i:i + 16], use_cache=False, logits_to_keep=1)
            scores.append(out.logits[:, -1, model.choices].float())
    finally:
        handle.remove()
    logits = torch.cat(scores)
    predictions = logits.argmax(-1)
    return torch.cat(captured), predictions, int((predictions == target).sum())


def fit(recipient, latent, batch, arm, args, seed, intermediate):
    torch.manual_seed(seed)
    device = recipient.device
    width = recipient.emb.embedding_dim
    adapter = nn.Sequential(nn.LayerNorm(latent.shape[-1]), nn.Linear(latent.shape[-1], 48),
                            nn.GELU(), nn.Linear(48, 4 * width)).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.001)
    generator = torch.Generator(device=device).manual_seed(seed)
    start = perf_counter()
    for _ in range(args.steps):
        ids = torch.randint(len(latent), (8,), generator=generator, device=device)
        chosen = (ids + 1) % len(latent) if arm == "shuffled" else ids
        features = torch.zeros_like(latent[ids]) if arm == "answer" else latent[chosen]
        mini = tuple(x[ids] for x in batch)
        code = adapter(features).unflatten(1, (4, width))
        logits = recipient.logits(mini, code)
        loss = F.cross_entropy(logits, mini[2])
        if arm == "activation_distill":
            distillation = tuple(x[ids] for x in intermediate)
            loss += F.cross_entropy(recipient.logits(distillation, code), distillation[2])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return adapter, perf_counter() - start


@torch.no_grad()
def evaluate(recipient, adapter, latent, first, second):
    width = recipient.emb.embedding_dim
    result = {}
    predictions = []
    for name, batch in (("original", first), ("counterfactual", second)):
        guesses = []
        for begin in range(0, len(latent), 16):
            sl = slice(begin, begin + 16)
            inputs = tuple(x[sl] for x in batch)
            code = adapter(latent[sl]).unflatten(1, (4, width)) if adapter is not None else None
            guesses.append(recipient.logits(inputs, code).argmax(-1))
        guesses = torch.cat(guesses)
        predictions.append(guesses)
        result[name] = {"correct": int((guesses == batch[2]).sum()), "items": len(guesses)}
    result["both_correct"] = int(((predictions[0] == first[2]) & (predictions[1] == second[2])).sum())
    return result


def run(args):
    donor = Recipient(args.donor, args.device, args.offline)
    recipient = Recipient(args.recipient, args.device, args.offline)
    layer = args.layer if args.layer >= 0 else len(donor.model.model.layers) // 2
    report = {"donor": args.donor, "recipient": args.recipient, "donor_layer": layer,
              "steps": args.steps, "prompt_format": args.prompt_format, "seeds": {}}
    for seed in args.seeds:
        training = panel(Random(seed), args.train_families, prompt_format=args.prompt_format)
        test = panel(Random(seed + 10000), args.test_families, counterfactual=True, prompt_format=args.prompt_format)
        train_batch = encode(recipient.tokenizer, training[1], args.device)
        first, second = [encode(recipient.tokenizer, test[i], args.device) for i in (1, 2)]
        training_states, train_guess, train_right = capture(
            donor, encode(donor.tokenizer, training[0], args.device), layer
        )
        test_states, test_guess, test_right = capture(donor, encode(donor.tokenizer, test[0], args.device), layer)
        intermediate = encode(
            recipient.tokenizer,
            [("The transmitted first result is:", answer, None, None) for answer in train_guess.tolist()],
            args.device,
        )

        def text_queries(symbols):
            return [
                encode(recipient.tokenizer,
                       [(row[0], row[1], row[2].replace("{}", SYMBOLS[symbol]), None)
                        for row, symbol in zip(test[i], symbols, strict=True)],
                       args.device, textual=True)
                for i in (1, 2)
            ]

        result = {
            "donor_train": [train_right, len(training_states)],
            "donor_test": [test_right, len(test_states)],
            "recipient_only": evaluate(recipient, None, test_states, first, second),
            "text_intermediate": evaluate(recipient, None, test_states, *text_queries(test_guess.tolist())),
            "oracle_text_intermediate": evaluate(recipient, None, test_states, *text_queries(test[3])),
        }
        report["seeds"][seed] = result
        for arm in ("answer", "shuffled", "activation_distill", "donor"):
            adapter, seconds = fit(recipient, training_states, train_batch, arm, args, seed, intermediate)
            features = {"answer": torch.zeros_like(test_states), "shuffled": test_states.roll(-1, 0),
                        "activation_distill": test_states, "donor": test_states}[arm]
            result[arm] = {**evaluate(recipient, adapter, features, first, second),
                           "seconds": seconds, "adapter_parameters": sum(p.numel() for p in adapter.parameters())}
            if arm == "donor":
                result["donor_wrong_state"] = evaluate(recipient, adapter, test_states.roll(-1, 0), first, second)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.out.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2) + "\n")
            temp.replace(args.out)
            snapshot = args.out.with_name(f"{args.out.stem}-{seed}-{arm}.pt")
            torch.save({key: value.cpu() for key, value in adapter.state_dict().items()}, snapshot)
            print(seed, arm, result[arm]["both_correct"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--recipient", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--train-families", type=int, default=48)
    parser.add_argument("--test-families", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[6101, 6102, 6103])
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--prompt-format", choices=("original", "calibrated"), default="original")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
