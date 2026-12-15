"""Measure a frozen Qwen recipient's soft-prefix ceiling on randomized mappings."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from huggingface_hub import snapshot_download
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SYMBOLS = tuple("ABCDEFGH")
LOOKUP_EXAMPLE = '{"Q": "X", "R": "S"}\nKey: R\nValue: S\n\n'
REVISIONS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}


def lookup(mapping, ordered, source):
    table = json.dumps({SYMBOLS[j]: SYMBOLS[mapping[j]] for j in ordered})
    return f"{LOOKUP_EXAMPLE}{table}\nKey: {source}\nValue:"


def items(rng, mapping, count, composition, prompt_format):
    rows = []
    for index in range(count):
        source = index % len(SYMBOLS)
        target = mapping[source]
        ordered = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
        if composition:
            second = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
            table = ", ".join(f"{SYMBOLS[j]} -> {SYMBOLS[second[j]]}" for j in ordered)
            prompt = f"Apply hidden map F to {SYMBOLS[source]}, then apply G. G: {table}. Result:"
            text_intermediate = f"Apply G to {SYMBOLS[target]}. G: {table}. Result:"
            if prompt_format == "calibrated":
                prompt = lookup(second, ordered, f"F({SYMBOLS[source]}) from the hidden dictionary")
                text_intermediate = lookup(second, ordered, SYMBOLS[target])
            rows.append((prompt, second[target], text_intermediate, second))
        else:
            context = ", ".join(SYMBOLS[j] for j in ordered)
            prompt = f"Symbols: {context}. Apply hidden map F to {SYMBOLS[source]}. Result:"
            if prompt_format == "calibrated":
                prompt = f"{LOOKUP_EXAMPLE}Hidden dictionary F over {context}.\nKey: {SYMBOLS[source]}\nValue:"
            rows.append((prompt, target, None, None))
    return rows


def encode(tokenizer, rows, device, textual=False):
    prompts = [row[2 if textual else 0] for row in rows]
    batch = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    return batch.input_ids.to(device), batch.attention_mask.to(device), torch.tensor(
        [row[1] for row in rows], device=device
    )


class Recipient:
    def __init__(self, checkpoint, device, offline):
        source = checkpoint
        if offline and not Path(checkpoint).is_dir():
            source = snapshot_download(checkpoint, revision=REVISIONS.get(checkpoint), local_files_only=True)
        revision = REVISIONS.get(checkpoint) if source == checkpoint else None
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, local_files_only=offline)
        self.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            source, revision=revision, dtype=dtype, local_files_only=offline
        ).eval().requires_grad_(False).to(device)
        self.emb = self.model.get_input_embeddings()
        tokens = [self.tokenizer.encode(" " + symbol, add_special_tokens=False) for symbol in SYMBOLS]
        if any(len(x) != 1 for x in tokens) or len({x[0] for x in tokens}) != len(SYMBOLS):
            raise ValueError("each answer symbol must have a distinct single token")
        self.choices = torch.tensor([x[0] for x in tokens], device=device)
        self.device = device

    def logits(self, batch, code=None, interface="prefix"):
        ids, mask, _ = batch
        x = self.emb(ids)
        if code is not None:
            code = code.to(x.dtype)
            if code.ndim == 2:
                code = code.unsqueeze(0).expand(len(ids), -1, -1)
            if interface == "prefix":
                x = torch.cat((code, x), dim=1)
                mask = torch.cat((mask.new_ones((len(ids), code.shape[1])), mask), dim=1)
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        with ExitStack() as stack:
            if code is not None and interface != "prefix":
                layers = self.model.model.layers
                midpoint = len(layers) // 2
                if interface == "residual":
                    def inject(_module, _args, value):
                        return torch.cat((value[:, :-1], value[:, -1:] + code), dim=1)
                    stack.enter_context(layers[midpoint].register_forward_hook(inject))
                elif interface == "memory":
                    def read_memory(_module, _args, value):
                        query = F.normalize(value.float(), dim=-1).to(value.dtype)
                        key = F.normalize(code.float(), dim=-1).to(value.dtype)
                        attention = F.scaled_dot_product_attention(query, key, code, scale=8.0)
                        return value + attention
                    for index in range(midpoint, len(layers), 4):
                        stack.enter_context(layers[index].register_forward_hook(read_memory))
                elif interface == "rank":
                    projection = layers[midpoint].self_attn.o_proj
                    def update(_module, args, value):
                        down, up = code.split((projection.in_features, projection.out_features), dim=2)
                        delta = (args[0] @ down.transpose(1, 2)) @ up
                        return value + delta / down.shape[1] ** 0.5
                    stack.enter_context(projection.register_forward_hook(update))
                else:
                    raise ValueError(f"unknown interface {interface}")
            output = self.model(inputs_embeds=x, attention_mask=mask, position_ids=positions,
                                use_cache=False, logits_to_keep=1)
        return output.logits[:, -1, self.choices].float()

    @torch.no_grad()
    def evaluate(self, batch, code=None, interface="prefix"):
        logits = self.logits(batch, code, interface)
        prediction = logits.argmax(1)
        return {
            "correct": int((prediction == batch[2]).sum()),
            "items": len(prediction),
            "cross_entropy": float(F.cross_entropy(logits, batch[2])),
            "predictions": prediction.tolist(),
        }

    def fit(self, batch, size, steps, seed, interface="prefix"):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        scale = float(self.emb.weight[:4096].float().std())
        width = self.emb.embedding_dim
        if interface == "rank":
            layers = self.model.model.layers
            projection = layers[len(layers) // 2].self_attn.o_proj
            width = projection.in_features + projection.out_features
        shape = (size, width)
        code = torch.nn.Parameter(torch.randn(shape, generator=generator, device=self.device) * scale)
        optimizer = torch.optim.AdamW([code], lr=scale * 0.5, weight_decay=0.0)
        initial = code.detach().clone()
        for _ in range(steps):
            picks = torch.randperm(len(batch[0]), generator=generator, device=self.device)[:8]
            mini = tuple(x[picks] for x in batch)
            loss = F.cross_entropy(self.logits(mini, code, interface), mini[2])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return code.detach(), initial


def run(args):
    recipient = Recipient(args.model, args.device, args.offline)
    report = {"model": args.model, "settings": {"steps": args.steps, "device": args.device,
                                                "prompt_format": args.prompt_format}, "seeds": {}}
    for seed in args.seeds:
        rng = Random(seed)
        mapping = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
        wrong = mapping[1:] + mapping[:1]
        support = encode(recipient.tokenizer, items(Random(seed + 10), mapping, 32, False, args.prompt_format), args.device)
        wrong_support = encode(recipient.tokenizer, items(Random(seed + 10), wrong, 32, False, args.prompt_format), args.device)
        query_rows = items(Random(seed + 20), mapping, 32, False, args.prompt_format)
        composition_rows = items(Random(seed + 30), mapping, 32, True, args.prompt_format)
        query = encode(recipient.tokenizer, query_rows, args.device)
        composed = encode(recipient.tokenizer, composition_rows, args.device)
        textual = encode(recipient.tokenizer, composition_rows, args.device, textual=True)
        result = {
            "mapping": mapping,
            "no_code": recipient.evaluate(query),
            "composition_no_code": recipient.evaluate(composed),
            "composition_text_intermediate": recipient.evaluate(textual),
            "prefixes": {},
        }
        report["seeds"][seed] = result
        configs = [("prefix", size) for size in args.prefixes]
        if args.extra_interfaces:
            configs = [("residual", 1), ("memory", 16), ("memory", 64), ("rank", 4), ("rank", 16)]
        for interface, size in configs:
            start = perf_counter()
            code, random = recipient.fit(support, size, args.steps, seed, interface)
            wrong_code, _ = recipient.fit(wrong_support, size, args.steps, seed, interface)
            label = str(size) if interface == "prefix" else f"{interface}-{size}"
            result["prefixes"][label] = {
                "support": recipient.evaluate(support, code, interface),
                "query": recipient.evaluate(query, code, interface),
                "wrong_code": recipient.evaluate(query, wrong_code, interface),
                "random_code": recipient.evaluate(query, random, interface),
                "composition": recipient.evaluate(composed, code, interface),
                "composition_wrong_code": recipient.evaluate(composed, wrong_code, interface),
                "composition_random_code": recipient.evaluate(composed, random, interface),
                "seconds": perf_counter() - start,
                "trainable_parameters_per_code": code.numel(),
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.out.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(args.out)
            torch.save(code.cpu(), args.out.with_name(f"{args.out.stem}-code-seed{seed}-{label}.pt"))
            print(seed, label, result["prefixes"][label]["query"]["correct"],
                  result["prefixes"][label]["composition"]["correct"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[6101, 6102, 6103])
    parser.add_argument("--prefixes", nargs="+", type=int, default=[4, 16, 64])
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--prompt-format", choices=("original", "calibrated"), default="original")
    parser.add_argument("--extra-interfaces", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
