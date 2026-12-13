"""Evaluate language-native induction with procedural and algebraic generators."""

import argparse
import json
import sys
from random import Random
from time import perf_counter

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas.iteration3.assets import ROOT
from atlas.iteration3.recipient import (
    Example,
    encode,
    evaluate,
    model_batch,
    references,
)

OUT = ROOT / "language-native"
TRAIN = ("identity", "reverse", "sort", "unique")
HOLDOUT = ("repeat", "wrap", "rotate", "drop")
WORDS = (
    "dax",
    "wug",
    "fep",
    "lug",
    "zup",
    "mip",
    "kiv",
    "tav",
    "nif",
    "bim",
    "zal",
    "vot",
)
SYMBOLS = "ABCDEFGH"


def get_rules():
    upstream = ROOT / "upstream"
    for source in ("procedural-pretraining", "mlc"):
        sys.path.insert(0, str(upstream / source))
    from interpret_grammar import str_to_grammar
    from procedural_data.identity import IdentityDataset
    from procedural_data.reverse import ReverseDataset
    from procedural_data.set import SetDataset
    from procedural_data.sort import SortDataset

    procedural = {
        "identity": (IdentityDataset, list),
        "reverse": (ReverseDataset, lambda x: x[::-1]),
        "sort": (SortDataset, sorted),
        "unique": (SetDataset, lambda x: list(dict.fromkeys(x))),
    }
    banks, rules = {}, {}
    for idx, (name, (cls, rule)) in enumerate(procedural.items()):
        dataset = cls(seq_len=4, vocab_size=5, num_samples=128, seed=401 + 1000 * idx)
        inputs = []
        for i in range(len(dataset)):
            item = dataset[i]
            seq = item["input_ids"].tolist()
            boundary = seq.index(dataset.separator_token)
            left, right = (
                seq[:boundary],
                [x for x in seq[boundary + 1 :] if x != dataset.pad_token],
            )
            if rule(left) != right:
                raise ValueError(
                    f"Local kernel disagrees with Procedural Pretraining for {name}"
                )
            inputs.append(left)
        banks[name], rules[name] = inputs, rule

    output_symbols = SYMBOLS[:4]
    grammar_prims = "\n".join(f"{symbol} -> {symbol}" for symbol in output_symbols)
    for name, rhs in (("repeat", "[x1] [x1]"), ("wrap", "A [x1] A")):
        grammar = str_to_grammar(
            f"x1 go -> {rhs}\n{grammar_prims}", list(output_symbols)
        )

        def apply(sequence, grammar=grammar):
            result = grammar.apply(
                " ".join([output_symbols[i - 1] for i in sequence] + ["go"])
            )
            return [output_symbols.index(x) + 1 for x in result.split()]

        rules[name] = apply
    rules.update(rotate=lambda x: x[1:] + x[:1], drop=lambda x: x[1:])
    return banks, rules


def episode(rng, family, pair, shots, compose, banks, rules):
    words = rng.sample(WORDS, 6)
    atoms = {i: words[i - 1] for i in range(1, 5)}
    operators = dict(zip((family, pair), words[4:], strict=True))
    labels = dict(zip(range(1, 5), rng.sample(SYMBOLS, 4), strict=True))
    raw = [rng.randint(1, 4) for _ in range(5 if compose else 4)]
    demo_rngs = {op: Random(rng.getrandbits(64)) for op in (family, pair)}

    def text(sequence, dictionary):
        return " ".join(dictionary[x] for x in sequence)

    lines = ["Infer the code from the examples. End your answer with ;"]
    lines.extend(f"{atoms[k]} => {labels[k]};" for k in atoms)
    for first in (family, pair):
        drawn = set()
        limit = 0
        while len(drawn) < shots:
            bank = banks.get(first)
            local = demo_rngs[first]
            demo = (
                local.choice(bank) if bank else [local.randint(1, 4) for _ in range(4)]
            )
            seq = tuple(demo)
            limit += 1
            if seq in drawn or seq == tuple(raw) or len(set(seq)) < 2:
                if limit > 300:
                    raise ValueError("Could not sample distinct demonstrations")
                continue
            drawn.add(seq)
            answer = rules[first](list(seq))
            lines.append(
                f"{text(seq, atoms)} {operators[first]} => {text(answer, labels)};"
            )
    order = (family, pair) if compose else (family,)
    answer = raw
    for op in order:
        answer = rules[op](answer)
    if not answer:
        raise ValueError("Blank answer")
    lines.append(f"{text(raw, atoms)} {' '.join(operators[op] for op in order)} =>\n")
    return "\n".join(lines), text(answer, labels) + ";"


def dataset(tokenizer, families, count, seed, domain, banks, rules, shots_values):
    samples = []
    for index, family in enumerate(families):
        for k in range(count):
            for shots in shots_values:
                rng = Random(seed + index * 10_000 + k)
                second = rng.choice([r for r in families if r != family])
                compose = k % 2 == 1
                prompt, answer = episode(
                    rng, family, second, shots, compose, banks, rules
                )
                samples.append(
                    Example(
                        f"{family}-{k}",
                        family,
                        domain,
                        shots,
                        encode(tokenizer, prompt),
                        encode(tokenizer, answer),
                    )
                )
    return samples


def reasoning_gym(tokenizer):
    path = ROOT / "upstream/reasoning-gym"
    sys.path.insert(0, str(path))
    from reasoning_gym.algorithmic.word_sequence_reversal import (
        WordSequenceReversalConfig,
        WordSequenceReversalDataset,
    )

    source = WordSequenceReversalDataset(
        WordSequenceReversalConfig(seed=919551, size=8, min_words=3, max_words=4)
    )
    rows = []
    for i in range(len(source)):
        item = source[i]
        prompt = item["question"] + "\nEnd the answer with ;\nAnswer:\n"
        rows.append(
            Example(
                str(i),
                "gym-reversal",
                "gym-format",
                0,
                encode(tokenizer, prompt),
                encode(tokenizer, item["answer"] + ";"),
            )
        )
    return rows


@torch.inference_mode()
def generate(model, tokenizer, data, device):
    stop = encode(tokenizer, ";")
    output = []
    for lo in range(0, len(data), 8):
        batch = data[lo : lo + 8]
        padded = pad_sequence(
            [torch.tensor(x.prompt) for x in batch],
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
            padding_side="left",
        ).to(device)
        lengths = torch.tensor([len(x.prompt) for x in batch], device=device)
        mask = (
            torch.arange(padded.shape[1], device=device)[None]
            >= padded.shape[1] - lengths[:, None]
        )
        result = model.generate(
            input_ids=padded,
            attention_mask=mask,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, *stop]
            if len(stop) == 1
            else tokenizer.eos_token_id,
        )
        texts = tokenizer.batch_decode(
            result[:, padded.shape[1] :], skip_special_tokens=True
        )
        for x, predicted in zip(batch, texts, strict=True):
            reference = tokenizer.decode(x.answer, skip_special_tokens=True)
            candidate, sep, _ = predicted.partition(";")
            gold = reference.split(";", 1)[0]
            norm = lambda s: " ".join(s.strip().split())
            output.append(
                {
                    "key": x.key,
                    "family": x.family,
                    "domain": x.domain,
                    "shots": x.shots,
                    "exact": bool(sep and norm(candidate) == norm(gold)),
                    "prediction": predicted,
                }
            )
    return output


def report(base, model, tokenizer, tests, device):
    rows = evaluate(base, tests, device, tokenizer.pad_token_id, None)
    probes = [
        x
        for x in tests
        if x.shots == 4
        and x.domain in ("heldout-rule", "familiar-rule")
        and int(x.key.rsplit("-", 1)[1]) < 2
    ]
    greedy = generate(model, tokenizer, probes, device)
    summary = {}
    for domain in sorted({x["domain"] for x in rows}):
        ss = [x for x in rows if x["domain"] == domain]
        summary[domain] = {
            shot: {
                "exact": sum(r["exact"] for r in ss if r["shots"] == shot),
                "total": sum(r["shots"] == shot for r in ss),
            }
            for shot in sorted({x["shots"] for x in ss})
        }
    return {"rows": rows, "greedy": greedy, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["smollm2", "qwen-calibration"], default="smollm2"
    )
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--updates", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(850602)
    device = torch.device(args.device)
    started = perf_counter()
    path = ROOT / "assets" / args.model
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    banks, rules = get_rules()
    fit = dataset(tokenizer, TRAIN, 24, 850601, "adapt", banks, rules, (3,))
    fit.extend(dataset(tokenizer, TRAIN, 8, 850603, "adapt", banks, rules, (1,)))
    n = 8 if args.model == "smollm2" else 4
    tests = dataset(
        tokenizer, TRAIN, n, 850604, "familiar-rule", banks, rules, (1, 2, 4)
    )
    tests += dataset(
        tokenizer, HOLDOUT, n, 850605, "heldout-rule", banks, rules, (1, 2, 4)
    )
    adapt_cases = json.loads((ROOT / "transfer/adaptation.json").read_text())
    tests += [x for x in references(tokenizer, adapt_cases) if x.domain == "mlc"]
    tests += reasoning_gym(tokenizer)
    base = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    frozen = report(base, base, tokenizer, tests, device)
    OUT.mkdir(exist_ok=True)
    file = OUT / f"induction-{args.model}.json"
    ledger = {
        "frozen": frozen,
        "model": args.model,
        "device": args.device,
        "train_families": TRAIN,
        "heldout_families": HOLDOUT,
    }
    file.write_text(json.dumps(ledger, indent=2) + "\n")
    print("frozen", frozen["summary"], flush=True)
    if args.updates == 0:
        return
    model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0,
            target_modules=["q_proj", "v_proj", "o_proj"],
        ),
    )
    base = model.get_base_model()
    params = [p for p in base.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0)
    losses = []
    tokens = 0
    order = Random(850606)
    for i in range(args.updates):
        batch = order.sample(fit, 4)
        logits, _ = model_batch(base, batch, device, tokenizer.pad_token_id)
        truth = torch.tensor(
            [token for x in batch for token in x.answer], device=device
        )
        loss = F.cross_entropy(logits, truth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        tokens += sum(len(x.prompt) + len(x.answer) for x in batch)
        losses.append(loss.item())
        if i % 10 == 9:
            print(i + 1, losses[-1], flush=True)
    model.save_pretrained(OUT / f"induction-{args.model}-adapter")
    adapted = report(base, model, tokenizer, tests, device)
    ledger.update(
        adapted=adapted,
        losses=losses,
        train_tokens=tokens,
        updates=args.updates,
        parameters=sum(p.numel() for p in params),
        seconds=perf_counter() - started,
    )
    file.write_text(json.dumps(ledger, indent=2) + "\n")
    print("adapted", adapted["summary"], flush=True)


if __name__ == "__main__":
    main()
