"""Fit and evaluate the six-condition frozen-donor SmolLM2 transfer pilot."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from time import perf_counter, process_time
from zipfile import ZipFile

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from .text import encode
from .assets import ROOT
from .donor_transfer import TARGET_PROTOCOL
from .donors import sync
from .provenance import grid_area
from .transfer_data import OUT, digest

SHOTS = (1, 2, 4, 8, 16)
PATH = ROOT / "assets/smollm2"
LORA_LAYERS = ("q_proj", "v_proj")


@dataclass
class Example:
    key: str
    family: str
    domain: str
    shots: int
    prompt: list[int]
    answer: list[int]
    kd: torch.Tensor | None = None
    trained: torch.Tensor | None = None
    random: torch.Tensor | None = None


def grid_text(grid):
    return "|".join("".join(map(str, row)) for row in grid)


def arc_example(tokenizer, key, task, shots, domain):
    demos = task["train"][:shots]
    (query,) = task["test"]
    prompt = "Infer the transformation. Grid rows are separated by |. End the answer with ;\n"
    prompt += "".join(f"Input: {grid_text(p['input'])}\nOutput: {grid_text(p['output'])};\n" for p in demos)
    prompt += f"Input: {grid_text(query['input'])}\nOutput:\n"
    return Example(key, task["family"], domain, len(demos), encode(tokenizer, prompt),
                   encode(tokenizer, grid_text(query["output"]) + ";"))


def references(tokenizer, adapt):
    examples = []
    with ZipFile(ROOT / "upstream/re-arc/re_arc.zip") as archive:
        from .transfer_data import donor_ids

        blocked = donor_ids() | {task["family"] for task in adapt.values()}
        candidates = sorted(name for name in archive.namelist()
                            if name.startswith("re_arc/tasks/") and name.endswith(".json")
                            and Path(name).stem not in blocked)
        for name in candidates:
            family = Path(name).stem
            entries = json.loads(archive.read(name))
            unique = {}
            for i in Random(41803).sample(range(len(entries)), len(entries)):
                p = entries[i]
                if grid_area(p["input"]) <= 120 and grid_area(p["output"]) <= 120:
                    unique.setdefault(digest(p["input"]), p)
                if len(unique) == 17:
                    break
            if len(unique) < 17:
                continue
            instances = list(unique.values())
            for index, query in enumerate(instances[16:]):
                task = dict(family=family, train=instances[:16], test=[query])
                for shots in SHOTS:
                    examples.append(arc_example(tokenizer, f"{family}-{index}", task, shots, "re-arc"))
    folder = ROOT / "upstream/mlc/data_human/few_shot/val_gold"
    for path in sorted(folder.glob("*.txt"))[:6]:
        support, query = path.read_text().split("*QUERY*", 1)

        def parse(text):
            return [tuple(line.removeprefix("IN: ").split(" OUT: ", 1))
                    for line in text.splitlines() if line.startswith("IN: ") and " OUT: " in line]

        demos = parse(support)
        for index, (question, answer) in enumerate(parse(query)[:2]):
            for shots in SHOTS:
                if shots > len(demos):
                    continue
                prompt = "Infer the rule from the examples. End the answer with ;\n"
                prompt += "".join(f"Input: {x}\nOutput: {y};\n" for x, y in demos[:shots])
                prompt += f"Input: {question}\nOutput:\n"
                examples.append(Example(f"{path.stem}-{index}", path.stem, "mlc", shots,
                                        encode(tokenizer, prompt), encode(tokenizer, answer + ";")))
    return examples


def targets(tokenizer, adapt, cache):
    digit_ids = [encode(tokenizer, str(i))[0] for i in range(10)]
    if any(len(encode(tokenizer, str(i))) != 1 for i in range(10)):
        raise ValueError("Expected single-token color digits")
    samples = {name: torch.stack([rows[key]["states"][[1, 3, 5]] for key in adapt])
               for name, rows in cache.items()}
    projected = {}
    for label, raw in samples.items():
        center = raw.mean(dim=0)
        centered = raw - center
        _, _, basis = torch.linalg.svd(centered.transpose(0, 1), full_matrices=False)
        compressed = torch.einsum("nld,lkd->nlk", centered, basis[:, :16])
        projected[label] = (compressed / compressed.std(dim=0).clamp_min(.01)).flatten(1)
    training = []
    for i, (key, task) in enumerate(adapt.items()):
        example = arc_example(tokenizer, key, task, len(task["train"]), "arc")
        teacher = cache["trained"][key]
        cells = teacher["target"] < 10
        if [digit_ids[i] for i in teacher["target"][cells].tolist()] != [i for i in example.answer if i in digit_ids]:
            raise ValueError(f"Donor and recipient color streams differ for {key}")
        example.kd = teacher["output_logits"][cells, :10].softmax(-1)
        example.trained = projected["trained"][i]
        example.random = projected["random"][i]
        training.append(example)
    return training, digit_ids


def create_model(device):
    return AutoModelForCausalLM.from_pretrained(
        PATH, use_safetensors=True, local_files_only=True, dtype=torch.float32
    ).eval().requires_grad_(False).to(device)


def load_adapter(condition, directory, device):
    base = create_model(device)
    wrapper = None
    embedding = None
    if condition == "T1":
        state = load_file(directory / "T1.safetensors")
        delta = torch.nn.Embedding.from_pretrained(state["delta"], freeze=True).to(device)
        embedding = delta, state["token_index"].to(device)
    elif condition != "T0":
        wrapper = PeftModel.from_pretrained(base, directory / condition).eval()
    return base, wrapper, embedding


def model_batch(base, batch, device, pad_id, embedding=None):
    seqs = [torch.tensor(x.prompt + x.answer) for x in batch]
    ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id).to(device)
    lengths = torch.tensor([len(x) for x in seqs], device=device)
    attention = torch.arange(ids.size(1), device=device)[None, :] < lengths[:, None]
    if embedding is None:
        inputs = {"input_ids": ids}
    else:
        delta, index = embedding
        inputs = {"inputs_embeds": base.get_input_embeddings()(ids) + delta(index[ids])}
    hidden = base.model(**inputs, attention_mask=attention, use_cache=False).last_hidden_state
    reads = torch.cat([hidden[i, len(x.prompt)-1 : len(x.prompt)+len(x.answer)-1] for i, x in enumerate(batch)])
    logits = base.lm_head(reads).float()
    return logits, torch.stack([hidden[i, len(x.prompt)-1] for i, x in enumerate(batch)])


@torch.no_grad()
def evaluate(base, examples, device, pad_id, embedding):
    rows = []
    ordered = sorted(examples, key=lambda x: len(x.prompt) + len(x.answer))
    for start in range(0, len(ordered), 4):
        batch = ordered[start:start+4]
        logits, _ = model_batch(base, batch, device, pad_id, embedding)
        scores = logits.cpu().split([len(x.answer) for x in batch])
        for x, predicted in zip(batch, scores, strict=True):
            truth = torch.tensor(x.answer)
            token_match = predicted.argmax(-1).eq(truth)
            rows.append(dict(key=x.key, family=x.family, domain=x.domain, shots=x.shots,
                             exact=bool(token_match.all()), terminator_correct=bool(token_match[-1]),
                             token_accuracy=token_match.float().mean().item(),
                             nll=F.cross_entropy(predicted, truth).item(),
                             target_tokens=len(x.answer)))
    return rows


def run_condition(condition, train, digits, tokenizer, device, epochs, seed):
    torch.manual_seed(seed)
    started = perf_counter()
    cpu_started = process_time()
    base = create_model(device)
    wrapper = None
    aux = None
    embedding = None
    params = []
    if condition == "T1":
        active = sorted({token for item in train for token in item.prompt + item.answer})
        delta = torch.nn.Embedding(len(active) + 1, base.config.hidden_size, padding_idx=0).to(device)
        delta.weight.data.zero_()
        index = torch.zeros(base.config.vocab_size, dtype=torch.long, device=device)
        index[active] = torch.arange(1, len(active) + 1, device=device)
        embedding = (delta, index)
        params = list(delta.parameters())
    elif condition != "T0":
        wrapper = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, lora_dropout=0,
                                                 target_modules=list(LORA_LAYERS)))
        base = wrapper.get_base_model()
        params = [v for v in base.parameters() if v.requires_grad]
    deployed_params = sum(p.numel() for p in params) - (base.config.hidden_size if embedding else 0)
    if condition in ("T4", "T5"):
        aux = torch.nn.Linear(base.config.hidden_size, 48).to(device)
        params += list(aux.parameters())
    n_updates, processed_tokens = 0, 0
    training_losses = []
    if params:
        base.eval()
        opt = torch.optim.AdamW(params, lr=.001, weight_decay=0)
        for epoch in range(epochs):
            order = Random(seed + epoch).sample(train, len(train))
            for start in range(0, len(order), 4):
                batch = order[start:start+4]
                expected = torch.tensor([token for x in batch for token in x.answer], device=device)
                logits, hidden = model_batch(base, batch, device, tokenizer.pad_token_id, embedding)
                loss = F.cross_entropy(logits, expected)
                if condition == "T3":
                    is_digit = torch.isin(expected, torch.tensor(digits, device=device))
                    donor = torch.cat([x.kd for x in batch]).to(device)
                    loss += .5 * F.kl_div(logits[is_digit][:, digits].log_softmax(-1), donor, reduction="batchmean")
                elif aux is not None:
                    label = "trained" if condition == "T4" else "random"
                    donor = torch.stack([getattr(x, label) for x in batch]).to(device)
                    loss += .2 * F.mse_loss(aux(hidden), donor)
                opt.zero_grad()
                loss.backward()
                opt.step()
                n_updates += 1
                processed_tokens += sum(len(x.prompt)+len(x.answer) for x in batch)
                training_losses.append(loss.detach().item())
            print(condition, "epoch", epoch + 1, "updates", n_updates,
                  f"elapsed {perf_counter()-started:.1f}s", flush=True)
    sync(device)
    fit_elapsed = perf_counter() - started
    core_seconds = process_time() - cpu_started
    prefix = OUT / f"smollm2-seed{seed}"
    prefix.mkdir(exist_ok=True)
    if wrapper is not None:
        wrapper.save_pretrained(prefix / condition)
    elif embedding:
        save_file({"delta": delta.weight.detach().cpu(), "token_index": index.cpu()},
                  prefix / "T1.safetensors")
    info = dict(condition=condition, seed=seed, updates=n_updates, train_tokens=processed_tokens,
                deployed_trainable_parameters=deployed_params, trainable_parameters=sum(p.numel() for p in params),
                fit_wall_seconds=fit_elapsed, fit_core_seconds=core_seconds, serialization="compact_digits",
                mean_training_loss=(sum(training_losses)/len(training_losses) if training_losses else None))
    (prefix / f"{condition}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(condition, f"fit {fit_elapsed:.1f}s", flush=True)


def evaluate_saved(condition, heldout, tokenizer, device, seed):
    prefix = OUT / f"smollm2-seed{seed}"
    report_path = prefix / f"{condition}.json"
    report = json.loads(report_path.read_text())
    if report["serialization"] != "compact_digits":
        raise ValueError("Saved adapter uses a different grid serialization")
    base, wrapper, embedding = load_adapter(condition, prefix, device)
    started = perf_counter()
    rows = evaluate(base, heldout, device, tokenizer.pad_token_id, embedding)
    sync(device)
    report.update(rows=rows, evaluation_wall_seconds=perf_counter()-started)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(condition, "exact", sum(row["exact"] for row in rows), len(rows),
          f"evaluation {report['evaluation_wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", default=["T4", "T2", "T5", "T3", "T1", "T0"],
                        choices=[f"T{i}" for i in range(6)])
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=41803)
    parser.add_argument("--phase", choices=["both", "fit", "evaluate"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    adapt = json.loads((OUT / "adaptation.json").read_text())
    if args.phase != "evaluate":
        cache = torch.load(OUT / "donor-targets.pt", weights_only=True, map_location="cpu")
        if cache["tasks_sha256"] != digest(adapt) or cache.get("protocol") != TARGET_PROTOCOL:
            raise ValueError("Donor target cache uses different adaptation examples")
        training, digits = targets(tokenizer, adapt, cache["targets"])
        print(len(training), "adaptation episodes", flush=True)
        for condition in args.conditions:
            run_condition(condition, training, digits, tokenizer, device, args.epochs, args.seed)
    if args.phase != "fit":
        heldout = references(tokenizer, adapt)
        print(len(heldout), "recipient tests", flush=True)
        for condition in args.conditions:
            evaluate_saved(condition, heldout, tokenizer, device, args.seed)


if __name__ == "__main__":
    main()
