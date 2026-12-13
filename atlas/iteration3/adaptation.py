"""Check that standard SmolLM2 adapter interfaces can learn on one ARC training case."""

import argparse
import json
from time import perf_counter

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import ROOT

LORA_TARGETS = {
    "output": ["lm_head"],
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "standard": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def train_case():
    files = sorted((ROOT / "upstream/arc-agi-2/data/training").glob("*.json"))
    cases = [(p.stem, json.loads(p.read_text())) for p in files]
    choices = [(key, task) for key, task in cases if len(task["train"]) >= 2]
    key, task = min(choices, key=lambda item: len(json.dumps(item[1]["train"][:2])))
    example, query = task["train"][:2]
    compact = lambda grid: json.dumps(grid, separators=(",", ":"))
    prompt = f"Input {compact(example['input'])}\nOutput {compact(example['output'])}\n"
    prompt += f"Input {compact(query['input'])}\nOutput "
    return key, prompt, compact(query["output"])


def run(condition, steps, path, prompt_ids, ids, device, learning_rate):
    torch.manual_seed(316)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype=torch.float32,
    ).to(device).eval().requires_grad_(False)
    labels = ids.clone()
    labels[:, :prompt_ids.shape[1]] = -100
    delta = None
    if condition == "input":
        vocabulary, positions = ids[0].unique(return_inverse=True)
        delta = torch.nn.Parameter(torch.zeros(len(vocabulary), model.config.hidden_size, device=device))
        params = [delta]
    elif condition == "frozen":
        params = []
    else:
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=2, lora_dropout=0,
                                               target_modules=LORA_TARGETS[condition]))
        model.eval()
        params = [p for p in model.parameters() if p.requires_grad]

    def loss():
        if delta is None:
            return model(input_ids=ids, labels=labels, use_cache=False).loss
        inputs = model.get_input_embeddings()(ids) + delta[positions].unsqueeze(0)
        return model(inputs_embeds=inputs, labels=labels, use_cache=False).loss

    started = perf_counter()
    with torch.no_grad():
        before = loss().item()
    if params:
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0)
        for _ in range(steps):
            optimizer.zero_grad()
            loss().backward()
            optimizer.step()
    with torch.no_grad():
        after = loss().item()
    return dict(condition=condition, trainable_parameters=sum(p.numel() for p in params),
                updates=steps if params else 0, initial_loss=before, final_loss=after,
                seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(3)
    path = ROOT / "assets/smollm2"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    key, prompt, target = train_case()
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(args.device)
    target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
    ids = torch.cat((prompt_ids, target_ids), dim=1)
    rows = []
    for condition in ("frozen", "input", *LORA_TARGETS):
        row = run(condition, args.steps, path, prompt_ids, ids, args.device, learning_rate=0.01)
        rows.append(row)
        print(row, flush=True)
    report = dict(device=args.device, task=key, prompt_tokens=prompt_ids.numel(),
                  target_tokens=target_ids.numel(), conditions=rows)
    (ROOT / f"smollm2-adaptation-{args.device}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
