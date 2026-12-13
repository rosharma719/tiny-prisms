"""Reload saved adapters without a donor and measure retention and greedy output."""

import argparse
import json
import math

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .assets import ROOT
from .recipient import PATH, arc_example, evaluate, load_adapter, references
from .transfer_data import OUT, write_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=41803)
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    corpus = ROOT / "assets/wikitext/wikitext2-raw-test.parquet"
    text = "".join(pq.read_table(corpus, columns=["text"])["text"].to_pylist()[:48])
    tokens = tokenizer.encode(text, add_special_tokens=False)[:1025]
    target = OUT / f"smollm2-seed{args.seed}"
    adapt = json.loads((OUT / "adaptation.json").read_text())
    familiar = []
    train_dir = ROOT / "upstream/arc-agi-2/data/training"
    for family in sorted({item["family"] for item in adapt.values()}):
        task = json.loads((train_dir / f"{family}.json").read_text())
        task = dict(family=family, train=task["train"], test=task["test"][:1])
        familiar.append(arc_example(tokenizer, family, task, 3, "familiar_arc"))
    heldout = references(tokenizer, adapt)
    probes = sorted((x for x in heldout if x.shots == 4 and len(x.answer) < 32), key=lambda x: (x.domain, x.key))
    probes = [next(x for x in probes if x.domain == domain)
              for domain in sorted({x.domain for x in probes})]
    reports = {}
    for condition in ("T0", "T1", "T2", "T3", "T4", "T5"):
        base, wrapper, embedding = load_adapter(condition, target, device)
        losses, actual = 0.0, 0
        for i in range(0, len(tokens)-1, 128):
            ids = torch.tensor(tokens[i:i+129], device=device)[None, :]
            if embedding:
                delta, index = embedding
                inputs = {"inputs_embeds": base.get_input_embeddings()(ids) + delta(index[ids])}
            else:
                inputs = {"input_ids": ids}
            logits = base(**inputs, use_cache=False).logits[0, :-1].float()
            losses += F.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
            actual += ids.size(1)-1
        report = dict(wikitext_tokens=actual, wikitext_perplexity=math.exp(losses/actual))
        practice = evaluate(base, familiar, device, tokenizer.pad_token_id, embedding)
        report["familiar"] = dict(exact=sum(x["exact"] for x in practice), total=len(practice),
                                  terminator_correct=sum(x["terminator_correct"] for x in practice),
                                  mean_token_accuracy=sum(x["token_accuracy"] for x in practice)/len(practice))
        if condition in ("T0", "T2", "T4", "T5"):
            lm = wrapper or base
            exact_reloaded = evaluate(base, probes, device, tokenizer.pad_token_id, embedding)
            expected = json.loads((target / f"{condition}.json").read_text())["rows"]
            observed = {(r["domain"], r["key"], r["shots"]): r for r in expected}
            for row in exact_reloaded:
                reference = observed[row["domain"], row["key"], row["shots"]]
                if abs(reference["nll"] - row["nll"]) > .02:
                    raise ValueError(f"Reload mismatch for {condition} on {row['key']}")
            report["greedy"] = []
            stop = tokenizer.encode(";", add_special_tokens=False)[0]
            for probe in probes:
                ids = torch.tensor(probe.prompt, device=device)[None, :]
                result = lm.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=40, do_sample=False,
                                     eos_token_id=[tokenizer.eos_token_id, stop],
                                     pad_token_id=tokenizer.pad_token_id)[0, ids.size(1):]
                report["greedy"].append(dict(domain=probe.domain, key=probe.key,
                                               exact=result.tolist() == probe.answer,
                                               generated_tokens=result.numel()))
        reports[condition] = report
        print(condition, report, flush=True)
        write_json(f"recipient-seed{args.seed}-check.json", reports)


if __name__ == "__main__":
    main()
