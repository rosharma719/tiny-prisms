"""Train three seeds of a small MLP for every toy program and save them."""
import time, torch
torch.set_flush_denormal(True)
from .toyworld import all_programs, train_bank

if __name__ == "__main__":
    torch.manual_seed(0)
    progs, aliases = all_programs()
    banks = []
    t0 = time.time()
    for seed in (0, 1, 2):
        bank, prog_index, acc = train_bank(progs, [seed], steps=4000)
        print(f"seed {seed}: min exact {acc.min():.3f}, mean {acc.mean():.4f}, {time.time()-t0:.0f}s", flush=True)
        bad = [progs[i].name for i in range(len(progs)) if acc[i] < 0.99]
        print("  below 99% exact:", bad, flush=True)
        banks.append(dict(state=bank.state_dict(), prog_index=prog_index, acc=acc))
    torch.save(dict(programs=[p.prims for p in progs], banks=banks), "runs/computejepa/toy_bank.pt")
