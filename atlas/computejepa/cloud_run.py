"""Run the whole Compute-JEPA plan on one rented machine (one GPU, many CPU cores).

Stages, in order. Every stage skips work that is already on disk, so running
the same command again after a crash or a stopped machine carries on where it
left off.

  1. estimate  Builds a tiny corpus, times a short run of every method and width
               with several runs sharing the GPU, and prints the projected hours
               and cost of the full plan. Without --go the script stops here.
  2. corpus    Enumerates all programs, deduplicates them by their outputs on
               every input, makes the held-out split and trains three
               implementations of every program, using all CPU cores (or the GPU).
  3. runs      Trains and tests every method, width, corpus size and seed, several
               runs at once on the GPU; the primitive experiment runs on the CPU
               cores at the same time.
  4. summary   Writes summary.md and summary.json in the work folder.

Example (see experiments/07-compute-jepa/cloud/README.md):
  python -m atlas.computejepa.cloud_run --work runs/cloud --price-per-hour 0.70
  python -m atlas.computejepa.cloud_run --work runs/cloud --price-per-hour 0.70 --go

No credentials, keys or logins are used or needed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HELD_K = ["1", "4", "16", "32"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def gpu_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def env_for(device, width=None, threads=2, prim_width=None):
    e = dict(os.environ)
    e["PYTHONPATH"] = ROOT + os.pathsep + e.get("PYTHONPATH", "")
    e["CJEPA_DEVICE"] = device
    e["OMP_NUM_THREADS"] = str(threads)
    e["MKL_NUM_THREADS"] = str(threads)
    if width:
        e["CJEPA_D"] = str(width)
    if prim_width:
        e["CJEPA_PRIM_D"] = str(prim_width)
    return e


# ---------------------------------------------------------------- job plan

def plan_jobs(a, corpus_dir, out_dir):
    """Every run as dict(name, kind, cmd, env, out, est_key, steps)."""
    jobs = []
    py = [sys.executable, "-u", "-m"]
    gdev = "cuda" if a.device == "cuda" else "cpu"
    seeds = range(a.seeds)
    sizes = [int(s) for s in a.sizes.split(",")]
    widths = [int(w) for w in a.widths.split(",")]
    methods = [m for m in a.methods.split(",") if m]
    for seed in seeds:
        for n in sizes:
            for w in widths:
                for m in methods:
                    name = f"n{n}_w{w}_{m}_s{seed}"
                    out = f"{out_dir}/{name}.json"
                    cmd = py + ["atlas.computejepa.v2", "--world", "corpus", "--corpus-dir", corpus_dir,
                                "--n-train", str(n), "--method", m, "--seed", str(seed),
                                "--steps", str(a.steps), "--dec-steps", str(a.dec_steps), "--bs", str(a.bs),
                                "--threads", "2", "--min-acc", str(a.min_acc), "--out", out]
                    jobs.append(dict(name=name, kind="gpu", cmd=cmd, env=env_for(gdev, w), out=out,
                                     est_key=f"{m}@{w}", steps=a.steps + a.dec_steps))
        # the old first-round JEPA, kept exactly as it was (width 64, 2000 steps); it
        # depends on corpus size, so it runs at every size
        if a.frozen:
            for n in sizes:
                name = f"n{n}_frozen-stat-jepa_s{seed}"
                out = f"{out_dir}/{name}.json"
                cmd = py + ["atlas.computejepa.v2", "--world", "corpus", "--corpus-dir", corpus_dir,
                            "--n-train", str(n), "--method", "stat-jepa", "--seed", str(seed),
                            "--threads", "2", "--min-acc", str(a.min_acc), "--out", out]
                jobs.append(dict(name=name, kind="gpu", cmd=cmd, env=env_for(gdev, 64), out=out,
                                 est_key="stat-jepa@64", steps=None))
        # training from scratch on the held-out programs' examples; it never sees
        # the training corpus, so one run per seed covers every size
        if a.scratch:
            name = f"scratch_s{seed}"
            out = f"{out_dir}/{name}.json"
            cmd = py + ["atlas.computejepa.v2", "--world", "corpus", "--corpus-dir", corpus_dir,
                        "--n-train", str(sizes[0]), "--method", "scratch", "--seed", str(seed),
                        "--threads", "2", "--min-acc", str(a.min_acc), "--out", out]
            jobs.append(dict(name=name, kind="gpu", cmd=cmd, env=env_for(gdev, 64), out=out,
                             est_key="scratch", steps=None))
        for arm in [x for x in a.prim_arms.split(",") if x]:
            name = f"prim_{arm}_w{a.prim_width}_s{seed}"
            out = f"{out_dir}/{name}.json"
            cmd = py + ["atlas.computejepa.primitives_exp", "--arm", arm, "--seed", str(seed),
                        "--steps", str(a.prim_steps), "--lengths", a.prim_lengths, "--threads", "2", "--out", out]
            jobs.append(dict(name=name, kind="cpu", cmd=cmd, env=env_for("cpu", prim_width=a.prim_width),
                             out=out, est_key=f"prim-{arm}", steps=a.prim_steps))
    return jobs


def run_pool(jobs, gpu_slots, cpu_slots, log_dir, poll=5):
    """Run jobs, at most gpu_slots GPU jobs and cpu_slots CPU jobs at a time.
    Jobs whose output already exists are skipped. Returns names that failed."""
    os.makedirs(log_dir, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    log(f"{len(jobs) - len(todo)} of {len(jobs)} runs already done; {len(todo)} to go")
    running, failed, done = [], [], 0
    t0 = time.time()
    while todo or running:
        for kind, slots in (("gpu", gpu_slots), ("cpu", cpu_slots)):
            while sum(r[0]["kind"] == kind for r in running) < slots:
                nxt = next((j for j in todo if j["kind"] == kind), None)
                if nxt is None:
                    break
                todo.remove(nxt)
                fh = open(f"{log_dir}/{nxt['name']}.log", "a")
                p = subprocess.Popen(nxt["cmd"], env=nxt["env"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
                running.append((nxt, p, fh))
        time.sleep(poll)
        for r in list(running):
            j, p, fh = r
            if p.poll() is not None:
                fh.close()
                running.remove(r)
                done += 1
                if p.returncode != 0 or not os.path.exists(j["out"]):
                    failed.append(j["name"])
                    log(f"FAILED {j['name']} (see {log_dir}/{j['name']}.log)")
                else:
                    log(f"done {j['name']}  [{done} finished, {len(running)} running, {len(todo)} waiting, "
                        f"{(time.time() - t0) / 3600:.2f} h so far]")
    return failed


# ---------------------------------------------------------------- corpus

def build_corpus(a, corpus_dir, n_train, steps, workers, chunk, device):
    os.makedirs(corpus_dir, exist_ok=True)
    marker = f"{corpus_dir}/DONE"
    if os.path.exists(marker):
        log(f"corpus in {corpus_dir} already built")
        return 0.0
    t0 = time.time()
    cmd = [sys.executable, "-u", "-m", "atlas.computejepa.corpus",
           "--split-out", f"{corpus_dir}/corpus_split.json", "--bank-out", f"{corpus_dir}/corpus_bank.pt",
           "--n-train", str(n_train), "--steps", str(steps), "--chunk", str(chunk),
           "--workers", str(workers), "--threads", "2" if workers > 1 else str(os.cpu_count())]
    if a.seed2_all:
        cmd.append("--seed2-all")
    if os.path.exists(f"{corpus_dir}/corpus_split.json"):
        cmd.append("--reuse-split")
    log("building corpus: " + " ".join(cmd[3:]))
    with open(f"{corpus_dir}/build.log", "a") as fh:
        r = subprocess.run(cmd, env=env_for(device, threads=2), cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"corpus build failed; see {corpus_dir}/build.log")
    blob = __import__("torch").load(f"{corpus_dir}/corpus_bank.pt")
    exact = [int((b["acc"] >= 0.99).sum()) for b in blob["banks"]]
    total = [len(b["acc"]) for b in blob["banks"]]
    log(f"corpus built in {(time.time() - t0) / 60:.1f} min; exact implementations per seed: "
        + ", ".join(f"{e}/{t}" for e, t in zip(exact, total)))
    open(marker, "w").write(json.dumps(dict(exact=exact, total=total, minutes=(time.time() - t0) / 60)))
    return time.time() - t0


# ---------------------------------------------------------------- estimate

def estimate(a, work):
    """Time short runs with the GPU shared the way the full plan shares it, and
    project the total time and cost."""
    tdir = f"{work}/estimate"
    os.makedirs(tdir, exist_ok=True)
    corpus_dir = f"{tdir}/corpus"
    # tiny corpus, also used to time corpus building
    t_corpus = build_corpus(a, corpus_dir, n_train=35, steps=a.estimate_corpus_steps,
                            workers=min(a.corpus_workers, 4), chunk=40, device=a.corpus_device)
    corpus_info = json.load(open(f"{corpus_dir}/DONE"))
    widths = [int(w) for w in a.widths.split(",")]
    methods = [m for m in a.methods.split(",") if m]
    keys = [(m, w) for w in widths for m in methods]
    gdev = "cuda" if a.device == "cuda" else "cpu"
    timing = {}
    # time in groups of gpu_jobs so the GPU is shared as in the real run
    for i in range(0, len(keys), a.gpu_jobs):
        group = keys[i:i + a.gpu_jobs]
        while len(group) < a.gpu_jobs:  # fill the GPU like the real run does
            group = group + group[: a.gpu_jobs - len(group)]
        procs = []
        for k, (m, w) in enumerate(group):
            out = f"{tdir}/time_{m}_w{w}_{k}.json"
            cmd = [sys.executable, "-u", "-m", "atlas.computejepa.v2", "--world", "corpus", "--corpus-dir", corpus_dir,
                   "--n-train", "35", "--method", m, "--bs", str(a.bs), "--threads", "2", "--min-acc", "0",
                   "--time-only", str(a.estimate_steps), "--out", out]
            procs.append(((m, w), out, subprocess.Popen(cmd, env=env_for(gdev, w), cwd=ROOT,
                                                         stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)))
        for key, out, p in procs:
            p.wait()
            if p.returncode == 0 and os.path.exists(out):
                r = json.load(open(out))
                timing.setdefault(f"{key[0]}@{key[1]}", []).append(r["sec_per_step"])
                timing[f"params {key[0]}@{key[1]}"] = r["n_params"]
            else:
                log(f"timing run for {key} failed; rerun it by hand to see the error")
        log("timed " + ", ".join(f"{m}@{w}" for m, w in dict.fromkeys(group)))
    # fixed-length runs: time one of each directly
    fixed = {}
    if a.frozen:
        fixed["stat-jepa"] = 1500.0  # measured on a 4-core CPU; an upper bound on the GPU
    for m in (["scratch"] if a.scratch else []):
        out = f"{tdir}/time_{m}.json"
        t0 = time.time()
        cmd = [sys.executable, "-u", "-m", "atlas.computejepa.v2", "--world", "corpus", "--corpus-dir", corpus_dir,
               "--n-train", "35", "--method", m, "--threads", "2", "--min-acc", "0", "--out", out]
        if not os.path.exists(out):
            subprocess.run(cmd, env=env_for(gdev, 64), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        fixed[m] = json.load(open(out)).get("seconds", time.time() - t0) if os.path.exists(out) else time.time() - t0
    prim_sps = {}
    for arm in [x for x in a.prim_arms.split(",") if x and x != "scratch"]:
        out = f"{tdir}/time_prim_{arm}.json"
        cmd = [sys.executable, "-u", "-m", "atlas.computejepa.primitives_exp", "--arm", arm, "--steps", "60",
               "--threads", "2", "--time-only", "--out", out]
        subprocess.run(cmd, env=env_for("cpu", prim_width=a.prim_width), cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if os.path.exists(out):
            prim_sps[arm] = json.load(open(out))["sec_per_step"]

    # projection
    jobs = plan_jobs(a, f"{work}/corpus", f"{work}/results")
    gpu_seconds = 0.0
    for j in jobs:
        if j["kind"] != "gpu":
            continue
        if j["est_key"] in timing:
            sps = sum(timing[j["est_key"]]) / len(timing[j["est_key"]])
            gpu_seconds += sps * j["steps"] * 1.15 + 120  # testing and start-up
        else:
            m = j["est_key"].split("@")[0]
            gpu_seconds += fixed.get(m, 600) * (a.gpu_jobs / 2 if m == "scratch" else 1)  # scratch was timed alone
    gpu_wall = gpu_seconds / a.gpu_jobs
    n_prim = sum(j["kind"] == "cpu" for j in jobs)
    # testing a primitive run (fitting codes for 4 example counts) took about 5 minutes,
    # and 20 for scratch, at width 64 on one core here; assume it grows with width squared
    test_s = 400 * (a.prim_width / 64) ** 2
    prim_seconds = 0.0
    for j in jobs:
        if j["kind"] == "cpu":
            arm = j["est_key"].split("-", 1)[1]
            sps = prim_sps.get(arm, max(prim_sps.values()) if prim_sps else 0.1)
            prim_seconds += (0 if arm == "scratch" else sps * j["steps"]) + test_s * (3 if arm == "scratch" else 1)
    prim_wall = prim_seconds / max(1, a.cpu_jobs)
    # corpus: scale the tiny build by program-seed-steps
    sizes = [int(s) for s in a.sizes.split(",")]
    n_full = 30 + max(sizes)
    tiny_units = (30 + 35) * 2 + (30 + 35)
    full_units = n_full * (3 if a.seed2_all else 2) + (0 if a.seed2_all else 65)
    corpus_wall = 120 + max(0.0, t_corpus - 100) * (full_units / tiny_units) * (a.corpus_steps / a.estimate_corpus_steps) \
        * (min(a.corpus_workers, 4) / max(1, a.corpus_workers))
    total = corpus_wall + max(gpu_wall, prim_wall)
    est = dict(sec_per_step=timing, fixed_run_seconds=fixed, n_runs=len(jobs),
               n_gpu_runs=len(jobs) - n_prim, n_cpu_runs=n_prim,
               hours=dict(corpus=corpus_wall / 3600, gpu_runs=gpu_wall / 3600, cpu_runs=prim_wall / 3600,
                          total=total / 3600),
               prim_sec_per_step=prim_sps, price_per_hour=a.price_per_hour, cost=total / 3600 * a.price_per_hour,
               tiny_corpus=corpus_info)
    json.dump(est, open(f"{work}/estimate.json", "w"), indent=1)
    print()
    print("=" * 66)
    print(f"Plan: {len(jobs)} runs ({len(jobs) - n_prim} on the GPU, {n_prim} on the CPU)")
    for k, v in timing.items():
        if not k.startswith("params"):
            print(f"  {k:<20} {sum(v) / len(v) * 1000:7.1f} ms per step with {a.gpu_jobs} runs sharing the GPU, "
                  f"{timing['params ' + k] / 1e6:.2f}M parameters")
    print(f"Corpus build     ~{corpus_wall / 3600:5.1f} h  ({n_full} programs)")
    print(f"GPU runs         ~{gpu_wall / 3600:5.1f} h")
    print(f"CPU runs         ~{prim_wall / 3600:5.1f} h  (at the same time as the GPU runs)")
    print(f"Total            ~{total / 3600:5.1f} h")
    if a.price_per_hour:
        print(f"Cost             ~${est['cost']:.2f} at ${a.price_per_hour:.2f} per hour")
    else:
        print("Cost             pass --price-per-hour to see it")
    print("This is rough: treat it as within a factor of about 1.5.")
    print("=" * 66)
    return est


# ---------------------------------------------------------------- summary

def summarize(work):
    rows = {}
    for f in sorted(glob.glob(f"{work}/results/*.json")):
        r = json.load(open(f))
        name = os.path.basename(f)[:-5]
        group = name.rsplit("_s", 1)[0]
        rows.setdefault(group, []).append(r)

    def stat(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        m = sum(vals) / len(vals)
        return f"{100 * m:.0f} ({100 * min(vals):.0f}-{100 * max(vals):.0f})" if len(vals) > 1 else f"{100 * m:.0f}"

    def get(r, *path):
        for p in path:
            if not isinstance(r, dict) or p not in r:
                return None
            r = r[p]
        return r

    lines = ["# Compute-JEPA cloud results", "",
             "Per-token accuracy in percent on held-out program families, mean over seeds with the range in brackets.",
             "K is the number of examples or observations the method gets of each unseen program.", "",
             "| run | seeds | params | unseen K=1 | unseen K=4 | unseen K=16 | unseen K=32 | new implementations K=16 | swap: donor / recipient | collapse check: % of energy varying across networks / effective rank, before the norm |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for g, rs in rows.items():
        if g.startswith("prim_"):
            continue
        cells = [stat([get(r, "heldout", k, "token_acc") for r in rs]) for k in HELD_K]
        seen = stat([get(r, "seen_new_seed", "16", "token_acc") for r in rs])
        swap = f"{stat([get(r, 'swap_heldout_K16', 'swap_donor') for r in rs])} / " \
               f"{stat([get(r, 'swap_heldout_K16', 'swap_recipient') for r in rs])}"
        share = stat([get(r, "collapse", "heldout", "code_before_norm", "spread") for r in rs])
        ranks = [get(r, "collapse", "heldout", "code_before_norm", "eff_rank") for r in rs]
        ranks = [x for x in ranks if x is not None]
        coll = f"{share} / {sum(ranks) / len(ranks):.1f}" if ranks else "-"
        params = rs[0].get("n_params", "")
        params = f"{params / 1e6:.2f}M" if params else ""
        lines.append(f"| {g} | {len(rs)} | {params} | " + " | ".join(cells) + f" | {seen} | {swap} | {coll} |")
        out[g] = dict(seeds=len(rs), heldout={k: [get(r, "heldout", k, "token_acc") for r in rs] for k in HELD_K})
    prim = {g: rs for g, rs in rows.items() if g.startswith("prim_")}
    if prim:
        lengths = sorted({int(L) for rs in prim.values() for r in rs for L in r["results"]["32"]})
        lines += ["", "## Primitive experiment", "",
                  "Unseen two-step compositions, 32 examples each, trained on lengths 4 to 6. "
                  "Exact means the whole output is right.", "",
                  "| arm | seeds | " + " | ".join(f"len {L} token / exact" for L in lengths) + " | training pairs K=16 |",
                  "|---|---|" + "---|" * len(lengths) + "---|"]
        for g, rs in prim.items():
            cells = [f"{stat([get(r, 'results', '32', str(L), 'token_acc') for r in rs])} / "
                     f"{stat([get(r, 'results', '32', str(L), 'exact') for r in rs])}" for L in lengths]
            tp = stat([get(r, "training_pairs_K16", "5", "token_acc") for r in rs])
            lines.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + f" | {tp} |")
            out[g] = dict(seeds=len(rs))
    open(f"{work}/summary.md", "w").write("\n".join(lines) + "\n")
    json.dump(out, open(f"{work}/summary.json", "w"), indent=1)
    log(f"wrote {work}/summary.md")
    print("\n".join(lines))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="runs/cloud", help="folder for the corpus, results, logs and summary")
    ap.add_argument("--go", action="store_true", help="run the full plan after the estimate")
    ap.add_argument("--skip-estimate", action="store_true", help="with --go: start straight away")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--price-per-hour", type=float, default=0.0, help="what the machine costs, for the estimate")
    # corpus
    ap.add_argument("--sizes", default="35,100,300,1000", help="training-program counts to sweep (nested); "
                    "the largest sets the corpus size, up to about 16,000")
    ap.add_argument("--corpus-steps", type=int, default=3000, help="training steps per implementation")
    ap.add_argument("--corpus-workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--corpus-chunk", type=int, default=110, help="programs trained together in one process")
    ap.add_argument("--corpus-device", default="cpu", help="cpu (all cores) or cuda")
    ap.add_argument("--seed2-all", action="store_true", default=True,
                    help="three implementations for every program (default on)")
    ap.add_argument("--no-seed2-all", dest="seed2_all", action="store_false")
    # learned methods
    ap.add_argument("--methods", default="obs-recon,obs-jepa,io-recon",
                    help="obs = fixed encoder over observations, io = examples only (meta-learning rival)")
    ap.add_argument("--widths", default="144,320", help="model widths; 144 is about 1M and 320 about 5M parameters")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--dec-steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-frozen", dest="frozen", action="store_false", help="skip the frozen first-round JEPA")
    ap.add_argument("--no-scratch", dest="scratch", action="store_false", help="skip training from scratch")
    # primitive experiment (CPU)
    ap.add_argument("--prim-arms", default="whole,traced,prims,scratch")
    ap.add_argument("--prim-steps", type=int, default=30000)
    ap.add_argument("--prim-width", type=int, default=128)
    ap.add_argument("--prim-lengths", default="5,8,12,16")
    # packing
    ap.add_argument("--gpu-jobs", type=int, default=6, help="runs sharing the GPU at once")
    ap.add_argument("--cpu-jobs", type=int, default=None, help="primitive runs at once on the CPU")
    ap.add_argument("--device", default=None, help="cuda or cpu; default cuda when a GPU is present")
    ap.add_argument("--estimate-steps", type=int, default=150)
    ap.add_argument("--min-acc", type=float, default=0.99, help="use only implementations at least this accurate")
    ap.add_argument("--estimate-corpus-steps", type=int, default=300)
    a = ap.parse_args()
    a.device = a.device or ("cuda" if gpu_available() else "cpu")
    if a.cpu_jobs is None:
        a.cpu_jobs = max(1, ((os.cpu_count() or 4) - 2 * a.gpu_jobs) // 2)
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    json.dump(vars(a), open(f"{work}/settings.json", "w"), indent=1)
    log(f"device {a.device}, {os.cpu_count()} CPU cores, work folder {work}")
    if a.device != "cuda":
        log("no GPU found: everything will run on the CPU, which is fine for a smoke test only")
    if a.summary_only:
        summarize(work)
        return
    if not (a.go and a.skip_estimate):
        estimate(a, work)
        if not a.go:
            print("\nNothing else has run. To start the full plan, run the same command with --go added.")
            return
    sizes = [int(s) for s in a.sizes.split(",")]
    build_corpus(a, f"{work}/corpus", n_train=max(sizes), steps=a.corpus_steps,
                 workers=a.corpus_workers if a.corpus_device == "cpu" else 1,
                 chunk=a.corpus_chunk if a.corpus_device == "cpu" else max(a.corpus_chunk, 500),
                 device=a.corpus_device)
    jobs = plan_jobs(a, f"{work}/corpus", f"{work}/results")
    os.makedirs(f"{work}/results", exist_ok=True)
    failed = run_pool(jobs, a.gpu_jobs, a.cpu_jobs, f"{work}/logs")
    summarize(work)
    if failed:
        log(f"{len(failed)} runs failed: {', '.join(failed)}. Run the same command again to retry them.")
    else:
        log("all runs finished")


if __name__ == "__main__":
    main()
