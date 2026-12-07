#!/usr/bin/env python3
"""
Capability ("intelligence") evaluation suite for trained checkpoints (runs/*/model.pt).

Everything is evaluated on the held-out TEST split or on freshly generated random strings, never on training
data, and nothing here feeds back into training or model selection. All models see identical inputs
(fixed seed), with the full 1024-byte context.

  1. context curve  - test bpb by position in the context window: how much does each model gain from far bytes?
  2. copy@d         - a random 24-letter string, d bytes of real test text, then the same string again.
                      Top-1 accuracy on the repeat (letters 2..24). Chance ~4%; a model with no memory of the
                      first copy scores the same on the repeat as on the first occurrence ("first" column).
  3. recall@d       - 8 random key=value pairs ("QX=4817 ..."), d bytes of test text, then "QX=" and the
                      model must produce the 4 digits. Per-digit top-1 accuracy (chance 10%) and exact match
                      of all 4 digits (teacher-forced).

Usage:  python evalsuite.py runs/v3_vanilla_20m runs/v3_x8 ...      (or --all: every run with a model.pt)
Writes runs/<run>/eval.json (cached) and a combined table to runs/eval_suite.md / eval_suite.json.
"""
import argparse, glob, json, math, os, sys
import numpy as np, torch, torch.nn.functional as F
import chunkformer as cf

L = 1024
BUCKETS = [(0, 8), (8, 32), (32, 128), (128, 512), (512, 1024)]
COPY_D = [0, 16, 64, 256, 512, 900]
RECALL_D = [0, 64, 256, 512, 800]
N_SAMPLES = 256   # per distance
BS = 16


def load(run, device):
    ck = torch.load(os.path.join(run, "model.pt"), map_location=device)
    a = cf.make_parser().parse_args([]); vars(a).update(ck["args"])
    m = cf.build(a).to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, a


@torch.no_grad()
def token_logits(m, x, ctx):
    with ctx: logits = m(x)[0]
    return logits.float()


@torch.no_grad()
def context_curve(m, data, device, ctx, nb=64):
    tot = torch.zeros(L, device=device); span = len(data.test) - L - 2
    for i in range(nb):
        offs = [int((i * BS + j) * span / (nb * BS)) for j in range(BS)]
        x, y = data.batch("test", BS, L, device, offsets=offs)
        ce = F.cross_entropy(token_logits(m, x, ctx).flatten(0, 1), y.flatten(), reduction="none").view(BS, L)
        tot += ce.sum(0)
    per = (tot / (nb * BS) / math.log(2)).cpu().numpy()
    r = {f"{a}-{b}": float(per[a:b].mean()) for a, b in BUCKETS}
    r["all"] = float(per.mean())
    return r


def filler(data, rng, n):
    o = int(rng.integers(0, len(data.test) - n - 1)); return data.test[o: o + n].astype(np.int64)


def build_copy(data, rng, d, n=24):
    S = rng.integers(97, 123, n)                           # random lowercase letters
    seq = np.concatenate([filler(data, rng, L + 1 - 2 * n - d), S, filler(data, rng, d), S])
    s1, s2 = L + 1 - 2 * n - d, L + 1 - n                  # start of first / second copy in seq
    return seq, [s1 + j - 1 for j in range(1, n)], [s2 + j - 1 for j in range(1, n)]   # y-indices of letters 2..n


def build_recall(data, rng, d, npairs=8):
    keys = set()
    while len(keys) < npairs: keys.add(bytes(rng.integers(65, 91, 2).astype(np.uint8)).decode())
    keys = list(keys); vals = ["".join(map(str, rng.integers(0, 10, 4))) for _ in keys]
    block = " " + " ".join(f"{k}={v}" for k, v in zip(keys, vals)) + " "
    qi = int(rng.integers(npairs)); query = f" {keys[qi]}={vals[qi]}"
    b, q = np.frombuffer(block.encode(), np.uint8).astype(np.int64), np.frombuffer(query.encode(), np.uint8).astype(np.int64)
    pre = L + 1 - len(b) - d - len(q)
    seq = np.concatenate([filler(data, rng, pre), b, filler(data, rng, d), q])
    return seq, [L - 4 + j for j in range(4)]           # y-indices of the 4 value digits (the last 4 targets)


@torch.no_grad()
def score(m, device, ctx, seqs, idx_lists):
    """top-1 accuracy and bpb at the given target positions, plus per-sample exact match."""
    acc, bits, exact, n = 0.0, 0.0, 0, 0
    for i in range(0, len(seqs), BS):
        S = torch.tensor(np.stack(seqs[i:i + BS]), device=device); x, y = S[:, :-1], S[:, 1:]
        lg = token_logits(m, x, ctx)
        for b, ix in enumerate(idx_lists[i:i + BS]):
            ix = torch.tensor(ix, device=device); lo, t = lg[b, ix], y[b, ix]
            hit = lo.argmax(-1) == t
            acc += hit.float().sum().item(); bits += F.cross_entropy(lo, t, reduction="sum").item() / math.log(2)
            exact += int(hit.all().item()); n += len(ix)
    return acc / n, bits / n, exact / len(seqs)


def run_suite(run, data, device, ctx):
    m, a = load(run, device)
    out = {"context": context_curve(m, data, device, ctx), "copy": {}, "recall": {}}
    for d in COPY_D:
        rng = np.random.default_rng(1000 + d)
        built = [build_copy(data, rng, d) for _ in range(N_SAMPLES)]
        seqs = [b[0] for b in built]
        a1, _, _ = score(m, device, ctx, seqs, [b[1] for b in built])
        a2, bpb2, ex2 = score(m, device, ctx, seqs, [b[2] for b in built])
        out["copy"][d] = {"acc": a2, "bpb": bpb2, "exact": ex2, "first_acc": a1}
    for d in RECALL_D:
        rng = np.random.default_rng(2000 + d)
        built = [build_recall(data, rng, d) for _ in range(N_SAMPLES)]
        acc, bpb, ex = score(m, device, ctx, [b[0] for b in built], [b[1] for b in built])
        out["recall"][d] = {"acc": acc, "bpb": bpb, "exact": ex}
    done = json.load(open(os.path.join(run, "done.json")))
    out["meta"] = {"val_bpb": done["val_bpb"], "test_bpb": done.get("test_bpb"), "flops": done["flops"],
                   "params": sum(p.numel() for p in m.parameters()), "train_s": done["train_s"],
                   "bytes": done["bytes"], "model": a.model, "xattn": getattr(a, "xattn", None)}
    del m; torch.cuda.empty_cache()
    return out


def table(res):
    pct = lambda v: f"{100 * v:.0f}%"
    names = list(res)
    lines = ["## Capability evaluation suite (held-out test split / fresh random strings)", "",
             "Test bpb by position in the context (lower is better). Later buckets benefit from more context.", "",
             "| run | val bpb | test bpb | " + " | ".join(f"pos {k}" for k in [f"{a}-{b}" for a, b in BUCKETS]) + " |",
             "|---" * (3 + len(BUCKETS)) + "|"]
    for n in names:
        r = res[n]; c = r["context"]; mt = r["meta"]
        lines.append(f"| {n} | {mt['val_bpb']:.3f} | {mt['test_bpb'] or float('nan'):.3f} | " + " | ".join(f"{c[f'{a}-{b}']:.3f}" for a, b in BUCKETS) + " |")
    lines += ["", "**Copy@d**: top-1 accuracy on a repeated random 24-letter string, d bytes after its first occurrence "
              "(chance ≈ 4%; \"first\" = accuracy on the first occurrence, i.e. no memory).", "",
              "| run | first | " + " | ".join(f"d={d}" for d in COPY_D) + " |", "|---" * (2 + len(COPY_D)) + "|"]
    for n in names:
        cp = res[n]["copy"]; first = np.mean([cp[str(d) if str(d) in cp else d]["first_acc"] for d in COPY_D])
        lines.append(f"| {n} | {pct(first)} | " + " | ".join(pct((cp.get(str(d)) or cp.get(d))["acc"]) for d in COPY_D) + " |")
    lines += ["", "**Recall@d**: 8 random key=value pairs, d bytes of text, then a key; per-digit accuracy of the "
              "4-digit value (chance 10%), exact match of all 4 digits in brackets.", "",
              "| run | " + " | ".join(f"d={d}" for d in RECALL_D) + " |", "|---" * (1 + len(RECALL_D)) + "|"]
    for n in names:
        rc = res[n]["recall"]
        lines.append(f"| {n} | " + " | ".join(f"{pct((rc.get(str(d)) or rc.get(d))['acc'])} ({pct((rc.get(str(d)) or rc.get(d))['exact'])})" for d in RECALL_D) + " |")
    lines += ["", "| run | params | train time | bytes seen | train PFLOPs |", "|---|---|---|---|---|"]
    for n in names:
        mt = res[n]["meta"]
        lines.append(f"| {n} | {mt['params']/1e6:.1f}M | {mt['train_s']/60:.0f} min | {mt['bytes']/1e6:.0f}M | {mt['flops']/1e15:.1f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="*"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default="runs"); ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    runs = a.runs or sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.root, "*", "model.pt")))
    if not runs: sys.exit("no runs with model.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    data = cf.Data("enwik8")
    for run in runs:
        fp = os.path.join(run, "eval.json")
        if os.path.exists(fp) and not a.redo: continue
        print(f"evaluating {run} ...", flush=True)
        json.dump(run_suite(run, data, device, ctx), open(fp, "w"), indent=1)
    # combined table over every evaluated run under root
    res = {os.path.basename(os.path.dirname(p)): json.load(open(p))
           for p in sorted(glob.glob(os.path.join(a.root, "*", "eval.json")), key=os.path.getmtime)}
    md = table(res); open(os.path.join(a.root, "eval_suite.md"), "w", encoding="utf-8").write(md)
    json.dump(res, open(os.path.join(a.root, "eval_suite.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
