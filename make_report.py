#!/usr/bin/env python3
"""
Build a self-contained HTML report from the runs/ directory written by run_all.sh / chunkformer.py.

    python make_report.py                       # reads runs/, writes runs/report.html
    python make_report.py --runs runs --out report.html

Standard library only. Works on partial results: sections whose runs are missing say so.
Verdicts follow README "How to read results": leak test, primary (iso-time / iso-FLOPs / time-to-match),
learned-vs-fixed control, boundary diagnostic, seed noise, lr fairness, context scaling, bench, ablations.
"""
import argparse, html, json, math, os, re, statistics
from datetime import datetime

NOISE_FLOOR = 0.01          # README: a gap smaller than ~0.01 bpb is not a result
SPEEDUP_TARGET = 0.15       # SPEC: 15-30%+ throughput / time-to-quality gain
CFG_IGNORE = {"out", "seed", "summary", "allow_cpu", "leak_test", "bench"}


# ----------------------------------------------------------------------------- loading
def load_runs(root):
    runs = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name); fp = os.path.join(d, "log.jsonl")
        if not os.path.isfile(fp): continue
        log = []
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if line:
                try: log.append(json.loads(line))
                except json.JSONDecodeError: pass  # a run killed mid-write
        if not log: continue
        dp = os.path.join(d, "done.json"); done = None
        if os.path.isfile(dp):
            try: done = json.load(open(dp, encoding="utf-8"))
            except json.JSONDecodeError: pass
        args = (done or {}).get("args", {})
        f = log[-1]
        runs[name] = dict(name=name, log=log, final=f, done=done is not None, args=args,
                          bpb=f["val_bpb"], best=min(r["val_bpb"] for r in log), test=(done or {}).get("test_bpb"),
                          tput=f["bytes"] / f["train_s"] if f.get("train_s") else None,
                          key=tuple(sorted((k, v) for k, v in args.items() if k not in CFG_IGNORE)) if args else None)
    return runs


def load_leak(root):
    fp = os.path.join(root, "leak_test.txt")
    if not os.path.isfile(fp): return None, []
    lines = open(fp, encoding="utf-8", errors="replace").read().splitlines()
    if any("ALL PASS" in l for l in lines): return "pass", lines
    if any("FAIL" in l for l in lines): return "fail", lines
    return "unknown", lines


def load_bench(root):
    fp = os.path.join(root, "bench.txt")
    if not os.path.isfile(fp): return None
    rows = {}
    for line in open(fp, encoding="utf-8", errors="replace"):
        p = line.split()
        if len(p) >= 3 and p[0].isdigit() and p[1] in ("vanilla", "chunk"):
            L = int(p[0])
            try: rows.setdefault(L, {})[p[1]] = None if "OOM" in p else dict(params=float(p[2]), bps=float(p[3]), mem=float(p[4]))
            except (ValueError, IndexError): rows.setdefault(L, {})[p[1]] = None  # truncated line
    return rows or None


# ----------------------------------------------------------------------------- analysis helpers
def interp(log, xkey, x):
    pts = [(r[xkey], r["val_bpb"]) for r in log]
    if not pts or x < pts[0][0] or x > pts[-1][0]: return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1: return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def first_reach(log, xkey, target):
    pts = [(r[xkey], r["val_bpb"]) for r in log]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y1 <= target:
            return x1 if y0 == y1 or y0 <= target else x0 + (x1 - x0) * (y0 - target) / (y0 - y1)
    return None


def group_of(runs, name):
    """All finished runs with the same config as `name` except the seed."""
    r = runs.get(name)
    if not r or not r["key"]: return [r] if r else []
    return [x for x in runs.values() if x["key"] == r["key"]]


def stats(group):
    v = [r["bpb"] for r in group]
    if not v: return None
    sd = statistics.stdev(v) if len(v) > 1 else None
    return dict(mean=statistics.fmean(v), sd=sd, n=len(v), vals=v)


def find_cfg(runs, base, **changes):
    """Finished run whose args equal runs[base].args with `changes` applied (ignoring out/seed)."""
    b = runs.get(base)
    if not b or not b["args"]: return None
    want = {k: v for k, v in b["args"].items() if k not in CFG_IGNORE}; want.update(changes)
    key = tuple(sorted(want.items()))
    hits = [r for r in runs.values() if r["key"] == key and r["args"].get("seed", 0) == b["args"].get("seed", 0)]
    return hits[0] if hits else None


def lr_of(r): return r["args"].get("lr") if r["args"] else None


# ----------------------------------------------------------------------------- formatting
esc = html.escape
def f3(x): return "–" if x is None else f"{x:.3f}"
def f4(x): return "–" if x is None else f"{x:.4f}"
def sgn(x, d=4): return "–" if x is None else f"{x:+.{d}f}"
def pct(x): return "–" if x is None else f"{x*100:+.0f}%"
def num(x):
    if x is None: return "–"
    for u, s in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= u: return f"{x/u:.2f}{s}"
    return f"{x:.0f}"


STATUS = {"pass": ("✓", "Pass"), "fail": ("✕", "Fail"), "warn": ("!", "Caution"),
          "info": ("i", "Inconclusive"), "none": ("–", "Not run")}


def chip(status, label=None):
    icon, default = STATUS[status]
    return f'<span class="chip {status}"><span class="ic" aria-hidden="true">{icon}</span>{esc(label or default)}</span>'


def table(headers, rows, num_cols=()):
    h = "".join(f'<th class="{"n" if i in num_cols else ""}">{esc(c)}</th>' for i, c in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="{"n" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


# ----------------------------------------------------------------------------- report sections
class Report:
    def __init__(s, root, live=0):
        s.live = live; s.root = root; s.runs = load_runs(root); s.leak = load_leak(root); s.bench = load_bench(root)
        s.verdicts = []   # (status, title, sentence)
        s.sections = []   # html strings
        s.charts = {}     # id -> chart spec (rendered client side)
        s.text = []       # plain-text summary for the terminal

    def verdict(s, status, title, sentence):
        s.verdicts.append((status, title, sentence)); s.text.append(f"[{STATUS[status][1]:>12}] {title}: {sentence}")

    def section(s, title, body, sid):
        s.sections.append(f'<section id="{sid}"><h2>{esc(title)}</h2>{body}</section>')

    def missing(s, what, how):
        return f'<p class="muted">Not run yet: {esc(what)}. Run <code>{esc(how)}</code>.</p>'

    def series(s, name, slot, xkey, scale=1.0, skip0=True):
        r = s.runs.get(name)
        if not r: return None
        pts = [[p[xkey] * scale, p["val_bpb"]] for p in r["log"] if not (skip0 and p["step"] == 0)]
        return dict(name=name, slot=slot, pts=pts) if pts else None

    # -- 1. leak test
    def sec_leak(s):
        st, lines = s.leak
        if st is None:
            s.verdict("none", "Causality (leak test)", "runs/leak_test.txt not found; run run_all.sh (it saves the output).")
            s.section("1 · Causality (leak test)", s.missing("leak test output", "bash run_all.sh core"), "leak"); return
        if st == "pass":
            s.verdict("pass", "Causality (leak test)", "All causality, pooling-equivalence and trim checks passed, so gains below are not leakage.")
        elif st == "fail":
            s.verdict("fail", "Causality (leak test)", "At least one check FAILED. Every result below is untrustworthy until it passes.")
        else:
            s.verdict("warn", "Causality (leak test)", "Output found but no ALL PASS line (interrupted?). Re-run the leak test.")
        rows = []
        for l in lines:
            m = re.match(r"\[(.+?)\] max diff = (\S+)\s+->\s+(PASS|FAIL)", l.strip())
            if m: rows.append([esc(m.group(1)), esc(m.group(2)), chip("pass" if m.group(3) == "PASS" else "fail", m.group(3).title())])
        body = f"<p>{chip(st if st != 'unknown' else 'warn')} Perturbing future bytes must leave past logits unchanged.</p>"
        if rows: body += f"<details><summary>All {len(rows)} checks</summary>{table(['check', 'max diff', 'result'], rows, (1,))}</details>"
        s.section("1 · Causality (leak test)", body, "leak")

    # -- 2. primary
    def sec_primary(s):
        R = s.runs
        if "vanilla" not in R or "chunk_k4" not in R:
            s.verdict("none", "Primary: chunk_k4 vs vanilla", "needs runs/vanilla and runs/chunk_k4.")
            s.section("2 · Primary claim: better loss per unit compute", s.missing("vanilla and/or chunk_k4", "bash run_all.sh core"), "primary"); return
        V, C = R["vanilla"], R["chunk_k4"]
        # seed-aware groups (prefer the group that has extra seeds)
        vg = group_of(R, "vanilla_s1") if "vanilla_s1" in R else group_of(R, "vanilla")
        cg = group_of(R, "chunk_k4_s1") if "chunk_k4_s1" in R else group_of(R, "chunk_k4")
        vs, cs = stats(vg), stats(cg)
        gap = cs["mean"] - vs["mean"]
        if vs["n"] > 1 and cs["n"] > 1:
            se = math.sqrt(vs["sd"] ** 2 / vs["n"] + cs["sd"] ** 2 / cs["n"]); thr = max(NOISE_FLOOR, 2 * se)
            if gap < -thr: st, msg = "pass", f"chunk_k4 is better by {-gap:.4f} bpb (mean of {cs['n']} vs {vs['n']} seeds), above the noise threshold {thr:.4f}."
            elif gap > thr: st, msg = "fail", f"vanilla is better by {gap:.4f} bpb (mean of {vs['n']} vs {cs['n']} seeds), above the noise threshold {thr:.4f}."
            else: st, msg = "info", f"gap {gap:+.4f} bpb is within the noise threshold {thr:.4f} (2×SE or 0.01, whichever is larger)."
        else:
            se, thr = None, NOISE_FLOOR
            word = "better" if gap < 0 else "worse"
            st = "info" if abs(gap) < 3 * NOISE_FLOOR else ("pass" if gap < 0 else "fail")
            msg = f"chunk_k4 is {abs(gap):.4f} bpb {word} than vanilla at equal training time, from a single seed. Run the seeds phase before trusting it."
            if st != "info": st = "warn" if st == "pass" else "fail"
        s.verdict(st, "Primary: equal wall-clock", msg)

        # time-to-match and iso-FLOPs (seed-0 runs)
        target = V["bpb"]; t_reach = first_reach(C["log"], "train_s", target); Tv = V["final"]["train_s"]
        speed = (Tv / t_reach - 1) if t_reach else None
        if speed is None:
            s.verdict("fail" if gap > 0 else "info", "Primary: time to reach vanilla's final loss",
                      "chunk_k4 never reached vanilla's final loss within the budget.")
        else:
            s.verdict("pass" if speed >= SPEEDUP_TARGET else "warn", "Primary: time to reach vanilla's final loss",
                      f"chunk_k4 got there in {t_reach:.0f}s vs {Tv:.0f}s, i.e. {speed*100:.0f}% faster (spec target ≥{SPEEDUP_TARGET*100:.0f}%).")
        Fv, Fc = V["final"]["flops"], C["final"]["flops"]
        if Fc >= Fv:
            at, cb, vb = Fv, interp(C["log"], "flops", Fv), V["bpb"]
        else:
            at, cb, vb = Fc, C["bpb"], interp(V["log"], "flops", Fc)
        fl_gap = None if (cb is None or vb is None) else cb - vb
        if fl_gap is not None:
            s.verdict("pass" if fl_gap < -NOISE_FLOOR else ("fail" if fl_gap > NOISE_FLOOR else "info"), "Primary: equal FLOPs",
                      f"at {at/1e15:.1f} PFLOPs: chunk_k4 {cb:.4f} vs vanilla {vb:.4f} bpb ({fl_gap:+.4f}).")

        rows = [[esc(n), f4(R[n]["bpb"]), f4(R[n]["best"]), str(R[n]["final"]["step"]), num(R[n]["tput"]),
                 f'{R[n]["final"]["flops"]/1e15:.1f}', sgn(R[n]["bpb"] - V["bpb"])]
                for n in ("vanilla", "chunk_k4", "chunk_k4_fixed", "chunk_k4_deep") if n in R]
        seedrow = ""
        if vs["n"] > 1 or cs["n"] > 1:
            def ms(x): return f"{x['mean']:.4f} ± {x['sd']:.4f} (n={x['n']})" if x["sd"] is not None else f"{x['mean']:.4f} (n=1)"
            seedrow = f"<p>Across seeds: vanilla {ms(vs)} · chunk_k4 {ms(cs)} · gap <b>{gap:+.4f}</b> bpb.</p>"
        body = (f"<p>Negative Δ means lower bpb than vanilla (better). Every run had the same training-time budget, "
                f"so final bpb is the equal-wall-clock comparison.</p>{seedrow}"
                + table(["run", "final bpb", "best bpb", "steps", "bytes/s", "PFLOPs", "Δ vs vanilla"], rows, (1, 2, 3, 4, 5, 6))
                + '<div class="chart" id="c_time"></div><div class="chart" id="c_flops"></div>'
                + '<p class="note">chunk_k4_deep has 21.9M parameters vs vanilla 14.9M: it tests spending the saved FLOPs on depth, it is not like-for-like.</p>')
        order = [("vanilla", 1), ("chunk_k4", 2), ("chunk_k4_fixed", 3), ("chunk_k4_deep", 4)]
        s.charts["c_time"] = dict(title="Validation bits per byte vs training time", sub="Lower is better. Equal wall-clock budget.",
                                  xLabel="training time (s)", yLabel="val bpb",
                                  series=[x for x in (s.series(n, k, "train_s") for n, k in order) if x])
        s.charts["c_flops"] = dict(title="Validation bits per byte vs training compute", sub="Lower is better. Estimated FLOPs.",
                                   xLabel="training compute (PFLOPs)", yLabel="val bpb",
                                   series=[x for x in (s.series(n, k, "flops", 1e-15) for n, k in order) if x])
        s.section("2 · Primary claim: better loss per unit compute", body, "primary")

    # -- 3. control + boundary diagnostic + capacity
    def sec_structure(s):
        R = s.runs; body = ""
        if "chunk_k4" in R and "chunk_k4_fixed" in R:
            g = R["chunk_k4"]["bpb"] - R["chunk_k4_fixed"]["bpb"]
            if g < -NOISE_FLOOR: st, m = "pass", f"learned boundaries beat fixed-rate pooling by {-g:.4f} bpb, so the structure is helping."
            elif g > NOISE_FLOOR: st, m = "fail", f"fixed-rate pooling is better by {g:.4f} bpb; learned boundaries hurt."
            else: st, m = "info", f"learned vs fixed differ by {g:+.4f} bpb (< {NOISE_FLOOR}). Any gain over vanilla comes from compression, not learned structure."
            s.verdict(st, "Control: learned vs fixed boundaries", m)
            body += f"<p>{chip(st)} {esc(m)}</p>"
        else:
            s.verdict("none", "Control: learned vs fixed boundaries", "needs chunk_k4 and chunk_k4_fixed.")
            body += s.missing("chunk_k4_fixed", "bash run_all.sh core")
        f = R.get("chunk_k4", {}).get("final", {})
        if "p_space" in f:
            ratio = f["p_space"] / max(f["p_other"], 1e-9)
            st = "pass" if ratio >= 1.5 else ("warn" if ratio >= 1.15 else "info")
            m = (f"P(boundary after a space) = {f['p_space']:.3f} vs {f['p_other']:.3f} elsewhere ({ratio:.2f}×). "
                 + ("Boundaries line up with word breaks." if st == "pass" else "Weak or no alignment with word breaks."))
            s.verdict(st, "Diagnostic: do boundaries find words?", m)
            body += f"<p>{chip(st)} {esc(m)}</p>"
            traj = [[p["train_s"], p["p_space"] / max(p["p_other"], 1e-9)] for p in R["chunk_k4"]["log"] if "p_space" in p]
            if len(traj) > 1:
                s.charts["c_pspace"] = dict(title="Boundary alignment with spaces during training", sub="p_space / p_other; 1.0 means no preference.",
                                            xLabel="training time (s)", yLabel="ratio", series=[dict(name="chunk_k4", slot=2, pts=traj)], yZero=True)
                body += '<div class="chart" id="c_pspace"></div>'
        rows = []
        for n, r in R.items():
            if "overflow" in r["final"]:
                o = r["final"]["overflow"]
                rows.append([esc(n), f3(r["final"].get("used")), f3(o), f'{r["final"].get("slots", 0):.0f}',
                             chip("pass", "OK") if o < 0.01 else chip("warn", "Over capacity")])
        if rows:
            bad = [r[0] for r in rows if "Over capacity" in r[4]]
            if bad: s.verdict("warn", "Slot capacity", f"{len(bad)} run(s) push >1% of tokens past slot capacity; raise --slack: {', '.join(bad)}.")
            body += "<h3>Slot capacity</h3><p class='muted'>used = fraction of the slot budget filled; overflow = share of tokens past capacity (should be ≈0).</p>"
            body += table(["run", "used", "overflow", "slots", "status"], rows, (1, 2, 3))
        s.section("3 · Is the learned structure doing anything?", body, "structure")

    # -- 4. fairness: lr sweep + seeds
    def sec_fairness(s):
        R = s.runs; body = ""; spec = []
        def lr_family(base):  # seed-0 runs identical to `base` except for lr (found from saved args, not names)
            b = R.get(base)
            if not b or not b["args"]: return []
            ref = {k: v for k, v in b["args"].items() if k not in CFG_IGNORE | {"lr"}}
            return [r for r in R.values() if r["args"] and r["args"].get("seed", 0) == 0
                    and {k: v for k, v in r["args"].items() if k not in CFG_IGNORE | {"lr"}} == ref]
        have = {k: lr_family(k) for k in ("vanilla", "chunk_k4")}
        if all(len(v) >= 2 for v in have.values()):
            rows, best = [], {}
            for k, v in have.items():
                b = min(v, key=lambda r: r["bpb"]); best[k] = b
                for r in sorted(v, key=lr_of):
                    rows.append([esc(k), f"{lr_of(r):g}", f4(r["bpb"]), "best" if r is b else ""])
            vb, cb = best["vanilla"], best["chunk_k4"]
            g = cb["bpb"] - vb["bpb"]
            under = lr_of(vb) != lr_of(R["vanilla"]) if "vanilla" in R else False
            m = (f"best lr: vanilla {lr_of(vb):g}, chunk_k4 {lr_of(cb):g}. Best vs best: {g:+.4f} bpb (chunk − vanilla)."
                 + (" The core comparison used a non-optimal lr for vanilla, so prefer this best-vs-best number." if under else ""))
            st = "pass" if g < -NOISE_FLOOR else ("fail" if g > NOISE_FLOOR else "info")
            s.verdict(st, "Fair baseline: tuned lr for both", m)
            body += f"<p>{chip(st)} {esc(m)}</p>" + table(["model", "lr", "final bpb", ""], rows, (1, 2))
            s.charts["c_lr"] = dict(title="Learning-rate sweep", sub="Final val bpb per learning rate; lower is better.",
                                    xLabel="learning rate", yLabel="final val bpb", xLog=True, ticksAtData=True, markers=True,
                                    series=[dict(name=k, slot=1 if k == "vanilla" else 2, pts=[[lr_of(r), r["bpb"]] for r in sorted(v, key=lr_of)])
                                            for k, v in have.items()])
            body += '<div class="chart" id="c_lr"></div>'
            for base in ("vanilla", "chunk_k4"):
                for sd in ("_s1", "_s2"):
                    if base + sd in R and lr_of(R[base + sd]) != lr_of(best[base]):
                        spec.append(f"{base}{sd} used lr {lr_of(R[base + sd]):g} but the best lr for {base} is {lr_of(best[base]):g}")
        else:
            s.verdict("none", "Fair baseline: tuned lr for both", "lr sweep not run.")
            body += s.missing("lr sweep", "bash run_all.sh lr")
        body += "<h3>Seed-to-seed noise</h3>"
        groups = {}
        for r in R.values():
            if r["key"]: groups.setdefault(r["key"], []).append(r)
        multi = [sorted(g, key=lambda r: r["args"].get("seed", 0)) for g in groups.values() if len(g) > 1]
        if multi:
            rows = []
            for g in multi:
                st_ = stats(g)
                rows.append([esc(", ".join(r["name"] for r in g)), str(st_["n"]), f4(st_["mean"]), f4(st_["sd"]),
                             chip("pass", "≤ 0.01") if st_["sd"] <= NOISE_FLOOR else chip("warn", "> 0.01")])
            worst = max(stats(g)["sd"] for g in multi)
            s.verdict("pass" if worst <= NOISE_FLOOR else "warn", "Seed noise",
                      f"largest seed-to-seed std is {worst:.4f} bpb (README assumes ~0.01).")
            body += table(["runs (same config)", "n", "mean bpb", "std", ""], rows, (1, 2, 3))
        else:
            body += s.missing("extra seeds", "LR_V=<best> LR_C=<best> bash run_all.sh seeds")
        for w in spec: s.verdict("warn", "Seed runs use a different lr", w + "; re-run seeds with LR_V/LR_C set to the best lr.")
        s.section("4 · Fairness: learning rate and seed noise", body, "fairness")

    # -- 5. scaling
    def sec_scaling(s):
        R = s.runs; body = ""
        if s.bench:
            rows, ratios = [], []
            for L in sorted(s.bench):
                v, c = s.bench[L].get("vanilla"), s.bench[L].get("chunk")
                ratio = c["bps"] / v["bps"] if v and c else None
                if ratio: ratios.append((L, ratio))
                rows.append([str(L), num(v["bps"]) if v else "OOM", num(c["bps"]) if c else "OOM",
                             f"{ratio:.2f}×" if ratio else "–", f'{v["mem"]:.2f} / {c["mem"]:.2f}' if v and c else "–"])
            if len(ratios) >= 2:
                grows = all(b[1] >= a[1] * 0.98 for a, b in zip(ratios, ratios[1:])) and ratios[-1][1] > ratios[0][1]
                m = (f"chunk throughput advantage goes from {ratios[0][1]:.2f}× at L={ratios[0][0]} to {ratios[-1][1]:.2f}× at L={ratios[-1][0]}"
                     + (", growing with context length." if grows else ", not growing steadily with context length."))
                s.verdict("pass" if grows else "warn", "Secondary: throughput vs context length (bench)", m)
                body += f"<p>{chip('pass' if grows else 'warn')} {esc(m)}</p>"
            body += table(["L", "vanilla bytes/s", "chunk bytes/s", "chunk ÷ vanilla", "peak mem GB (v / c)"], rows, (0, 1, 2, 3, 4))
            s.charts["c_bench"] = dict(title="Training throughput vs context length", sub="Param-matched configs; higher is better.",
                                       xLabel="context length L (bytes)", yLabel="bytes / s", xLog=True, ticksAtData=True, markers=True, yZero=True,
                                       series=[dict(name=n, slot=k, pts=[[L, s.bench[L][n]["bps"]] for L in sorted(s.bench) if s.bench[L].get(n)])
                                               for n, k in (("vanilla", 1), ("chunk", 2))])
            body += '<div class="chart" id="c_bench"></div>'
        else:
            s.verdict("none", "Secondary: throughput vs context length (bench)", "runs/bench.txt not found.")
            body += s.missing("bench", "bash run_all.sh core")
        body += "<h3>Quality gap at L=2048 vs L=1024</h3>"
        if "vanilla_L2048" in R and "chunk_k4_L2048" in R:
            g2 = R["chunk_k4_L2048"]["bpb"] - R["vanilla_L2048"]["bpb"]
            v1 = find_cfg(R, "vanilla_L2048", L=1024, batch=16); c1 = find_cfg(R, "chunk_k4_L2048", L=1024, batch=16)
            if v1 and c1:
                g1 = c1["bpb"] - v1["bpb"]; widen = g2 < g1 - NOISE_FLOOR
                m = (f"gap (chunk − vanilla) is {g1:+.4f} bpb at L=1024 ({c1['name']} vs {v1['name']}) and {g2:+.4f} at L=2048: "
                     + ("the chunk advantage widens with context." if widen else "no clear widening."))
                s.verdict("pass" if widen else "info", "Secondary: quality gap vs context length", m)
                body += f"<p>{chip('pass' if widen else 'info')} {esc(m)}</p>"
            else:
                body += f"<p>Gap at L=2048: <b>{g2:+.4f}</b> bpb. No L=1024 run with identical settings (lr) was found to compare against.</p>"
                s.verdict("info", "Secondary: quality gap vs context length", f"gap at L=2048 is {g2:+.4f} bpb; no matching L=1024 pair found.")
            body += table(["run", "L", "final bpb", "bytes/s"],
                          [[esc(n), str(R[n]["args"].get("L", "?")), f4(R[n]["bpb"]), num(R[n]["tput"])] for n in ("vanilla_L2048", "chunk_k4_L2048")], (1, 2, 3))
        else:
            s.verdict("none", "Secondary: quality gap vs context length", "context phase not run.")
            body += s.missing("L=2048 runs", "bash run_all.sh context")
        s.section("5 · Secondary claim: does the advantage grow with context?", body, "scaling")

    # -- 6. ablations
    def sec_ablate(s):
        R = s.runs
        names = [n for n in ("chunk_k2", "chunk_k4", "chunk_k8", "chunk_k4_nloc2", "chunk_k4_ksz9", "chunk_k4_deep") if n in R]
        if len([n for n in names if n not in ("chunk_k4", "chunk_k4_deep")]) == 0:
            s.section("6 · Ablations", s.missing("ablations", "bash run_all.sh ablate"), "ablate"); return
        ref = R.get("chunk_k4"); van = R.get("vanilla")
        rows = []
        for n in names:
            r = R[n]; a = r["args"]
            rows.append([esc(n), str(a.get("k", "?")), str(a.get("n_loc", "?")), str(a.get("ksz", "?")), f4(r["bpb"]),
                         sgn(r["bpb"] - ref["bpb"]) if ref else "–", sgn(r["bpb"] - van["bpb"]) if van else "–", num(r["tput"]),
                         f3(r["final"].get("overflow"))])
        best = min((R[n] for n in names), key=lambda r: r["bpb"])
        s.verdict("info", "Ablations", f"best chunk variant is {best['name']} at {best['bpb']:.4f} bpb"
                  + (f" ({best['bpb'] - van['bpb']:+.4f} vs vanilla)." if van else "."))
        body = ("<p>Δ columns are final bpb differences; negative is better. Check the lr column of the fairness section: "
                "ablations use LR_C from when they ran.</p>"
                + table(["run", "k", "n_loc", "ksz", "final bpb", "Δ vs chunk_k4", "Δ vs vanilla", "bytes/s", "overflow"], rows, (1, 2, 3, 4, 5, 6, 7, 8)))
        s.section("6 · Ablations: compression ratio and local path", body, "ablate")

    def curves_all(s):
        """Every run's val bpb vs time; colors follow run creation order so they never change as runs are added."""
        order = sorted(s.runs, key=lambda n: os.path.getctime(os.path.join(s.root, n)))[-8:]
        ser = []
        for i, n in enumerate(order):
            x = s.series(n, i + 1, "train_s")
            if x:
                if not s.runs[n]["done"]: x["name"] += " (running)"
                ser.append(x)
        s.charts["c_all"] = dict(title="Validation bits per byte vs training time, all runs",
                                 sub="Lower is better. The newest 8 runs; hover for values.", xLabel="training time (s)", yLabel="val bpb", series=ser)
        return '<div class="chart" id="c_all"></div>'

    def sec_live(s):
        running = [n for n, r in s.runs.items() if not r["done"]]
        lines = "".join(f"<li><b>{esc(n)}</b>: {r['final']['train_s']:.0f}s of {r['args'].get('time_budget', 1200) if r['args'] else 1200:.0f}s budget, "
                        f"val bpb {r['bpb']:.4f}" + (f", slots {r['final']['slots']:.0f}" if "slots" in r["final"] else "") + "</li>"
                        for n, r in s.runs.items() if not r["done"])
        body = (f"<p>{chip('info', 'Live')} Rebuilt every {s.live}s; this page reloads itself. "
                + ("Running now:</p><ul>" + lines + "</ul>" if running else "No run in progress.</p>") + s.curves_all())
        s.section("Live: all runs", body, "live")

    # -- 7. all runs
    def sec_all(s):
        rows = [[esc(n), esc(str(r["args"].get("model", "?"))), str(r["args"].get("layers", "?")), f'{lr_of(r) or "?"}',
                 str(r["args"].get("seed", "?")), str(r["args"].get("L", "?")), f4(r["bpb"]), f4(r["best"]), str(r["final"]["step"]),
                 f4(r["test"]), f'{r["final"]["train_s"]:.0f}', num(r["tput"]), "" if r["done"] else chip("warn", "Unfinished")]
                for n, r in s.runs.items()]
        s.section("7 · All runs", table(["run", "model", "layers", "lr", "seed", "L", "final val bpb", "best val bpb", "steps", "TEST bpb", "train s", "bytes/s", ""],
                                        rows, (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)) + ("" if s.live else s.curves_all()), "all")

    def build(s):
        if not s.runs and s.leak[0] is None and not s.bench:
            raise SystemExit(f"nothing to report in {s.root}/ (run bash run_all.sh first)")
        for f in ([s.sec_live] if s.live else []) + [s.sec_leak, s.sec_primary, s.sec_structure, s.sec_fairness, s.sec_scaling, s.sec_ablate, s.sec_all]: f()
        unfinished = [n for n, r in s.runs.items() if not r["done"]]
        if unfinished: s.verdict("warn", "Unfinished runs", f"{', '.join(unfinished)} have no done.json (interrupted?); their numbers are partial.")
        return s

    def html(s):
        order = {"fail": 0, "warn": 1, "pass": 2, "info": 3, "none": 4}
        vrows = "".join(f'<li class="v">{chip(st)}<div><b>{esc(t)}</b><span>{esc(m)}</span></div></li>'
                        for st, t, m in sorted(s.verdicts, key=lambda v: order[v[0]]))
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        nfin = sum(r["done"] for r in s.runs.values())
        data = json.dumps(s.charts).replace("</", "<\\/")
        page = TEMPLATE if not s.live else TEMPLATE.replace("<title>", f'<meta http-equiv="refresh" content="{int(s.live)}"><title>', 1)
        return (page.replace("{{STAMP}}", esc(stamp)).replace("{{ROOT}}", esc(os.path.abspath(s.root)))
                .replace("{{NRUNS}}", f"{nfin} finished run{'s' if nfin != 1 else ''}")
                .replace("{{VERDICTS}}", vrows).replace("{{SECTIONS}}", "".join(s.sections)).replace("{{DATA}}", data))


# ----------------------------------------------------------------------------- page template
TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Soft-chunk Transformer: experiment report</title>
<style>
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);
 --s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
 --good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;--info:#666666;--good-text:#006c10}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--info:#9c9c9c;--good-text:#53c556}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--info:#9c9c9c;--good-text:#53c556}
*{box-sizing:border-box}
body{margin:0;font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh}
main{max-width:980px;margin:0 auto;padding:40px 24px 80px}
header{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;margin-bottom:28px}
h1{font-size:26px;line-height:1.2;margin:0 0 6px;text-wrap:balance}
h2{font-size:19px;margin:0 0 12px}
h3{font-size:15px;margin:22px 0 8px}
.muted,.sub,.note{color:var(--text-secondary)}
.note{font-size:13px}
section,.summary{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:22px 24px;margin:0 0 18px}
.summary h2{margin-bottom:14px}
ul.vl{list-style:none;margin:0;padding:0;display:grid;gap:10px}
li.v{display:grid;grid-template-columns:128px 1fr;gap:12px;align-items:start}
li.v b{display:block;font-weight:600}
li.v span{color:var(--text-secondary)}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:600;padding:2px 9px 2px 3px;border-radius:999px;
 border:1px solid var(--border);white-space:nowrap;color:var(--text-primary)}
.chip .ic{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;font-size:11px;color:#fff}
.chip.pass .ic{background:var(--good)} .chip.fail .ic{background:var(--critical)}
.chip.warn .ic{background:var(--warning);color:#0b0b0b} .chip.info .ic{background:var(--info)} .chip.none .ic{background:var(--axis);color:var(--text-primary)}
.tw{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{color:var(--text-secondary);font-weight:600;font-size:12.5px}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
code{font:13px ui-monospace,Consolas,monospace;background:var(--page);padding:1px 5px;border-radius:4px}
details summary{cursor:pointer;color:var(--text-secondary);margin-top:8px}
button.theme{font:inherit;font-size:13px;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);border-radius:8px;padding:6px 10px;cursor:pointer}
.chart{margin:18px 0 6px;position:relative}
.chart .ct{font-weight:600}
.chart .cs{color:var(--text-secondary);font-size:13px;margin-bottom:6px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--text-secondary);margin:4px 0 2px}
.legend i{display:inline-block;width:14px;height:2px;border-radius:1px;vertical-align:middle;margin-right:6px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart svg:focus{outline:2px solid var(--s1);outline-offset:4px;border-radius:4px}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
 box-shadow:0 4px 16px rgba(0,0,0,.12);padding:8px 10px;font-size:12.5px;min-width:150px;display:none;z-index:2}
.tip .tx{color:var(--text-secondary);margin-bottom:4px}
.tip .row{display:flex;align-items:center;gap:8px;white-space:nowrap}
.tip .row i{width:12px;height:2px;border-radius:1px;flex:none}
.tip .row b{font-variant-numeric:tabular-nums;min-width:52px}
.tip .row span{color:var(--text-secondary)}
@media (max-width:640px){li.v{grid-template-columns:1fr}header{flex-direction:column}}
</style></head>
<body class="viz-root"><main>
<header><div><h1>Soft-chunk Transformer vs vanilla: experiment report</h1>
<div class="muted">{{NRUNS}} · generated {{STAMP}} from <code>{{ROOT}}</code></div></div>
<button class="theme" id="theme" type="button">Toggle theme</button></header>
<div class="summary"><h2>Verdicts</h2><ul class="vl">{{VERDICTS}}</ul>
<p class="note" style="margin:14px 0 0">Thresholds: gaps under 0.01 bpb (or 2× the seed standard error) count as noise; the speed target is ≥15% (SPEC.md).
Single-seed results are preliminary.</p></div>
{{SECTIONS}}
</main>
<script type="application/json" id="chart-data">{{DATA}}</script>
<script>
(() => {
const NS = "http://www.w3.org/2000/svg";
if (/^#(light|dark)$/.test(location.hash)) document.documentElement.dataset.theme = location.hash.slice(1);
const specs = JSON.parse(document.getElementById("chart-data").textContent);
const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const fmt = v => { const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(a >= 1e10 ? 0 : 1) + "G"; if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "k"; if (a > 0 && a < 0.01) return Number(v.toPrecision(2)).toExponential();
  return +v.toFixed(3) + ""; };
function niceTicks(lo, hi, n) { const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const t = []; for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) t.push(+v.toFixed(10)); return t; }

function draw(box, spec) {
  box.textContent = "";
  const head = document.createElement("div");
  const t = document.createElement("div"); t.className = "ct"; t.textContent = spec.title; head.appendChild(t);
  const s = document.createElement("div"); s.className = "cs"; s.textContent = spec.sub || ""; head.appendChild(s);
  const series = spec.series.filter(x => x.pts.length);
  if (series.length > 1) { const lg = document.createElement("div"); lg.className = "legend";
    series.forEach(x => { const it = document.createElement("span"); const k = document.createElement("i");
      k.style.background = `var(--s${x.slot})`; it.appendChild(k); it.appendChild(document.createTextNode(x.name)); lg.appendChild(it); });
    head.appendChild(lg); }
  box.appendChild(head);
  if (!series.length) { const p = document.createElement("p"); p.className = "muted"; p.textContent = "No data yet."; box.appendChild(p); return; }

  const W = Math.max(box.clientWidth, 320), H = 300, lab = series.length <= 4;
  const m = { l: 58, r: lab ? 128 : 16, t: 10, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  const xs = series.flatMap(x => x.pts.map(p => p[0])), ys = series.flatMap(x => x.pts.map(p => p[1]));
  const tx = spec.xLog ? Math.log10 : v => v;
  let x0 = Math.min(...xs), x1 = Math.max(...xs);
  if (x0 === x1) { x0 -= spec.xLog ? x0 * .5 : 1; x1 += spec.xLog ? x1 : 1; }
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (!spec.markers && !spec.yZero) {  // curves: drop the early transient so the end of training is readable
    const tail = series.flatMap(x => x.pts.slice(Math.min(2, x.pts.length - 1)).map(p => p[1])); y1 = Math.max(...tail); }
  if (spec.yZero) y0 = Math.min(0, y0);
  const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.05 || 1; y1 += pad; if (!spec.yZero) y0 -= pad;
  const X = v => m.l + (tx(v) - tx(x0)) / ((tx(x1) - tx(x0)) || 1) * pw, Y = v => m.t + (1 - (v - y0) / ((y1 - y0) || 1)) * ph;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0",
    "aria-label": `${spec.title}. ${spec.xLabel} vs ${spec.yLabel}. Use left and right arrow keys to read values.` }, box);
  const cid = "clip" + Math.random().toString(36).slice(2);
  el("rect", { x: m.l, y: m.t, width: pw, height: ph }, el("clipPath", { id: cid }, el("defs", {}, svg)));
  const yt = niceTicks(y0, y1, 5);
  yt.forEach(v => { el("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 }, svg);
    const tt = el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", "font-size": 11.5, fill: "var(--text-secondary)",
      style: "font-variant-numeric:tabular-nums" }, svg); tt.textContent = fmt(v); });
  const xt = spec.ticksAtData ? [...new Set(xs)].sort((a, b) => a - b) : niceTicks(x0, x1, Math.max(3, Math.floor(pw / 90)));
  xt.forEach(v => { const tt = el("text", { x: X(v), y: m.t + ph + 18, "text-anchor": "middle", "font-size": 11.5, fill: "var(--text-secondary)",
      style: "font-variant-numeric:tabular-nums" }, svg); tt.textContent = fmt(v); });
  el("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, stroke: "var(--axis)", "stroke-width": 1 }, svg);
  const xl = el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: "var(--text-secondary)" }, svg); xl.textContent = spec.xLabel;
  const yl = el("text", { x: 14, y: m.t + ph / 2, "text-anchor": "middle", "font-size": 12, fill: "var(--text-secondary)",
    transform: `rotate(-90 14 ${m.t + ph / 2})` }, svg); yl.textContent = spec.yLabel;

  const g = el("g", { "clip-path": `url(#${cid})` }, svg);
  series.forEach(x => {
    el("path", { d: x.pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(""), fill: "none",
      style: `stroke:var(--s${x.slot})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
    if (spec.markers || x.pts.length === 1) x.pts.forEach(p => el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4.5,
      style: `fill:var(--s${x.slot});stroke:var(--surface-1)`, "stroke-width": 2 }, g));
  });
  if (lab) {  // direct end labels, nudged apart so they never collide
    const ends = series.map(x => ({ x, y: Y(Math.min(Math.max(x.pts[x.pts.length - 1][1], y0), y1)) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
    const over = ends.length ? ends[ends.length - 1].y - (m.t + ph) : 0; if (over > 0) ends.forEach(e => e.y -= over);
    ends.forEach(e => { const lx = m.l + pw + 8;
      el("line", { x1: lx, x2: lx + 10, y1: e.y, y2: e.y, style: `stroke:var(--s${e.x.slot})`, "stroke-width": 2, "stroke-linecap": "round" }, svg);
      const tt = el("text", { x: lx + 15, y: e.y + 4, "font-size": 12, fill: "var(--text-primary)" }, svg); tt.textContent = e.x.name; });
  }

  // hover / keyboard layer: crosshair snaps to the nearest x; one tooltip lists every series
  const ux = [...new Set(xs)].sort((a, b) => a - b);
  const cross = el("line", { y1: m.t, y2: m.t + ph, stroke: "var(--text-secondary)", "stroke-width": 1, visibility: "hidden" }, svg);
  const dots = series.map(x => el("circle", { r: 4, style: `fill:var(--s${x.slot});stroke:var(--surface-1)`, "stroke-width": 2, visibility: "hidden" }, svg));
  const tip = document.createElement("div"); tip.className = "tip"; box.appendChild(tip);
  let cur = -1;
  function show(i) {
    cur = i; const xv = ux[i], px = X(xv); cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    tip.textContent = ""; const h = document.createElement("div"); h.className = "tx"; h.textContent = `${spec.xLabel}: ${fmt(xv)}`; tip.appendChild(h);
    const rows = series.map((x, j) => { let best = null;
      x.pts.forEach(p => { if (!best || Math.abs(tx(p[0]) - tx(xv)) < Math.abs(tx(best[0]) - tx(xv))) best = p; });
      const d = dots[j]; d.setAttribute("cx", X(best[0])); d.setAttribute("cy", Y(best[1]));
      d.setAttribute("visibility", best[1] >= y0 && best[1] <= y1 ? "visible" : "hidden"); return { x, v: best[1] }; });
    rows.sort((a, b) => b.v - a.v).forEach(r => { const row = document.createElement("div"); row.className = "row";
      const k = document.createElement("i"); k.style.background = `var(--s${r.x.slot})`;
      const b = document.createElement("b"); b.textContent = fmt(r.v); const n = document.createElement("span"); n.textContent = r.x.name;
      row.append(k, b, n); tip.appendChild(row); });
    tip.style.display = "block";
    const scale = svg.getBoundingClientRect().width / W, left = px * scale + svg.offsetLeft;
    const tw = tip.offsetWidth; tip.style.left = (left + 14 + tw > box.clientWidth ? left - tw - 14 : left + 14) + "px";
    tip.style.top = (svg.offsetTop + m.t * scale) + "px";
  }
  function hide() { cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); tip.style.display = "none"; }
  svg.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    if (px < m.l - 10 || px > m.l + pw + 10) return hide();
    let bi = 0; ux.forEach((v, i) => { if (Math.abs(X(v) - px) < Math.abs(X(ux[bi]) - px)) bi = i; }); show(bi); });
  svg.addEventListener("pointerleave", hide); svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", e => { if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault();
    show(Math.max(0, Math.min(ux.length - 1, (cur < 0 ? 0 : cur + (e.key === "ArrowRight" ? 1 : -1))))); } if (e.key === "Escape") hide(); });

  // table view: every plotted value, reachable without hovering
  const det = document.createElement("details"); const sm = document.createElement("summary"); sm.textContent = "Data table"; det.appendChild(sm);
  const tw = document.createElement("div"); tw.className = "tw"; const tb = document.createElement("table");
  const hr = tb.createTHead().insertRow(); [spec.xLabel, ...series.map(x => x.name)].forEach((c, i) => { const th = document.createElement("th");
    th.textContent = c; if (i) th.className = "n"; hr.appendChild(th); });
  const body = tb.createTBody();
  ux.forEach(xv => { const r = body.insertRow(); const c0 = r.insertCell(); c0.textContent = fmt(xv);
    series.forEach(x => { const p = x.pts.find(q => q[0] === xv); const c = r.insertCell(); c.className = "n"; c.textContent = p ? p[1].toFixed(4) : ""; }); });
  tw.appendChild(tb); det.appendChild(tw); box.appendChild(det);
}
const render = () => { for (const id in specs) { const b = document.getElementById(id); if (b) draw(b, specs[id]); } };
render(); let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(render, 120); });
document.getElementById("theme").addEventListener("click", () => { const r = document.documentElement;
  const dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  r.dataset.theme = dark ? "light" : "dark"; });
})();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", type=int, default=0, metavar="SECONDS", help="live mode: auto-reload page every SECONDS, live chart first")
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default=None, help="default: <runs>/report.html")
    a = ap.parse_args()
    if not os.path.isdir(a.runs): raise SystemExit(f"{a.runs}/ not found; run bash run_all.sh first")
    rep = Report(a.runs, a.live).build()
    out = a.out or os.path.join(a.runs, "report.html")
    open(out, "w", encoding="utf-8").write(rep.html())
    print("\n".join(rep.text)); print(f"\nreport written to {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
