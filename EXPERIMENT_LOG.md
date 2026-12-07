# Experiment log

One entry per change. Each entry records what we changed, why, the result, and what we learned.
All runs use enwik8, a 20-minute training budget, the RTX 3050 laptop, seed 0, and lr 1.5e-3 unless stated.
Metric: validation bits per byte (bpb), lower is better. Results are never deleted; see `runs/`.

## Scoreboard

| # | run | change vs previous | params | final bpb | Δ vs vanilla | status |
|---|---|---|---|---|---|---|
| 0 | vanilla | baseline Transformer, 8 layers | 14.9M | **1.478** | 0 | reference |
| 1 | chunk_k4 | learned soft chunking (k=4), 6 backbone layers | 14.6M | 1.800 | +0.322 | ✕ worse |
| 2 | chunk_k4_fixed | same, fixed 4-byte chunks (control) | 14.6M | 1.597 | +0.119 | ✕ worse |
| 3 | v1b_lam30 | #1 + boundary penalty ×30 | 14.6M | 1.627 | +0.149 | ✓ collapse fixed, still behind fixed |
| 4 | v1b_fixed_loc | #2 + local path 2 blocks, kernel 9 | 17.7M | 1.601 | +0.123 | = no gain at equal time |
| 5 | v1b_lam30_loc | #3 + #4 combined | 17.7M | 1.621 | +0.143 | = small gain over #3 |
| 6 | v2_swa32 | #2 with sliding-window attention local path (w=32) | 15.2M | 1.620 | +0.142 | = same ceiling |
| 7 | v2_swa64 | same, w=64 (first run with test score: 1.630) | 15.2M | 1.626 | +0.148 | = same ceiling |
| 8 | v3d_dec3_back4 | #6 with 2 layers moved backbone → byte decoder | 15.2M | 1.608 (test 1.608) | +0.130 | ≈ small gain, not the bottleneck |
| 9 | v3d_nochunk | #6 with the chunk path switched off (local only) | 15.2M | 1.661 (test 1.673) | +0.183 | diagnostic: backbone adds only ~0.05 |
| 10 | v3d_dec3_back6 | 3 decoder layers + 6 backbone layers | 18.8M | 1.621 (test 1.625) | +0.143 | ✕ bigger, slower, no gain |

| 11 | v3_vanilla_20m | vanilla retrained (reproducibility check) | 14.9M | 1.4785 (test 1.448) | 0 | ✓ noise ≈ 0.001 |
| 12 | v3_x2 / x8 / x32 / xall | #8 with bytes cross-attending to 2 / 8 / 32 / all slots | 15.4M | 1.618 / 1.616 / 1.632 / 1.617 | +0.14 | = retrieval width doesn't matter |
| 13 | v3_vanilla_60m | vanilla, 60 min | 14.9M | **1.320 (test 1.299)** | — | 60-min reference |
| 14 | v3_x8_60m | best v3, 60 min | 15.4M | 1.491 (test 1.506) | +0.171 vs #13 | ✕ gap grows; no long-range memory |

| 15 | v4_g1 / v4_g2 | v3_x8 with last 1 / 2 decoder blocks full attention | 15.4M | 1.436 / 1.436 (test 1.408) | −0.043 | ✓ beats vanilla at 20 min |
| 16 | v4_g1_nochunk | #15 with chunk path off (control) | 15.4M built, **7.5M active** (4 blocks) | **1.402 (test 1.377)** | **−0.077** | ✓ best so far; chunks not needed |
| 17 | v4_g2_60m | #15 g2, 60 min | 15.4M | 1.325 (test 1.306) | +0.005 vs #13 | = near-tie with vanilla_60m, 9% fewer FLOPs |
| 19 | v5_vanilla4_60m | vanilla, 4 layers (control) | 7.5M | 1.322 (test 1.303) | +0.002 vs #13 | control: depth not the win |
| 20 | **v5_lg8_60m** | 8 blocks, local + global (3:1), no chunks | 15.1M | **1.296 (test 1.276)** | **−0.024 vs #13** | ✓✓ new baseline B1 |
| 18 | v4_g1_nochunk_60m | #16, 60 min (3 window-32 + 1 global block) | 7.5M active | **1.312 (test 1.291)** | **−0.008 vs #13** | ✓ beats vanilla_60m (narrowly), half the size |

**Best model overall: #20 v5_lg8 (8 blocks, 3:1 local:global attention): test 1.276 vs vanilla's 1.299 at 60 min, same size and speed. This is the baseline B1 for new ideas.**

**Best chunk model at 20 min: #8 v3d_dec3_back4 (1.608), still 0.13 bpb behind vanilla. At 60 min the gap is 0.17, and capability tests show no memory beyond the 32-byte window.**

---

## v1 — 2026-11-30: soft chunking vs vanilla (runs 0–2)

**Setup fixes before running.** These came out of a code review:
- The bench now measures the trained configs (it compared a different model before).
- Pooling is now O(L) instead of O(L²): sparse, and verified identical to the dense version.
- Unread slots are trimmed before the backbone.
- Training refuses to run without a GPU.
- The leak test was extended and mutation-tested. Result: ALL PASS, so no gain or loss below comes from information leakage.

**Speed (bench, param-matched).** Chunk trains 2.1× faster at L=512, 2.2× at 1024, 2.4× at 2048 and 2.9× at 4096, and uses about half the GPU memory (1.8 vs 3.2 GB peak).
→ The efficiency side of the idea works, and the advantage grows with context length as the spec predicted.

**Quality.** Both chunk models lost to vanilla, despite 2.5–2.9× more training steps in the same time.

**What went wrong:**
1. **Boundary collapse (run 1).** The learned boundary rate drifted from 1/4 to about 1/19 (p = 0.055 vs target 0.25). The rate penalty (lam = 1) was too weak. Boundaries also avoided spaces almost entirely (p_space = 0.0001), the opposite of the hypothesis. Training was unstable late on.
2. **Compression cost (run 2).** Even with well-behaved fixed chunks, the model is 0.12 bpb behind.
   - Suspected cause: the newest ~6 bytes reach each prediction only through two small conv layers (about 9 bytes of receptive field in total).

**Lessons.**
- Learned boundaries need a hard or strong rate constraint.
- The local path, which carries the recent bytes, is the suspected bottleneck.

## v1b — 2026-11-30: fixing the two failure modes (runs 3–5)

**Hypotheses:**
- (a) A stronger rate penalty stops the collapse, and learned boundaries then beat fixed ones.
- (b) A stronger local path closes most of the gap to vanilla.

### Results

| run | final bpb | steps | bytes/s | slots used | P(boundary after space / elsewhere) |
|---|---|---|---|---|---|
| chunk_k4 (v1, lam 1) | 1.800 | 9,480 | 129k | 88 of 320 | 0.000 / 0.055 |
| v1b_lam30 | 1.627 | 7,897 | 108k | 254 | 0.231 / 0.246 |
| chunk_k4_fixed (v1) | 1.597 | 8,093 | 110k | 255 | fixed |
| v1b_fixed_loc | 1.601 | 5,603 | 76k | 255 | fixed |
| v1b_lam30_loc | 1.621 | 5,489 | 75k | 256 | 0.242 / 0.250 |

**Hypothesis (a): partly confirmed.**
- The stronger penalty fixed the collapse: 254 slots instead of 88, and 0.17 bpb better than v1 learned.
- But the learned boundaries are now essentially uniform (0.23 vs 0.25), with **no word alignment**. They're still 0.03 worse than plain fixed chunks.
- So the free sigmoid boundary learns nothing useful about structure. It only does harm when unconstrained.

**Hypothesis (b): not confirmed at equal time, but promising per byte.**
- A stronger local path made each step ~30% slower (76k vs 110k bytes/s). It ran fewer steps and ended level with plain fixed chunks (1.601 vs 1.597).
- Compared at **equal training data**, it's clearly better:
  - fixed_loc 1.601 vs fixed 1.656 at 92M bytes (−0.055)
  - lam30_loc 1.621 vs lam30 1.690 at 90M bytes (−0.068)
- *Caveat:* the comparison point is the end of one run (learning rate fully decayed) vs the middle of the other, which overstates the gain somewhat.
- So recent-byte detail does matter. Convolution is just an expensive way to provide it.

**The big picture: the chunk model learns much less per byte than vanilla.**
- At the same 54M bytes seen, fixed chunks are at 1.772 vs vanilla's 1.478.
- Its ~2.5× speed only buys back part of that gap. To win, it needs to learn far more per byte, not just run faster.

### Lessons
1. The free learned boundaries are a dead end in this form: they either collapse or go uniform. They need a real signal: next-byte entropy (as in Byte Latent Transformer), or boundaries trained to predict something.
2. Access to recent bytes is the main quality lever, but it must be cheap. A small local attention window over recent bytes is the natural candidate.
3. The fair goal for v2 is more learning per byte at similar speed. Depth over chunks (backlog) helps only after 1 and 2.

### Suggested v2 order
1. Local sliding-window attention (e.g. 32–64 bytes) replacing the conv local path, with fixed chunks.
2. Then spend the saved compute on backbone depth (6 → 10 → 16 layers) at equal time.
3. Then revisit learned boundaries with an entropy signal.

## v2 — 2026-11-30: sliding-window local attention, then depth, then 60 minutes (script: `run_v2.sh`)

**What changed.** New option `--local attn` replaces the two conv local blocks with transformer blocks that use **causal sliding-window attention**: each byte attends to its last w bytes, so recent bytes can be copied exactly.
- Implemented as blocked attention in plain PyTorch. `flex_attention` needs Triton, which is unreliable on Windows.
- Tests added: the blocked version equals full attention with a band mask (diff about 1e-16, values and gradients), and the leak tests pass with it. A deliberately leaky mask (one position of look-ahead) is caught.
- Cost: 15.2M params (vanilla 14.9M, so param-matched). Speed is about 94k bytes/s vs 107k for conv and 48k for vanilla, only 12% slower than conv. Window 32 vs 64 makes almost no speed difference.

**Plan (automatic, each stage keeps the best of the previous):**
- A. Window 32 vs 64, fixed k=4, 6 backbone layers, 20 min. Goal: break the 1.597 ceiling.
- B. Best window at 10 and 14 backbone layers, 20 min. This is the "spend speed on depth" idea. Costs are 54 / 66 MFLOPs per byte vs vanilla's 108.
- C. 60 minutes for **both** vanilla and the best v2 config: the fair longer head-to-head.

**Methodology fix (added during stage A).** Every decision (window, depth, lr) is made on the validation split, so the chosen winner is slightly flattered by selection bias. From `v2_swa64` onward, each run ends with a **one-time score on the held-out test split**: the last 5% of enwik8, 300 batches ≈ 4.9M bytes. That split is never used for any choice. It's stored as `test_bpb` in `done.json`, and the report shows a "TEST bpb" column. The headline claim (stage C) will be made on test bpb. `v2_swa32` and all earlier runs started before this change and have validation scores only.
Splits: train = first 90% (90M bytes), validation = next 5%, test = last 5%. Training only ever samples from train.

### Results: a ceiling at ~1.60 (stages B and C cancelled)

Validation bpb at equal training time:

| run | local path | 5 min | 10 min | 15 min | 20 min |
|---|---|---|---|---|---|
| vanilla | n/a | 1.893 | 1.668 | 1.531 | **1.478** |
| chunk_k4_fixed | conv, k5 | **1.862** | 1.723 | 1.639 | 1.597 |
| v1b_fixed_loc | conv ×2, k9 | 1.886 | 1.740 | 1.642 | 1.601 |
| v2_swa32 | attention, w=32 | 1.943 | 1.772 | 1.668 | 1.620 |
| v2_swa64 | attention, w=64 | 1.938 | — | — | 1.626 (test 1.630) |

*Spotted by the user from the live graph.*
- Three very different local paths all stall at 1.60–1.62, so **the local path is not the bottleneck**. That rules out the v1b theory.
- Chunk models lead vanilla early (5 min), then flatten while vanilla keeps improving. That's the signature of a capacity bottleneck somewhere in the architecture.
- Adding backbone depth (stage B) would not address that, so B and C were cancelled after `v2_swa64` to save about 2.7 h of GPU time.

## v3-diagnostic — 2026-11-30: where is the ceiling? (script: `run_v3d.sh`)

**Suspect:** each byte's prediction mixes global context with local detail in only **one** decoder layer, while vanilla has 8 per-byte layers. MEGABYTE and the Byte Latent Transformer both use multi-layer byte decoders.

| run | change vs v2_swa32 | params | tests |
|---|---|---|---|
| v3d_dec3_back4 | move 2 layers from backbone to byte decoder (4 back + 3 dec) | 15.2M (same) | is decoder depth the bottleneck? |
| v3d_nochunk | chunk path switched off | 15.2M (backbone unused) | do bytes use the backbone at all? |
| v3d_dec3_back6 | 3 decoder layers + full 6-layer backbone | 18.8M | does decoder depth help on top of everything? |

**How to read the results:**
- If `dec3_back4` clearly beats 1.620, the decoder was the bottleneck.
- If `nochunk` lands near 1.62, the backbone isn't contributing, and the problem is the chunk-to-byte interface (each byte only reads 2 slot vectors).

### Results (finished 11:21)

| run | 5 min | 10 min | 15 min | 20 min val | test | steps | bytes seen |
|---|---|---|---|---|---|---|---|
| v2_swa32 (reference) | 1.943 | 1.772 | 1.668 | 1.620 | n/a | — | — |
| v3d_dec3_back4 | 1.948 | 1.768 | 1.655 | **1.608** | 1.608 | 5,286 | 87M |
| v3d_nochunk | **1.878** | 1.771 | 1.696 | 1.661 | 1.673 | 13,320 | 218M |
| v3d_dec3_back6 | 1.961 | 1.786 | 1.674 | 1.621 | 1.625 | 4,838 | 79M |

**Decoder depth: helps a little, but it's not the bottleneck.** Moving 2 layers into the byte decoder gained 0.012, the best attention-path result so far but still not below 1.597. Adding decoder layers on top of the full backbone (back6) gained nothing, because the extra cost cost steps.

**The key finding: the global backbone contributes only ~0.05 bpb.**
- A model that sees only its last 32 bytes (nochunk) reaches 1.661, having trained on 2.5× more data.
- Adding the entire chunk backbone (all of the long-range context) improves that to just 1.61–1.62.
- Vanilla, with full attention over 1024 bytes, reaches 1.478. So long-range context is worth far more than 0.05; our chunk path delivers only a small part of it.

**Diagnosis: the chunk → byte interface is the bottleneck.** Each byte reads only the 2 most recent closed slots (≈8 bytes back). Everything further away must be squeezed through those 2 vectors by the backbone. Vanilla lets every byte look up any earlier byte directly.

### Lessons
1. The ceiling is an information bottleneck at the interface, not depth or the local path.
2. More backbone or decoder depth can't fix it; the fix is wider access.
3. Next (v3, not yet implemented): let each byte **cross-attend to many slots** (e.g. all past slots, or the last 64), as in the Hourglass / Byte Latent Transformer decoders. Cost stays low: 256 slots vs 1024 bytes, so 4× cheaper than vanilla attention.

## v3 — 2026-12-01: widen the chunk → byte interface, a long fair test, and capability tests (script: `run_v3.sh`)

**Hypothesis (from v3-diagnostic):** the ~1.60 ceiling is a *retrieval* bottleneck. Each byte reads only the 2 most recent closed slots.
If bytes can attend to many slots, the chunk model should use long-range context much better.
If this does **not** help, the loss happens earlier, in *compression* (4 bytes → 1 vector loses too much), and that's the next thing to test.

**What changed (`--xattn R`).** The 2-slot concat is replaced by a cross-attention layer. Each byte attends to its last R closed slots (R = 0 means all), plus a learned always-visible "null" slot. The base is the best config so far (#8: 4 backbone + 3 byte-decoder layers, w=32), 15.4M params.
- Tests: the leak test covers R = 2 / 8 / all with fixed and learned boundaries (including long-chunk and overflow cases). A mutant that reads one slot into the future is caught every time. ALL PASS.
- Note: implemented as dense masked attention over all slots, so compute is the same for every R (a sparse version would make small R cheaper).

**Measuring "intelligence," not just bpb (`evalsuite.py`).** Every run now saves `model.pt`. The suite scores each checkpoint on the **held-out test split** or freshly generated random strings, never on training data and never used for selection:
1. **Context curve:** test bpb by position in the context window. Does the model gain from far-away bytes?
2. **Copy@d:** a random 24-letter string, d bytes of text, then the same string again. Top-1 accuracy on the repeat, for d = 0 to 900.
3. **Recall@d:** 8 random `KEY=1234` pairs, d bytes of text, then a key. Can it produce the 4-digit value?
Copy and recall test associative recall, which published work (Zoology, Arora et al. 2023) found explains most of the quality gap between efficient architectures and attention. If higher bpb really traded for better capability, it would show up here.

**Plan:**
- A. 20 min each: vanilla (retrained, to get a checkpoint and a reproducibility check against 1.478) and R = 2, 8, 32, all.
- B. 60 min each: vanilla vs the best R (picked on validation only). Headline on test bpb plus the suite.

**Reference point for "progress":** vanilla reached our best chunk score (1.597) after 12 min / 3.3 PFLOPs, vs 20 min / 5.1 PFLOPs for the chunk model. So the chunk model is currently ~1.6× *less* compute-efficient, despite ~2.3× the throughput.

### Stage A results (20 min; full tables in `runs/eval_suite.md`)

| run | slots read | val bpb | test bpb | copy@64 | copy@256 | recall@64 (digit acc) |
|---|---|---|---|---|---|---|
| v3_vanilla_20m | n/a | **1.4785** | **1.448** | **65%** | **60%** | **25%** |
| v3_x2 | 2 | 1.618 | 1.624 | 3% | 3% | 3% |
| v3_x8 | 8 | 1.616 | 1.622 | 3% | 3% | 3% |
| v3_x32 | 32 | 1.632 | 1.635 | 3% | 3% | 1% |
| v3_xall | all | 1.617 | 1.619 | 3% | 3% | 3% |

(Copy chance ≈ 4%. Recall chance is 10% per digit; the chunk models score below chance because they don't even predict a digit.)

1. **Reproducibility:** the vanilla retrain gave 1.4785 vs 1.478 originally. Run-to-run noise is about 0.001.
2. **The retrieval hypothesis is refuted.** Reading 2, 8 or all slots gives the same score (1.616–1.618). Widening access doesn't help.
3. **Higher bpb does not buy capability.** Every chunk model has essentially **no exact memory beyond its 32-byte local window**. Copy accuracy is 15–21% at d=0, where part of the string is still inside the window, and chance (3%) from d=16 onward. Vanilla copies 60% at 256 bytes back.
4. **Context curve:** vanilla keeps improving with more context (1.56 at positions 32–128 → 1.39 at 512–1024). The chunk models flatten at ~1.59 after about 128 bytes. They are **better** than vanilla at short range (positions 8–32: 1.68 vs 1.72), the only place they win.
5. **Diagnosis:** the information is lost when 4 bytes are pooled into a slot, or the backbone never learns to keep it, not when the slots are read.
   - Hypothesis to test: with fixed chunks, a repeated string falls at a different offset relative to the chunk boundaries, so its slots look different. That breaks the "find the earlier copy" (induction) mechanism vanilla relies on.
   - Content-based boundaries (the same text always chunked the same way) would fix that. This is a concrete reason to try dynamic chunking.

### Stage B results: the 60-minute head-to-head (finished 08:17)

| | vanilla_60m | v3_x8_60m |
|---|---|---|
| val bpb @ 10 / 20 / 30 / 40 / 50 min | 1.705 / 1.535 / 1.445 / 1.384 / 1.339 | 1.798 / 1.689 / 1.612 / 1.555 / 1.510 |
| **final val / test bpb** | **1.320 / 1.299** | 1.491 / 1.506 |
| steps, bytes seen, train PFLOPs | 10,194, 167M, 18.0 | 15,151, 248M, 15.3 |
| copy@64 / @256 / @512 | 71% / 65% / 52% | 3% / 3% / 3% |
| recall@64 per-digit (exact) | 60% (20%) | 4% (0%) |
| test bpb at positions 8–32 / 512–1024 | 1.591 / 1.238 | 1.610 / 1.476 |

1. **The gap grows with training time:** 0.14 at 20 min, then 0.17 at 60 min (val). Longer training favours vanilla, not the chunk model.
2. **Compute efficiency got worse:** vanilla reached the chunk model's 60-minute score (1.491) after **25 min / 7.0 PFLOPs**, vs 60 min / 15.3 PFLOPs. That's ~2.2× less efficient (it was ~1.6× at 20 min).
3. **Still zero long-range memory after 3× more training.** Copy and recall stay at chance beyond the local window, while vanilla's improve. The chunk model's 20-min advantage at short range (positions 8–32) is also gone.
4. **Verdict on the v1–v3 design (fixed 4-byte mean-pooled chunks):** proven not to work as a replacement for attention at this scale. It's faster per byte but learns far less per byte, and it can't do associative recall.
   - The failure is in what the slots store: retrieval width (v3 stage A), local path (v2) and decoder depth (v3d) have all been ruled out.

### Lessons
- Any future design must pass the copy/recall tests, not just the bpb.
- Next candidates, each testable with the suite:
  - (a) Content-based (dynamic) chunk boundaries, so repeated text is chunked identically.
  - (b) Keep a byte-level path to far context (e.g. a few full-attention layers), with chunks only as an accelerator.
  - (c) Smaller compression (k=2) to measure how memory degrades with k.

## v4 — 2026-12-01: hybrid, with full byte attention in the decoder (script: `run_v4.sh`)

**Hypothesis:** the chunk path can't store exact detail, so give bytes a direct path to the far past. The last 1–2 of the 3 byte-decoder blocks use **full causal attention over all 1024 bytes**. The remaining layers stay cheap: chunk backbone, sliding-window local blocks, and 8-slot cross-attention.
- The decoder order (local, then global) mirrors how vanilla copies text: first note which byte came before, then attend to the earlier place where that byte occurred.

**Change:** `--n_global N`. Same 15.4M params as v3_x8 (local blocks are swapped for full-attention blocks).
- Estimated cost is 64 / 66 MFLOPs per byte vs vanilla's 108. Smoke-test speed matches v3_x8 (~69k bytes/s).
- Leak tests (fixed and learned boundaries, g1 / g2, no-chunk control): ALL PASS.

**Runs (same protocol as v3):**
- A (20 min): `v4_g1`, `v4_g2`, and `v4_g1_nochunk`. The control has the chunk path switched off: if it matches the hybrid, chunking adds nothing and the gain comes only from the global layer.
- B (60 min): best of g1/g2 (picked on validation) vs `v3_vanilla_60m` (1.320 / test 1.299).

**Pass criteria:**
- Copy and recall well above chance at d ≥ 64.
- At 60 min, test bpb at or below vanilla with fewer PFLOPs.

### Results (finished 12:04)

| run | chunk path | val bpb | test bpb | bytes/s | PFLOPs | copy@64 / @256 | recall@64 digit (exact) |
|---|---|---|---|---|---|---|---|
| v3_vanilla_20m | n/a | 1.4785 | 1.448 | 45k | 5.8 | 65% / 60% | 25% (0%) |
| v3_x8 (no global) | yes | 1.616 | 1.622 | 69k | 5.1 | 3% / 3% | 3% (0%) |
| **v4_g1** | yes | **1.436** | **1.408** | 69k | 5.3 | 57% / 51% | 58% (18%) |
| v4_g2 | yes | 1.436 | 1.408 | 69k | 5.5 | 56% / 51% | 59% (12%) |
| **v4_g1_nochunk** (control) | **off** | **1.402** | **1.377** | 95k | 5.8 | 57% / 50% | 59% (17%) |
| *60 minutes* | | | | | | | |
| v3_vanilla_60m | n/a | **1.320** | **1.299** | 46k | 18.0 | 71% / 65% | 60% (20%) |
| v4_g2_60m | yes | 1.325 | 1.306 | 69k | 16.4 | 66% / 59% | 54% (16%) |

1. **One full-attention layer restores memory.** Copy and recall go from chance to roughly vanilla's level. This confirms the v3 diagnosis: what was missing was exact access to far bytes.
2. **At 20 min the hybrid beats vanilla:** −0.043 val, −0.040 test, at the same parameter count.
3. **At 60 min it's a near-tie, so the pass criterion is NOT met:** 1.325 vs 1.320 val, 1.306 vs 1.299 test, with 9% less compute. Vanilla needed 56 of its 60 min to match it.
4. **Correction (found 2026-12-01):** with the chunk path off, the 4 backbone blocks and the cross-attention are built but never used. The control therefore has only **4 active blocks (≈7.5M active params)**: 3 sliding-window and 1 global. Vanilla has 8 blocks. It's half vanilla's size, not param-matched.
5. **The control is the key result:** with the chunk path switched off, the model is **better** (1.402 vs 1.436). It's also 38% faster (95k vs 69k bytes/s).
   - So the gain comes from local sliding-window layers plus a global layer. The **chunk path is a net cost** at this scale.
   - Local plus global attention is already known (Longformer, Mistral's sliding windows, Gemma 2's alternating local/global layers), so this isn't a new architecture. It is, though, a well-controlled result on our setup.
6. g1 vs g2 is a tie (difference 0.0002, below noise). Stage B picked g2 on that noise margin.

### Lessons
- Exact long-range memory needs real attention over bytes; compressed chunks can't replace it.
- The chunk backbone hasn't earned its cost in any controlled comparison so far.
- Open question for v5: does the no-chunk local + global model (control) also beat vanilla at **60 min**, and where in the stack should the global layer go?

### v4b: the control at 60 min (finished 14:25, script `run_v4b.sh`)

| | vanilla_60m | v4_g2_60m (hybrid with chunks) | **v4_g1_nochunk_60m (control)** |
|---|---|---|---|
| active blocks / params | 8 / 14.9M | 8 / 15.4M | **4 / 7.5M** |
| val bpb @ 10 / 20 / 30 / 40 / 50 min | 1.705 / 1.535 / 1.445 / 1.384 / 1.339 | 1.602 / 1.499 / 1.430 / 1.381 / 1.342 | 1.555 / 1.466 / 1.410 / 1.364 / 1.329 |
| **final val / test bpb** | 1.320 / 1.299 | 1.325 / 1.306 | **1.312 / 1.291** |
| bytes seen, PFLOPs | 167M, 18.0 | 247M, 16.4 | 342M, 17.5 |
| copy@64 / @256 / @512 | 71% / 65% / 52% | 66% / 59% / 38% | 60% / 49% / 34% |
| recall@64 / @256 digit acc | 60% / 54% | 54% / 44% | 61% / 49% |

1. **The control beats vanilla at 60 min:** −0.008 on val and test, about 8× the run-to-run noise. That **meets the pre-set pass criterion** (better test bpb with fewer FLOPs), though narrowly.
   - It reached vanilla's final score at 54 min / 15.8 PFLOPs, so it's ~12% more compute-efficient. It does this with **half the active parameters**.
2. **But the lead is shrinking:** −0.077 at 20 min, −0.035 at 30 min, −0.016 at 40 min, −0.008 at 60 min. With more training, the bigger vanilla model is likely to overtake. The small model's edge comes mostly from processing 2× more data in the same time.
3. **Exact copying is weaker** (49% vs 65% at 256 bytes back), while key–value recall is roughly equal. One global layer holds most, but not all, of vanilla's long-range ability.
4. **Chunks hurt at 60 min too:** the chunked hybrid (1.306) is worse than the same idea without chunks (1.291).

### Lessons
- Local + global attention is a real, measured efficiency gain on this setup, but it's a known design and the margin closes with training time.
- The fair next test is **size-matched**: 8 blocks (e.g. 6 window + 2 global) vs vanilla at 60 min or longer. That would be the validated baseline any new idea has to beat.

## v5 — 2026-12-01: is the local + global win real? (script: `run_v5.sh`)

**Concern found while setting up:** in a smoke test, the size-matched 8-block local + global model ran at only ~49k bytes/s, about vanilla's speed (45k).
- So the 4-block control's 2× throughput came mostly from having **half the layers**, not from local attention. Our plain-PyTorch window attention isn't faster than full flash attention at L=1024.
- The control's win might then just be "a smaller model sees more data in the same time", which a 4-layer vanilla could match.

**Runs (60 min each, vs `v3_vanilla_60m` 1.320 / test 1.299):**

| run | layout | tests |
|---|---|---|
| v5_lg8_60m | 8 blocks: 3 window-32 → global → 3 window-32 → global, no chunks (`--n_global_enc 1 --n_global 1`) | size-matched local + global vs vanilla |
| v5_vanilla4_60m | vanilla, 4 layers (same size as the control) | the missing control: is local attention needed at all? |

**How to read it:**
- If vanilla4 ≈ control (1.291 test), the v4b "win" was only model size vs training time, not architecture.
- If lg8 beats vanilla, local + global helps at equal size.

Leak tests (including the new encoder-global option): ALL PASS.

### Results (finished 2026-12-02 01:12)

| run | blocks / params | speed | val bpb @ 10 / 20 / 30 / 40 / 50 min | **final val / test** | PFLOPs | copy@64 / @256 / @512 | recall@64 / @256 / @512 |
|---|---|---|---|---|---|---|---|
| vanilla (8 layers) | 8 / 14.9M | 46k | 1.705 / 1.535 / 1.445 / 1.384 / 1.339 | 1.320 / 1.299 | 18.0 | 71 / 65 / 52% | 60 / 54 / 36% |
| vanilla (4 layers) | 4 / 7.5M | 95k | 1.588 / 1.487 / 1.425 / 1.378 / 1.338 | 1.322 / 1.303 | 18.5 | 63 / 56 / 38% | 68 / 57 / 45% |
| control (3 local + 1 global) | 4 / 7.5M | 95k | 1.555 / 1.466 / 1.410 / 1.364 / 1.329 | 1.312 / 1.291 | 17.5 | 60 / 49 / 34% | 61 / 49 / 34% |
| **lg8 (size-matched local + global)** | 8 / 15.1M | 49k | **1.609 / 1.488 / 1.413 / 1.354 / 1.313** | **1.296 / 1.276** | 16.9 | 69 / 61 / 41% | **73 / 62 / 45%** |

1. **Size-matched local + global beats vanilla by 0.023 test bpb.** That's ~20× the run-to-run noise, at the same parameter count and the same speed, with 6% fewer FLOPs. It's ahead at every checkpoint, and the lead holds steady (0.03 → 0.024) instead of shrinking.
2. **It's also better on recall** (73% vs 60% at 64 bytes, 45% vs 36% at 512). Exact copying is about equal at short range and a bit weaker at 512 bytes (41% vs 52%).
3. **The v4b doubt is resolved.**
   - Speed came from depth, not local attention: vanilla-4 runs at the same 95k bytes/s as the control.
   - But local attention still helps at equal size and speed: control 1.291 vs vanilla-4 1.303 on test.
   - So the gain is architectural, not just "smaller model, more data".
4. **Why it might help (hypothesis):** limiting 6 of 8 layers to a 32-byte window forces them to specialise in local structure. The 2 global layers then handle long-range lookups. That seems to be an easier division of labour to learn than 8 layers that all attend everywhere.
5. **Novelty, honestly:** interleaving local and global layers is a known design (Longformer; Gemma 2 alternates 1:1; Gemma 3 uses 5:1). We reproduced its benefit on our setup. This is now the **validated baseline (B1 = v5_lg8, test 1.276)** that any new idea must beat.
6. Side note: vanilla-4 ≈ vanilla-8 at 60 min (1.303 vs 1.299). At this training length, extra full-attention depth barely pays off.

### Lessons
- The hard-won rule: **every claim needs its own control.** The v4b "win" looked like a speed effect until vanilla-4 separated speed from architecture.
- New ideas should now be measured against B1, not vanilla.

---

## Ideas backlog (not implemented)

- ~~Spend the speed on depth~~ → being tested in v2 stage B.
- ~~Local window attention~~ → v2 stage A.
- Learned boundaries via entropy of the next-byte prediction (as in Byte Latent Transformer), instead of a free sigmoid.
- ~~Byte → slot cross-attention~~ → v3.
- Compression track (if v3 doesn't help): smaller k, several vectors per chunk, boundary residuals.
- Dynamic chunking via next-byte entropy (Byte Latent Transformer style), after v3.
- Long-context test (L = 4096+), where the chunk model's speed advantage grows (2.9× at 4096).
- Train longer (60+ min) for the leading candidates: 20 minutes may favor smaller models.
