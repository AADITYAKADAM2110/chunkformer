# Soft-chunk Transformer test (see SPEC.md)
Environment: `.venv/` holds Python 3.11 + torch 2.14.1+cu130 + numpy (CUDA 13.0, RTX 3050). `run_all.sh` uses it
automatically (override with `PY=...`). To run things by hand, call `.venv\Scripts\python.exe chunkformer.py ...`
or activate it first (`.venv\Scripts\activate`). A `+cpu` torch build refuses to train.
enwik8 (100MB) auto-downloads on first run.

    bash run_all.sh core       # leak test + bench + 4 main runs          (~1.6h at BUDGET=1200)
    bash run_all.sh lr         # lr 1e-3 / 3e-3 for vanilla AND chunk_k4  (~1.5h)
    bash run_all.sh seeds      # seeds 1,2 for vanilla and chunk_k4       (~1.5h)  set LR_V / LR_C first
    bash run_all.sh ablate     # k=2, k=8, n_loc=2, ksz=9                 (~1.5h)
    bash run_all.sh context    # L=2048 (same bytes/batch) for both       (~0.8h)
    bash run_all.sh all        # everything (~7h); BUDGET=600 for a quick pass
    .venv/Scripts/python.exe chunkformer.py --summary runs   # quick text table
    .venv/Scripts/python.exe make_report.py                  # HTML report -> runs/report.html (run_all.sh does this at the end)

Runs with `runs/X/done.json` are skipped, so you can stop and re-run a phase to resume.
After the `lr` phase, re-run later phases with each model's best lr, e.g. `LR_V=1e-3 LR_C=3e-3 bash run_all.sh seeds`.
(The core runs used 1.5e-3; if that's not the best for a model, compare the best lr runs instead.)

Outputs: runs/*/log.jsonl with val_bpb (bits/byte, lower=better) vs train seconds and est. FLOPs;
chunk runs also log `used` (fraction of slot capacity), `overflow` (tokens past capacity) and `slots`.
If you hit OOM: --batch 8. If bf16 is unsupported it will error; the 3050 supports it.
CPU smoke test (timings meaningless): add `--allow_cpu --max_steps 50`.

## The report
`make_report.py` (standard library only) reads `runs/` and writes `runs/report.html`: a verdict list at the top
(pass / fail / caution / inconclusive / not run), then one section per question below, with charts (hover for
values, arrow keys when focused, a data table under each) and a table of every run. It works on partial results;
missing phases say which command to run. It also prints the verdicts to the terminal.

## How to read results
1. `--leak_test` must print ALL PASS (run_all.sh stops otherwise). It checks: causality for learned/fixed
   boundaries incl. long-chunk and capacity-overflow regimes, sparse pooling == dense reference (values + grads),
   and slot trimming on/off gives identical logits.
2. Primary: at equal train_s, is chunk_k4 val_bpb < vanilla? Does it reach vanilla's final bpb sooner?
3. Control: chunk_k4_fixed (no learned boundaries). If it matches chunk_k4, the gain is from compression, not learned structure.
4. Diagnostic: p_space vs p_other in the log. If learned boundaries mean anything, p_space >> p_other.
   If `overflow` is not ~0, capacity is too small (raise --slack).
5. Secondary: runs/bench.txt (param-matched configs) and the `context` phase: does the chunk advantage grow with L?
6. A gap smaller than seed-to-seed std from `--summary` (~0.01 bpb) is not a result.
7. chunk_k4_deep is NOT param-matched (21.9M vs 14.9M); it tests spending the saved FLOPs on depth.
   chunk_k4_nloc2 also has more params. Compare them on FLOPs/time, not as like-for-like models.
