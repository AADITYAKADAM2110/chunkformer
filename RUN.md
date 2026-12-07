# How to run the experiment

Everything runs on this laptop (RTX 3050 6GB). No cloud or extra hardware is needed.
Total time is about 7 hours of GPU time, split into 5 phases you can run on different days.

| Phase | What it answers | Time |
|---|---|---|
| 1. core | Is the chunk model better than vanilla at all? | ~1.5 h |
| 2. lr | Was the comparison fair (both models at their best learning rate)? | ~1.5 h |
| 3. seeds | Is the difference bigger than random noise? | ~1.5 h |
| 4. ablate | Which chunk settings matter (chunk size, local path)? | ~1.5 h |
| 5. context | Does the advantage grow with longer context? | ~0.8 h |

Phase 1 alone gives a first answer. Phases 2 and 3 are what make it trustworthy.

---

## Step 0: Prepare the laptop (once, 5 minutes)

1. **Plug in the charger.** On battery the GPU slows down and the timing comparison becomes unfair.
2. **Stop the laptop from sleeping.** Settings → System → Power & battery → Screen and sleep →
   set *"When plugged in, put my device to sleep after"* to **Never**.
   If the laptop sleeps, the run pauses and you lose time. Results stay correct, though.
3. **Set power mode** (same page) to **Best performance**.
4. **Close GPU-heavy apps** (games, video editors, browser tabs playing video) before each phase.
   The two models are compared by wall-clock time, so anything else using the GPU skews the result.
5. Make sure you have **~1 GB free disk space** (dataset + logs).

## Step 1: Open Git Bash in the project folder

1. Press the Windows key, type **Git Bash**, and open it.
   (Not PowerShell or Command Prompt: the run script is a bash script.)
2. Type this and press Enter:
   ```bash
   cd ~/Desktop/EXPERIMENT
   ```
3. Check you're in the right place:
   ```bash
   ls
   ```
   You should see `chunkformer.py  make_report.py  README.md  run_all.sh  RUN.md  SPEC.md`.

## Step 2 (recommended): 15-minute trial run

This checks everything works on your GPU before you commit hours to it.

```bash
BUDGET=60 bash run_all.sh core
```

**What you should see, in order:**

1. The environment check. It must end in `CUDA True`:
   ```
   python: C:\Users\DELL\Desktop\EXPERIMENT\.venv\Scripts\python.exe | torch 2.14.1+cu130 | CUDA True
   ```
2. The leak test, 16 lines ending with:
   ```
   ALL PASS
   ```
3. The speed benchmark, a small table of bytes/s for vanilla and chunk at 4 context lengths.
4. `downloading enwik8 ...` (first time only, under a minute).
5. Four training runs, each starting with `== runs/<name>`. While training you'll see lines like
   ```
   step 50 t=12s train_bpb=3.214 lr=7.5e-04 68000 B/s
   {"val_bpb": 2.91, "step": 250, "train_s": 60.0, ...}
   ```
   `train_bpb` should go down over time.
6. At the end, a summary table and `report written to ...\runs\report.html`.

**If that all happened, delete the trial results** so the real runs don't skip them:
```bash
rm -rf runs
```

## Step 3: Phase 1, core (~1.5 h)

```bash
bash run_all.sh core
```
You can leave it alone. It's finished when you see `report written to ...`.
Open the report:
```bash
start runs/report.html
```
**First look at "Causality (leak test)". It must say Pass.** If it says Fail, stop: every other
number is unreliable (see "Problems" below).

## Step 4: Phase 2, learning-rate sweep (~1.5 h)

```bash
bash run_all.sh lr
```
Then open the report again (`start runs/report.html`) and find the verdict
**"Fair baseline: tuned lr for both"**. It says something like:
```
best lr: vanilla 0.001, chunk_k4 0.0015.
```
Write those two numbers down. You need them for the remaining phases.

## Step 5: Phases 3–5, using the best learning rates

Replace the two numbers below with the ones from Step 4
(`LR_V` = vanilla's best, `LR_C` = chunk_k4's best). If both were `0.0015`, you can leave the
`LR_V=... LR_C=...` part out entirely.

```bash
LR_V=0.001 LR_C=0.0015 bash run_all.sh seeds
LR_V=0.001 LR_C=0.0015 bash run_all.sh ablate
LR_V=0.001 LR_C=0.0015 bash run_all.sh context
```
You can run these one per sitting. Always use the same two numbers for all three.

## Step 6: Read the results

```bash
start runs/report.html
```
The report rebuilds itself at the end of every phase. Read it top to bottom:

1. **Verdicts box.** Problems (Fail, Caution) are listed first, then passes.
2. **"Causality (leak test)"** must be Pass, otherwise nothing else counts.
3. **"Primary: equal wall-clock"** is the main question. *Pass* means the chunk model reached
   lower loss than vanilla in the same training time by more than random noise.
   *Inconclusive* means the difference is within noise.
4. **"Control: learned vs fixed boundaries"** tells you whether the *learned* chunking is what
   helps, or whether any fixed compression would do just as well.
5. **"Fair baseline"** and **"Seed noise"** tell you whether to trust 3 and 4.
6. Charts: hover for exact values. Each chart has a **Data table** link underneath.

To rebuild the report by hand at any time:
```bash
.venv/Scripts/python.exe make_report.py
```

---

## Stopping and resuming

- Press **Ctrl+C** to stop at any time.
- Re-run **the same command** to continue. Finished runs are skipped automatically.
  The run that was interrupted starts again from the beginning (up to ~20 min lost).

## Problems

| What you see | What to do |
|---|---|
| `CUDA PyTorch not found` or `CUDA False` | Restart the laptop (drivers), then try again. If it persists, the `.venv` folder was damaged; ask Claude to recreate it. |
| `bash: command not found` / script won't start | You're in PowerShell or cmd. Use **Git Bash** (Step 1). |
| `No such file or directory: run_all.sh` | You're in the wrong folder. Run `cd ~/Desktop/EXPERIMENT`. |
| `CUDA out of memory` / `OutOfMemoryError` | Close other GPU apps and retry. If it still fails: `rm -rf runs`, open `run_all.sh` in a text editor, change every `--batch 16` to `--batch 8` and `--batch 8` to `--batch 4`, then start again from Step 3. All runs must use the same batch, so don't change it mid-way. |
| Leak test says `FAIL` | Don't continue. Copy the leak test output and ask Claude to look at it. |
| Download of enwik8 fails | Check the internet connection and re-run. Or download http://mattmahoney.net/dc/enwik8.zip by hand, unzip it, and put the file `enwik8` (no extension) in `EXPERIMENT/data/`. |
| A run shows `train_bpb=nan` | Stop it (Ctrl+C) and ask Claude: the learning rate is probably too high for that run. |
| Laptop very hot / fans loud | Normal under full GPU load. Keep the vents clear; a cooling pad helps keep speed steady. |

## Where things are

- `runs/report.html`: the report
- `runs/<name>/log.jsonl`: raw measurements for each run
- `runs/leak_test.txt`, `runs/bench.txt`: leak test and speed benchmark output
- `data/enwik8`: the dataset (100 MB)
