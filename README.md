# Chunkformer: testing a new Transformer architecture, from hypothesis to validated baseline

A research project in designing a compute-efficient byte-level Transformer, run end-to-end on a single laptop GPU (RTX 3050).
It started from one architectural hypothesis, tested it through five rounds of controlled experiments, refuted it,
and ended with a validated baseline that beats a standard Transformer at equal size and speed.

Every change, result and dead end is recorded in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md). No run was deleted.

## The question

Standard Transformers attend from every token to every earlier token at O(L²) cost. The idea under test
([SPEC.md](SPEC.md)): **learn to group bytes into soft "chunks" (phrases), pool each chunk into one vector, and run the
deep model over chunks instead of bytes** (L → L/k), with a local path to keep byte-level detail.
Hypothesis: lower validation loss per unit of compute than an identically trained vanilla Transformer.

## Setup

- **Data:** enwik8 (100 MB of Wikipedia, byte-level), split 90 / 5 / 5 into train / validation / test.
- **Metric:** bits per byte (bpb), lower is better. Every decision used validation; the test split was scored once per run, never used for selection.
- **Fair comparison:** same data, optimizer, schedule, batch size and wall-clock budget (20 or 60 min); models matched in parameters (~15M); compute (FLOPs) reported alongside.
- **Correctness:** a causal leak test (perturb future bytes, check that earlier outputs don't change), itself checked by mutation testing: deliberately leaky variants must be caught. Every model variant passed before it was trained.
- **Capability tests** ([evalsuite.py](evalsuite.py)), so a model can't win on bpb alone: copying a random string from up to 900 bytes back, key–value recall, and loss as a function of position in the context.

## Results

| version | what was tested | outcome |
|---|---|---|
| v1 | learned soft chunks (k=4) vs fixed chunks vs vanilla | Chunk model is **2.2–2.9× faster** (gap grows with context length) but worse: 1.597 bpb (fixed) / 1.800 (learned) vs vanilla 1.478. Learned boundaries collapsed. |
| v1b | stronger boundary penalty; stronger local path | Collapse fixed, but boundaries became uniform and learned no word structure. |
| v2 | sliding-window attention as the local path | Three very different local paths all stall at ~1.60, so the local path isn't the bottleneck. |
| v3-diag | ablations: decoder depth, chunk path removed | The whole long-range chunk backbone was worth only ~0.05 bpb. |
| v3 | bytes read 2 / 8 / 32 / all chunk slots | Width made no difference. Copy and recall at **chance** beyond the 32-byte window: compressed chunks lose exact information. **Chunk hypothesis refuted.** |
| v4 | hybrid: add one full-attention layer over bytes | Memory restored and vanilla beaten at 20 min, **but the control with the chunk path removed was better still**: the chunks were a net cost. |
| v5 | size-matched local + global attention vs vanilla, plus a 4-layer vanilla control | **Win: 1.276 vs 1.299 test bpb** (~20× run-to-run noise), same parameters, same speed, 6% fewer FLOPs, better recall. |

**Final 60-minute comparison (held-out test split):**

| model | params | test bpb | copy@256 | recall@64 |
|---|---|---|---|---|
| vanilla Transformer, 8 layers | 14.9M | 1.299 | 65% | 60% |
| vanilla Transformer, 4 layers (control) | 7.5M | 1.303 | 56% | 68% |
| best chunk model (v3) | 15.4M | 1.506 | 3% (chance) | 4% |
| **local + global attention, 8 layers (v5)** | 15.1M | **1.276** | 61% | **73%** |

### What I took away

- **The original idea doesn't work at this scale,** and the experiments show why: pooling bytes into fixed chunks destroys the exact information that copying and recall need. Faster per byte, but it learns far less per byte.
- **Every claim needs its own control.** Two apparent wins turned out to come from something else: once the chunk path itself (v4), once just a smaller model seeing more data in the same time (resolved by the 4-layer vanilla control in v5).
- **The surviving result is honest but not novel:** interleaving local (sliding-window) and global attention is a known design (Longformer, Gemma 2/3). Reproducing its benefit under controlled conditions gives a validated baseline that new ideas must beat.

## Code

| file | what it is |
|---|---|
| [chunkformer.py](chunkformer.py) | models (vanilla, soft-chunk, local/global hybrids), training loop, leak tests, benchmark. Plain PyTorch. |
| [evalsuite.py](evalsuite.py) | copy / recall / context-position capability tests on saved checkpoints |
| [make_report.py](make_report.py) | builds an interactive HTML report from all runs (standard library only) |
| `run_*.sh` | the exact command sequence for each experiment round |
| [runs/](runs/) | per-run training logs (`log.jsonl`), final scores (`done.json`), capability results ([eval_suite.md](runs/eval_suite.md)) |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | the full lab notebook: hypothesis, change, result and lesson for every run |

Implementation notes: sparse O(L) soft pooling (verified equal to the dense version in values and gradients),
blocked sliding-window attention in plain PyTorch (verified equal to masked full attention), bf16 training on CUDA.

## Reproducing

Requires Python 3.11, PyTorch with CUDA, and numpy. enwik8 downloads automatically on the first run.
Model checkpoints are not included (30–60 MB each).

    python chunkformer.py --leak_test          # causality tests; must print ALL PASS
    bash run_v5.sh                             # the final experiment (2 × 60 min)
    python chunkformer.py --summary runs       # text table of all runs
    python make_report.py                      # HTML report -> runs/report.html

Each `run_*.sh` script reproduces one round from the log. `run_all.sh` runs the original v1 phases
(`core`, `lr`, `seeds`, `ablate`, `context`). Runs that already have `runs/X/done.json` are skipped, so a phase can be stopped and resumed.
See [RUN.md](RUN.md) for options. Out of memory: `--batch 8`. CPU smoke test: `--allow_cpu --max_steps 50`.

## License

MIT. See [LICENSE](LICENSE).
