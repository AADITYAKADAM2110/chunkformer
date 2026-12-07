#!/usr/bin/env bash
# Run on the Dell G15 (RTX 3050 6GB). ~22 min per run at BUDGET=1200.
# Usage: bash run_all.sh [core|lr|seeds|ablate|context|all]     (default: core)
# Finished runs (runs/X/done.json) are skipped, so the script can be stopped and re-run to resume.
# After the lr phase, set LR_V / LR_C to each model's best lr before running seeds/ablate/context.
set -eo pipefail
PHASE=${1:-core}
# use the project venv (CUDA torch) if present; override with PY=/path/to/python
if [ -z "$PY" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; elif [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi
fi
"$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('python:', sys.executable, '| torch', torch.__version__, '| CUDA', ok); sys.exit(0 if ok else 1)"   || { echo "CUDA PyTorch not found for $PY"; exit 1; }
BUDGET=${BUDGET:-1200}
LR_V=${LR_V:-1.5e-3}; LR_C=${LR_C:-1.5e-3}
C="--time_budget $BUDGET --d 384 --heads 6"
L1="--L 1024 --batch 16"
V="--model vanilla --layers 8"
K="--model chunk --layers 6 --n_loc 1 --k 4"                    # param-matched to V (14.6M vs 14.9M)

want() { [ "$PHASE" = all ] || [ "$PHASE" = "$1" ]; }
run() {  # run <out_dir> <args...>
  out=$1; shift
  if [ -f "$out/done.json" ]; then echo "== skip $out (done)"; return; fi
  echo "== $out"; "$PY" chunkformer.py "$@" --out "$out"
}

mkdir -p runs
"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt      # exits non-zero on any FAIL (pipefail)

if want core; then
  [ -f runs/bench.txt ] || "$PY" chunkformer.py --bench --batch 16 --layers 8 --bench_chunk_layers 6 --n_loc 1 --k 4 | tee runs/bench.txt
  run runs/vanilla        $V $L1 $C --lr $LR_V
  run runs/chunk_k4       $K $L1 $C --lr $LR_C
  run runs/chunk_k4_fixed $K $L1 $C --lr $LR_C --boundary fixed  # control: no learned structure
  run runs/chunk_k4_deep  --model chunk --layers 10 --n_loc 1 --k 4 $L1 $C --lr $LR_C   # NOT param-matched (21.9M): spends saved FLOPs on depth
fi

if want lr; then  # same lr sweep for both, so the baseline is tuned as well as the chunk model
  for lr in 1e-3 3e-3; do
    run runs/vanilla_lr$lr  $V $L1 $C --lr $lr
    run runs/chunk_k4_lr$lr $K $L1 $C --lr $lr
  done
fi

if want seeds; then  # seed 0 is the core run; groups are averaged by --summary
  for s in 1 2; do
    run runs/vanilla_s$s  $V $L1 $C --lr $LR_V --seed $s
    run runs/chunk_k4_s$s $K $L1 $C --lr $LR_C --seed $s
  done
fi

if want ablate; then  # compression ratio and local-path width
  run runs/chunk_k2       --model chunk --layers 6 --n_loc 1 --k 2 $L1 $C --lr $LR_C
  run runs/chunk_k8       --model chunk --layers 6 --n_loc 1 --k 8 $L1 $C --lr $LR_C
  run runs/chunk_k4_nloc2 --model chunk --layers 6 --n_loc 2 --k 4 $L1 $C --lr $LR_C   # deeper local path (more params)
  run runs/chunk_k4_ksz9  $K --ksz 9 $L1 $C --lr $LR_C                                 # wider local receptive field
fi

if want context; then  # secondary claim: does the gap grow with L? same bytes per batch (16x1024 = 8x2048)
  run runs/vanilla_L2048  $V --L 2048 --batch 8 $C --lr $LR_V
  run runs/chunk_k4_L2048 $K --L 2048 --batch 8 $C --lr $LR_C
fi

"$PY" chunkformer.py --summary runs
"$PY" make_report.py --runs runs --out runs/report.html
