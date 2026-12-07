#!/usr/bin/env bash
# v3: widen the chunk -> byte interface (slot cross-attention), then a 60-minute head-to-head, plus the
# capability evaluation suite (evalsuite.py) on every checkpoint. Results go to runs/v3_* (never deleted).
#   Stage A (20 min each): vanilla retrain (with checkpoint) + bytes read the last R closed slots, R = 2, 8, 32, all.
#   Stage B (60 min each): vanilla vs the best stage-A R (chosen on VALIDATION bpb only).
# Base chunk config = v3d_dec3_back4 (best so far): fixed k=4, 1 encoder + 3 decoder sliding-window blocks (w=32), 4 backbone layers.
# Usage: bash run_v3.sh   (~4 h; finished runs are skipped, so re-running resumes)
PY=${PY:-.venv/Scripts/python.exe}
C="--model chunk --boundary fixed --k 4 --n_loc 1 --n_dec 3 --layers 4 --local attn --window 32 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3"
V="--model vanilla --layers 8 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3"
run() { out=$1; shift; [ -f "$out/done.json" ] && { echo "== skip $out (done)"; return; }; echo "== $out $(date +%H:%M)"; "$PY" -u chunkformer.py "$@" --out "$out"; }
best() { "$PY" -c "import json,sys,os;r=[(json.load(open(f'runs/{n}/done.json'))['val_bpb'],n) for n in sys.argv[1:] if os.path.exists(f'runs/{n}/done.json')];print(min(r)[1])" "$@"; }

( while [ ! -f .v3_done ]; do "$PY" make_report.py --runs runs --out runs/live.html --live 30 > /dev/null 2>&1; sleep 30; done ) &
rm -f .v3_done
"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt | tail -1
grep -q "ALL PASS" runs/leak_test.txt || { echo "leak test failed, stopping"; touch .v3_done; exit 1; }

# Stage A
run runs/v3_vanilla_20m $V --time_budget 1200
run runs/v3_x2   $C --xattn 2  --time_budget 1200
run runs/v3_x8   $C --xattn 8  --time_budget 1200
run runs/v3_x32  $C --xattn 32 --time_budget 1200
run runs/v3_xall $C --xattn 0  --time_budget 1200
"$PY" -u evalsuite.py runs/v3_vanilla_20m runs/v3_x2 runs/v3_x8 runs/v3_x32 runs/v3_xall | tail -3
A=$(best v3_x2 v3_x8 v3_x32 v3_xall); R=${A#v3_x}; [ "$R" = all ] && R=0
echo "### stage A best: $A (xattn $R)"

# Stage B: the long fair test
run runs/v3_vanilla_60m $V --time_budget 3600
run runs/${A}_60m $C --xattn $R --time_budget 3600
"$PY" -u evalsuite.py runs/v3_vanilla_60m runs/${A}_60m | tail -3

touch .v3_done; wait
"$PY" chunkformer.py --summary runs
"$PY" make_report.py --runs runs --out runs/report.html | tail -1
"$PY" make_report.py --runs runs --out runs/live.html > /dev/null
rm -f .v3_done; echo "### finished $(date)"
