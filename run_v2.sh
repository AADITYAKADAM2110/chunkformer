#!/usr/bin/env bash
# v2: sliding-window local attention -> spend saved compute on depth -> 60-minute head-to-head.
# Each stage picks the best config of the previous one automatically. Results go to runs/v2_* (never deleted).
# Usage: bash run_v2.sh        (~3.5 h; finished runs are skipped, so re-running resumes)
PY=${PY:-.venv/Scripts/python.exe}
FIX="--model chunk --boundary fixed --k 4 --n_loc 1 --local attn --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3"
run() { out=$1; shift; [ -f "$out/done.json" ] && { echo "== skip $out (done)"; return; }; echo "== $out $(date +%H:%M)"; "$PY" -u chunkformer.py "$@" --out "$out"; }
best() { "$PY" -c "import json,sys,os;r=[(json.load(open(f'runs/{n}/done.json'))['val_bpb'],n) for n in sys.argv[1:] if os.path.exists(f'runs/{n}/done.json')];print(min(r)[1])" "$@"; }

"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt | tail -1
grep -q "ALL PASS" runs/leak_test.txt || { echo "leak test failed, stopping"; exit 1; }

# Stage A: sliding-window local path, fixed k=4 chunks, 6 backbone layers (param-matched to vanilla: 15.2M vs 14.9M)
run runs/v2_swa32 $FIX --layers 6 --window 32 --time_budget 1200
run runs/v2_swa64 $FIX --layers 6 --window 64 --time_budget 1200
A=$(best v2_swa32 v2_swa64); W=${A#v2_swa}; echo "### stage A best: $A (window $W)"

# Stage B: spend the speed surplus on backbone depth (equal 20-minute budget)
run runs/v2_swa${W}_L10 $FIX --layers 10 --window $W --time_budget 1200
run runs/v2_swa${W}_L14 $FIX --layers 14 --window $W --time_budget 1200
B=$(best $A v2_swa${W}_L10 v2_swa${W}_L14); LAYERS=$("$PY" -c "import json;print(json.load(open('runs/$B/done.json'))['args']['layers'])")
echo "### stage B best: $B ($LAYERS backbone layers)"

# Stage C: 60-minute head-to-head, both models get the same longer budget
run runs/v2_vanilla_60m --model vanilla --layers 8 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3 --time_budget 3600
run runs/v2_best_60m $FIX --layers $LAYERS --window $W --time_budget 3600

"$PY" chunkformer.py --summary runs
"$PY" make_report.py --runs runs --out runs/report.html | tail -1
echo "### finished $(date)"
