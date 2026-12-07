#!/usr/bin/env bash
# v3 diagnostic: where is the ~1.60 ceiling? (1) byte-decoder depth, (2) is the chunk path used at all?
# All: fixed k=4 chunks, sliding-window attention w=32, 20-minute budget, test score at the end.
PY=${PY:-.venv/Scripts/python.exe}
B="--model chunk --boundary fixed --k 4 --n_loc 1 --local attn --window 32 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3 --time_budget 1200"
run() { out=$1; shift; [ -f "$out/done.json" ] && { echo "== skip $out (done)"; return; }; echo "== $out $(date +%H:%M)"; "$PY" -u chunkformer.py "$@" --out "$out"; }
( while [ ! -f .v3d_done ]; do "$PY" make_report.py --runs runs --out runs/live.html --live 30 > /dev/null 2>&1; sleep 30; done ) &
rm -f .v3d_done
"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt | tail -1
grep -q "ALL PASS" runs/leak_test.txt || { echo "leak test failed, stopping"; touch .v3d_done; exit 1; }
run runs/v3d_dec3_back4 $B --layers 4 --n_dec 3     # same 15.2M params as v2_swa32, 2 layers moved backbone -> decoder
run runs/v3d_nochunk    $B --layers 6 --no_chunk    # chunk path off: local layers only
run runs/v3d_dec3_back6 $B --layers 6 --n_dec 3     # extra decoder depth on top of the full backbone (18.8M)
touch .v3d_done; wait
"$PY" make_report.py --runs runs --out runs/report.html | tail -1
"$PY" make_report.py --runs runs --out runs/live.html > /dev/null
rm -f .v3d_done; echo "### finished $(date)"
