#!/usr/bin/env bash
# v5: is the local+global win real, or just "smaller model, more data"? Both 60 min, vs runs/v3_vanilla_60m.
#   v5_lg8_60m      size-matched: 8 blocks = 3 window-32 + 1 global + 3 window-32 + 1 global (global at layers 4 and 8), no chunks
#   v5_vanilla4_60m vanilla with 4 layers (same size as the winning v4_g1_nochunk_60m control): the missing control
PY=${PY:-.venv/Scripts/python.exe}
LG="--model chunk --boundary fixed --k 4 --local attn --window 32 --no_chunk --layers 0 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3"
run() { out=$1; shift; [ -f "$out/done.json" ] && { echo "== skip $out (done)"; return; }; echo "== $out $(date +%H:%M)"; "$PY" -u chunkformer.py "$@" --out "$out"; }
( while [ ! -f .v5_done ]; do "$PY" make_report.py --runs runs --out runs/live.html --live 30 > /dev/null 2>&1; sleep 30; done ) &
rm -f .v5_done
"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt | tail -1
grep -q "ALL PASS" runs/leak_test.txt || { echo "leak test failed, stopping"; touch .v5_done; exit 1; }
run runs/v5_lg8_60m $LG --n_loc 4 --n_global_enc 1 --n_dec 4 --n_global 1 --time_budget 3600
run runs/v5_vanilla4_60m --model vanilla --layers 4 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3 --time_budget 3600
"$PY" -u evalsuite.py runs/v5_lg8_60m runs/v5_vanilla4_60m | tail -3
touch .v5_done; wait
"$PY" make_report.py --runs runs --out runs/report.html | tail -1
"$PY" make_report.py --runs runs --out runs/live.html > /dev/null
rm -f .v5_done; echo "### finished $(date)"
