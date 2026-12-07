#!/usr/bin/env bash
# v4b: the no-chunk control (local sliding-window blocks + 1 full-attention block) for 60 min,
# vs the existing runs/v3_vanilla_60m. Same flags as runs/v4_g1_nochunk. Capability suite at the end.
PY=${PY:-.venv/Scripts/python.exe}
C="--model chunk --boundary fixed --k 4 --n_loc 1 --n_dec 3 --layers 4 --local attn --window 32 --xattn 8 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3"
( while [ ! -f .v4b_done ]; do "$PY" make_report.py --runs runs --out runs/live.html --live 30 > /dev/null 2>&1; sleep 30; done ) &
rm -f .v4b_done
"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt | tail -1
grep -q "ALL PASS" runs/leak_test.txt || { echo "leak test failed, stopping"; touch .v4b_done; exit 1; }
[ -f runs/v4_g1_nochunk_60m/done.json ] || { echo "== runs/v4_g1_nochunk_60m $(date +%H:%M)"; "$PY" -u chunkformer.py $C --n_global 1 --no_chunk --time_budget 3600 --out runs/v4_g1_nochunk_60m; }
"$PY" -u evalsuite.py runs/v4_g1_nochunk_60m | tail -3
touch .v4b_done; wait
"$PY" make_report.py --runs runs --out runs/report.html | tail -1
"$PY" make_report.py --runs runs --out runs/live.html > /dev/null
rm -f .v4b_done; echo "### finished $(date)"
