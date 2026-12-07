#!/usr/bin/env bash
# v4 hybrid: chunk model (v3_x8) whose last 1-2 byte-decoder blocks use FULL causal attention over all bytes,
# so exact long-range memory is possible while the other layers stay cheap. Same protocol as v3:
#   Stage A (20 min): g1, g2, and a control g1 without the chunk path (does the chunk path add anything?).
#   Stage B (60 min): best of g1/g2 (chosen on VALIDATION bpb) vs the existing runs/v3_vanilla_60m.
# Capability suite (evalsuite.py) on every checkpoint. Results in runs/v4_* (never deleted).
PY=${PY:-.venv/Scripts/python.exe}
C="--model chunk --boundary fixed --k 4 --n_loc 1 --n_dec 3 --layers 4 --local attn --window 32 --xattn 8 --d 384 --heads 6 --L 1024 --batch 16 --lr 1.5e-3"
run() { out=$1; shift; [ -f "$out/done.json" ] && { echo "== skip $out (done)"; return; }; echo "== $out $(date +%H:%M)"; "$PY" -u chunkformer.py "$@" --out "$out"; }
best() { "$PY" -c "import json,sys,os;r=[(json.load(open(f'runs/{n}/done.json'))['val_bpb'],n) for n in sys.argv[1:] if os.path.exists(f'runs/{n}/done.json')];print(min(r)[1])" "$@"; }

( while [ ! -f .v4_done ]; do "$PY" make_report.py --runs runs --out runs/live.html --live 30 > /dev/null 2>&1; sleep 30; done ) &
rm -f .v4_done
"$PY" chunkformer.py --leak_test | tee runs/leak_test.txt | tail -1
grep -q "ALL PASS" runs/leak_test.txt || { echo "leak test failed, stopping"; touch .v4_done; exit 1; }

run runs/v4_g1         $C --n_global 1 --time_budget 1200
run runs/v4_g2         $C --n_global 2 --time_budget 1200
run runs/v4_g1_nochunk $C --n_global 1 --no_chunk --time_budget 1200
"$PY" -u evalsuite.py runs/v4_g1 runs/v4_g2 runs/v4_g1_nochunk | tail -3
A=$(best v4_g1 v4_g2); G=${A#v4_g}; echo "### stage A best: $A (n_global $G)"

run runs/${A}_60m $C --n_global $G --time_budget 3600
"$PY" -u evalsuite.py runs/${A}_60m | tail -3

touch .v4_done; wait
"$PY" chunkformer.py --summary runs
"$PY" make_report.py --runs runs --out runs/report.html | tail -1
"$PY" make_report.py --runs runs --out runs/live.html > /dev/null
rm -f .v4_done; echo "### finished $(date)"
