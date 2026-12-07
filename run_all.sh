#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/serverless-drift
source .venv/bin/activate

# Start Kourier port-forward in the background and clean it up on exit
kubectl -n kourier-system port-forward service/kourier 8080:80 >/dev/null 2>&1 &
PF_PID=$!
trap "kill $PF_PID 2>/dev/null || true" EXIT
sleep 3

# 1. Load generation, sanity check, and feature extraction
for fn in image text; do
  prefix="img"
  [ "$fn" = "text" ] && prefix="txt"
  url="http://fn-${fn}.default.127.0.0.1.sslip.io:8080/"

  for sc in spike steady ramp bursty sparse; do
    run_id="${prefix}_${sc}_r1"
    echo "=== Running $run_id ==="
    python loadgen/openloop.py --url "$url" --scenario "scenarios/${sc}.json" --run-id "$run_id"
    python loadgen/sanity_check.py "data/raw/${run_id}" || true
    python analysis/features.py --run-dir "data/raw/${run_id}" --out "data/processed/${run_id}_features.csv"
    cp "data/processed/${run_id}_features.csv" "data/windows/${run_id}.csv"
  done
done

# 2. Detector evaluation
all_runs="img_spike_r1,img_steady_r1,img_ramp_r1,img_bursty_r1,img_sparse_r1,txt_spike_r1,txt_steady_r1,txt_ramp_r1,txt_bursty_r1,txt_sparse_r1"
python analysis/detectors_eval.py --tune-runs "$all_runs" --test-runs "$all_runs"

# 3. Adaptation harness (standard scenarios)
for run_id in img_spike_r1 img_steady_r1 img_ramp_r1 img_bursty_r1 txt_spike_r1 txt_steady_r1 txt_ramp_r1 txt_bursty_r1; do
  python analysis/harness.py --run-id "$run_id" --strategy static --out "data/harness/${run_id}_static.csv"
  python analysis/harness.py --run-id "$run_id" --strategy periodic --period-k 15 --out "data/harness/${run_id}_periodic.csv"
  python analysis/harness.py --run-id "$run_id" --strategy drift --detector ph --stream rate --detector-params '{"delta": 0.005, "threshold": 10}' --out "data/harness/${run_id}_drift_ph.csv"
done

# 4. Adaptation harness (sparse scenarios with smaller init/train windows)
for run_id in img_sparse_r1 txt_sparse_r1; do
  python analysis/harness.py --run-id "$run_id" --strategy static --init-windows 5 --train-window 5 --horizon 1 --out "data/harness/${run_id}_static.csv"
  python analysis/harness.py --run-id "$run_id" --strategy periodic --period-k 10 --init-windows 5 --train-window 5 --horizon 1 --out "data/harness/${run_id}_periodic.csv"
  python analysis/harness.py --run-id "$run_id" --strategy drift --detector ph --stream rate --detector-params '{"delta": 0.005, "threshold": 10}' --init-windows 5 --train-window 5 --horizon 1 --out "data/harness/${run_id}_drift_ph.csv"
done

# 5. Final evaluation and plotting
python analysis/adaptation_eval.py --harness-dir data/harness
python analysis/warning_eval.py --harness-dir data/harness
python analysis/stats_and_plots.py
