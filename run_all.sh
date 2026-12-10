#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

mkdir -p data/raw data/processed data/windows results/harness results/tables results/figures

wait_scale_to_zero() {
  local svc=$1
  echo "Waiting for $svc pods to scale to zero..."
  while [ -n "$(kubectl get pods -l serving.knative.dev/service="$svc" --no-headers 2>/dev/null)" ]; do
    sleep 10
  done
}

# 1. Loadgen & feature extraction (5 replicates per scenario)
for fn in image text; do
  prefix="img"; [ "$fn" = "text" ] && prefix="txt"
  url="http://fn-${fn}.default.127.0.0.1.sslip.io:8080/"
  for sc in spike steady ramp bursty sparse; do
    for r in 1 2 3 4 5; do
      run_id="${prefix}_${sc}_r${r}"
      wait_scale_to_zero "fn-${fn}"
      python loadgen/openloop.py --url "$url" --scenario "scenarios/${sc}.json" --run-id "$run_id" --seed "$r"
      python loadgen/sanity_check.py "data/raw/${run_id}"
      python analysis/features.py --run-dir "data/raw/${run_id}" --out "data/windows/${run_id}.csv"
    done
  done
done

# 2. Tune detectors on r1-r2, test on r3-r5
tune_runs=$(printf "%s," {img,txt}_{spike,steady,ramp,bursty,sparse}_r{1,2} | sed 's/,$//')
test_runs=$(printf "%s," {img,txt}_{spike,steady,ramp,bursty,sparse}_r{3,4,5} | sed 's/,$//')
python analysis/detectors_eval.py --tune-runs "$tune_runs" --test-runs "$test_runs"

# 3. Streaming harness on test runs (r3-r5) with 3 periodic K values
for run_id in {img,txt}_{spike,steady,ramp,bursty}_r{3,4,5}; do
  python analysis/harness.py --run-id "$run_id" --strategy static --out "results/harness/${run_id}_static.csv"
  for k in 8 15 30; do
    python analysis/harness.py --run-id "$run_id" --strategy periodic --period-k "$k" --out "results/harness/${run_id}_periodic${k}.csv"
  done
  python analysis/harness.py --run-id "$run_id" --strategy drift --detector ph --stream rate --detector-params '{"delta": 0.005, "threshold": 10}' --out "results/harness/${run_id}_drift_ph.csv"
done

for run_id in {img,txt}_sparse_r{3,4,5}; do
  python analysis/harness.py --run-id "$run_id" --strategy static --init-windows 5 --train-window 5 --horizon 1 --out "results/harness/${run_id}_static.csv"
  for k in 5 10 20; do
    python analysis/harness.py --run-id "$run_id" --strategy periodic --period-k "$k" --init-windows 5 --train-window 5 --horizon 1 --out "results/harness/${run_id}_periodic${k}.csv"
  done
  python analysis/harness.py --run-id "$run_id" --strategy drift --detector ph --stream rate --detector-params '{"delta": 0.005, "threshold": 10}' --init-windows 5 --train-window 5 --horizon 1 --out "results/harness/${run_id}_drift_ph.csv"
done

# 4. Evaluations and plotting
python analysis/adaptation_eval.py --harness-dir results/harness
python analysis/warning_eval.py --harness-dir results/harness --horizon 3
python analysis/stats_and_plots.py
