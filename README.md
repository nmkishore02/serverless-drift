# Serverless Tail-Latency Drift Evaluation (serverless-drift)

Evaluates drift detection (ADWIN, Page-Hinkley, KSWIN), drift-triggered vs. periodic vs. static retraining for tail-latency (p95) forecasting, and proactive SLO early warning on Knative serverless functions (fn-image, fn-text).

## Setup (WSL2 / Linux)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run the Analysis Pipeline (No Cluster Required)

If data/windows/*.csv already exists (50 runs: 2 functions x 5 scenarios x 5 replicates; r1-r2 tuning, r3-r5 held-out test):

    rm -f results/harness/*.csv
    bash run_all.sh | tee run_analysis.log

### Sparse-Run Windowing Constraint
Because sparse scenarios contain mostly empty 10s windows (~29-35 valid target rows per run), run_all.sh uses --init-windows 5 --train-window 5 --horizon 1 for *_sparse_* runs.

## Real Azure Functions Traces

Place downloaded Azure datasets in data/traces/:
- Azure Functions Dataset 2019: python analysis/trace_schedule.py --csv data/traces/invocations_per_function_md.anon.d01.csv --out scenarios/azure_real.json --window-mins 20 --max-rps 8
- Azure Functions Dataset 2021: python analysis/azure2021_check.py --trace-file data/traces/<azure2021_file>.csv --out-dir data/windows

## Outputs
- results/detectors_tune.csv, results/detectors_test.csv
- results/warning.csv
- results/tables/summary_by_strategy.csv, results/tables/wilcoxon_tests.csv
- results/figures/mae_comparison.png, results/figures/retrains_vs_mae.png
