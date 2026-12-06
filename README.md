# Workload-Drift-Aware Latency Prediction for Serverless Computing

A local, end-to-end implementation of closed-loop streaming drift detection (`river` ADWIN, Page-Hinkley, KSWIN) combined with dynamic quantile regression (LightGBM, XGBoost, Random Forest, PyTorch LSTM) to forecast tail latency (p95) and issue early SLA violation warnings on Knative Serving.

## Architecture
* **Serverless Runtime:** Local `kind` Kubernetes cluster with Knative Serving and Kourier ingress.
* **Multi-Workload Functions:**
  * `fn-lightweight` (`functions/lightweight/`)
  * `fn-cpu-heavy` (`functions/cpu-heavy/`)
  * `fn-io-oriented` (`functions/io-oriented/`)
* **Load Generator (`loadgen/generate_multi_workload.py`):** Simulates `steady`, `gradual_ramp`, `diurnal`, `sudden_spike`, and `pattern_switching` traffic phases and logs telemetry to `data/multi_workload_telemetry.csv`.
* **Drift & Prediction Engine (`models/compare_all.py`):** Benchmarks ADWIN, Page-Hinkley, and KSWIN drift detectors, and compares Static, Periodic Retraining, and Drift-Adaptive models (LightGBM, XGBoost, Random Forest, PyTorch LSTM).
* **Dashboard (`dashboard/app.py`):** Interactive Streamlit dashboard for visualizing telemetry, phase breakdowns, model comparisons, and prediction plots.

## Quick Start (WSL2 / Ubuntu)

1. **Activate the Python environment:**
   ```bash
   cd /mnt/d/serverless-drift
   source .venv/bin/activate
