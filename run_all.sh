#!/usr/bin/env bash
set -e

echo "=== 1. Setting up Python environment ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy lightgbm xgboost scikit-learn river matplotlib streamlit requests
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo "=== 2. Creating kind cluster & installing Knative ==="
kind create cluster --name knative
kubectl apply -f https://github.com/knative/serving/releases/download/knative-v1.15.0/serving-crds.yaml
kubectl apply -f https://github.com/knative/serving/releases/download/knative-v1.15.0/serving-core.yaml
kubectl apply -f https://github.com/knative/net-kourier/releases/download/knative-v1.15.0/kourier.yaml
kubectl patch configmap/config-network --namespace knative-serving --type merge -p '{"data":{"ingress-class":"kourier.ingress.networking.knative.dev"}}'

echo "=== 3. Building, loading & deploying functions ==="
docker build -t dev.local/fn-lightweight:v1 functions/lightweight/
docker build -t dev.local/fn-cpu-heavy:v1 functions/cpu-heavy/
docker build -t dev.local/fn-io-oriented:v1 functions/io-oriented/

kind load docker-image dev.local/fn-lightweight:v1 --name knative
kind load docker-image dev.local/fn-cpu-heavy:v1 --name knative
kind load docker-image dev.local/fn-io-oriented:v1 --name knative

kubectl apply -f functions/lightweight/service.yaml
kubectl apply -f functions/cpu-heavy/service.yaml
kubectl apply -f functions/io-oriented/service.yaml

echo "=== 4. Waiting for functions & starting port-forward ==="
kubectl wait --for=condition=Ready ksvc --all --timeout=120s
kubectl -n kourier-system port-forward service/kourier 8080:80 &
PF_PID=$!
sleep 3

echo "=== 5. Generating multi-workload telemetry ==="
python3 loadgen/generate_multi_workload.py
kill $PF_PID || true

echo "=== 6. Running drift detection & model comparison ==="
python3 models/compare_all.py

echo "=== 7. Launching Streamlit dashboard ==="
streamlit run dashboard/app.py
