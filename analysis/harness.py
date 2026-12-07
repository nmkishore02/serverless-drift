import argparse, json, os, time
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from river import drift

parser = argparse.ArgumentParser()
parser.add_argument("--run-id", required=True)
parser.add_argument("--strategy", required=True, choices=["static", "periodic", "drift"])
parser.add_argument("--period-k", type=int, default=20)
parser.add_argument("--detector", default="kswin", choices=["adwin", "ph", "kswin"])
parser.add_argument("--stream", default="error", choices=["error", "rate"])
parser.add_argument("--detector-params", default="{}")
parser.add_argument("--cooldown", type=int, default=6)
parser.add_argument("--train-window", type=int, default=60)
parser.add_argument("--init-windows", type=int, default=60)
parser.add_argument("--horizon", type=int, default=3)
parser.add_argument("--feature-cols", default="rate,iat_cv,max_conc,cold_ratio,rate_delta,p95_lag0,p50_lag0,p95_lag1,p95_lag2")
parser.add_argument("--target-col", default=None)
parser.add_argument("--out", required=True)
args = parser.parse_args()

FEATURES = [c.strip() for c in args.feature_cols.split(",") if c.strip()]
target_col = args.target_col or f"target_h{args.horizon}"

df = pd.read_csv(f"data/windows/{args.run_id}.csv")
df = df[df["has_target"] == True].copy().reset_index(drop=True)
if "iat_cv" in df.columns: df["iat_cv"] = df["iat_cv"].fillna(1.0)
if "cold_ratio" in df.columns: df["cold_ratio"] = df["cold_ratio"].fillna(0.0)

params = json.loads(args.detector_params)
if args.detector == "adwin": det = drift.ADWIN(**params)
elif args.detector == "ph": det = drift.PageHinkley(**params)
else: det = drift.KSWIN(**params)

def fit_model(X, y):
    t0 = time.perf_counter()
    m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0)
    m.fit(X, y)
    return m, time.perf_counter() - t0

init_n = args.init_windows
h = args.horizon
model, train_sec = fit_model(df[FEATURES].iloc[:init_n], df[target_col].iloc[:init_n])
total_train_sec = train_sec
retrains = 0
last_retrain_t = init_n

preds_map = {}
err_hist, rate_hist = [], []
mu_err, sd_err = None, None
mu_rate, sd_rate = df["rate"].iloc[:init_n].mean(), max(df["rate"].iloc[:init_n].std(), 1e-9)
high_thresh = np.percentile(df[target_col].iloc[:init_n], 90)

rows = []
for t in range(init_n, len(df)):
    x_t = df[FEATURES].iloc[[t]]
    y_pred = float(model.predict(x_t)[0])
    preds_map[t] = y_pred

    drift_sig = False
    retrained = False

    if args.stream == "error" and (t - h) in preds_map:
        err_val = abs(float(df[target_col].iloc[t - h]) - preds_map[t - h])
        err_hist.append(err_val)
        if mu_err is None and len(err_hist) >= min(20, init_n):
            mu_err, sd_err = np.mean(err_hist), max(np.std(err_hist), 1e-9)
        if mu_err is not None:
            det.update(float((err_val - mu_err) / sd_err))
            drift_sig = det.drift_detected
    elif args.stream == "rate":
        r_val = float(df["rate"].iloc[t])
        det.update(float((r_val - mu_rate) / sd_rate))
        drift_sig = det.drift_detected

    if args.strategy == "periodic" and (t - last_retrain_t) >= args.period_k and (t - h) >= args.train_window:
        s_idx = max(0, (t - h + 1) - args.train_window)
        model, dt = fit_model(df[FEATURES].iloc[s_idx:t - h + 1], df[target_col].iloc[s_idx:t - h + 1])
        total_train_sec += dt
        retrains += 1
        last_retrain_t = t
        retrained = True
    elif args.strategy == "drift" and drift_sig and (t - last_retrain_t) >= args.cooldown and (t - h) >= args.train_window:
        s_idx = max(0, (t - h + 1) - args.train_window)
        model, dt = fit_model(df[FEATURES].iloc[s_idx:t - h + 1], df[target_col].iloc[s_idx:t - h + 1])
        total_train_sec += dt
        retrains += 1
        last_retrain_t = t
        retrained = True

    rows.append({
        "run_id": args.run_id,
        "strategy": args.strategy,
        "t": t,
        "window_start_ts": df["window_start_ts"].iloc[t],
        "y_true": float(df[target_col].iloc[t]),
        "y_pred": y_pred,
        "retrained": retrained,
        "drift_signal": drift_sig,
        "phase": df["phase"].iloc[t],
    })

out_df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
out_df.to_csv(args.out, index=False)

mae = mean_absolute_error(out_df["y_true"], out_df["y_pred"])
rmse = root_mean_squared_error(out_df["y_true"], out_df["y_pred"])
hi = out_df["y_true"] > high_thresh
mae_hi = mean_absolute_error(out_df.loc[hi, "y_true"], out_df.loc[hi, "y_pred"]) if hi.sum() > 0 else np.nan
print(f"{args.run_id} [{args.strategy}]: MAE={mae:.2f}, RMSE={rmse:.2f}, MAE_high={mae_hi:.2f}, retrains={retrains}, train_s={total_train_sec:.2f}")
