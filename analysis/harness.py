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
df["win_idx"] = np.arange(len(df))
df = df[df[target_col].notna()].copy().reset_index(drop=True)
if "iat_cv" in df.columns:
    df["iat_cv"] = df["iat_cv"].fillna(1.0)
if "cold_ratio" in df.columns:
    df["cold_ratio"] = df["cold_ratio"].fillna(0.0)

params = json.loads(args.detector_params)
if args.detector == "adwin":
    det = drift.ADWIN(**params)
elif args.detector == "ph":
    det = drift.PageHinkley(**params)
else:
    det = drift.KSWIN(**params)

def fit_model(X, y):
    t0 = time.perf_counter()
    m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0)
    m.fit(X, y)
    return m, time.perf_counter() - t0

init_n = min(args.init_windows, max(5, len(df) // 3))
h = args.horizon
model, train_sec = fit_model(df[FEATURES].iloc[:init_n], df[target_col].iloc[:init_n])
total_train_sec = train_sec
retrains = 0
last_retrain_win = int(df["win_idx"].iloc[init_n - 1])

preds_by_win = {}
err_hist = []
mu_err, sd_err = None, None
mu_rate, sd_rate = df["rate"].iloc[:init_n].mean(), max(df["rate"].iloc[:init_n].std(), 1e-9)
high_thresh = np.percentile(df[target_col].iloc[:init_n], 90)

rows = []
for t in range(init_n, len(df)):
    w_idx = int(df["win_idx"].iloc[t])
    x_t = df[FEATURES].iloc[[t]]
    y_pred = float(model.predict(x_t)[0])
    preds_by_win[w_idx] = y_pred

    drift_sig = False
    retrained = False

    # Only use ground-truth labels whose target window (w_past + h) has already elapsed (<= w_idx)
    mature_mask = (df["win_idx"].iloc[:t] + h) <= w_idx
    mature_df = df.iloc[:t][mature_mask]

    if args.stream == "error" and (w_idx - h) in preds_by_win:
        past_row = df[df["win_idx"] == (w_idx - h)]
        if not past_row.empty:
            err_val = abs(float(past_row[target_col].iloc[0]) - preds_by_win[w_idx - h])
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

    can_retrain = len(mature_df) >= min(args.train_window, init_n)
    if args.strategy == "periodic" and (w_idx - last_retrain_win) >= args.period_k and can_retrain:
        train_sub = mature_df.tail(args.train_window)
        model, dt = fit_model(train_sub[FEATURES], train_sub[target_col])
        total_train_sec += dt
        retrains += 1
        last_retrain_win = w_idx
        retrained = True
    elif args.strategy == "drift" and drift_sig and (w_idx - last_retrain_win) >= args.cooldown and can_retrain:
        train_sub = mature_df.tail(args.train_window)
        model, dt = fit_model(train_sub[FEATURES], train_sub[target_col])
        total_train_sec += dt
        retrains += 1
        last_retrain_win = w_idx
        retrained = True

    rows.append({
        "run_id": args.run_id,
        "strategy": args.strategy,
        "t": w_idx,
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
