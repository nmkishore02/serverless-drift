import argparse, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

parser = argparse.ArgumentParser()
parser.add_argument("--train-runs", default="")
parser.add_argument("--test-runs", required=True)
parser.add_argument("--horizon", type=int, default=3, choices=[1, 3, 6])
parser.add_argument("--train-fraction", type=float, default=None)
parser.add_argument("--tag", default="default")
args = parser.parse_args()

FEATURES = ["rate", "iat_cv", "max_conc", "cold_ratio", "rate_delta", "p95_lag0", "p50_lag0", "p95_lag1", "p95_lag2"]
target_col = f"target_h{args.horizon}"

def load_runs(run_list):
    dfs = []
    for r in [x.strip() for x in run_list.split(",") if x.strip()]:
        d = pd.read_csv(f"data/windows/{r}.csv")
        d = d[d["has_target"] == True].copy()
        d["iat_cv"] = d["iat_cv"].fillna(1.0)
        d["cold_ratio"] = d["cold_ratio"].fillna(0.0)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)

test_df = load_runs(args.test_runs)
if args.train_fraction is not None:
    first_run = args.test_runs.split(",")[0].strip()
    full_first = load_runs(first_run)
    split_idx = int(len(full_first) * args.train_fraction)
    train_df = full_first.iloc[:split_idx].copy()
    test_df = full_first.iloc[split_idx:].copy()
else:
    train_df = load_runs(args.train_runs)

X_train, y_train = train_df[FEATURES], train_df[target_col]
X_test, y_test = test_df[FEATURES], test_df[target_col]
high_thresh = np.percentile(y_train, 90)

models = {
    "Persistence": None,
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=0),
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0),
}

results = []
xgb_preds = None

for name, model in models.items():
    if model is None:
        preds = test_df["p95_lag0"].values
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    if name == "XGBoost":
        xgb_preds = preds

    def score_slice(y_t, y_p, phase_name):
        mae = mean_absolute_error(y_t, y_p)
        rmse = root_mean_squared_error(y_t, y_p)
        hi_mask = y_t > high_thresh
        mae_hi = mean_absolute_error(y_t[hi_mask], y_p[hi_mask]) if hi_mask.sum() > 0 else np.nan
        results.append({"model": name, "phase": phase_name, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAE_high": round(mae_hi, 2) if not np.isnan(mae_hi) else np.nan})

    score_slice(y_test, preds, "OVERALL")
    for ph, grp in test_df.groupby("phase"):
        idx = grp.index
        score_slice(y_test.loc[idx], preds[test_df.index.get_indexer(idx)], ph)

res_df = pd.DataFrame(results)
os.makedirs("results", exist_ok=True)
res_df.to_csv(f"results/baselines_{args.tag}.csv", index=False)
print(res_df[res_df["phase"] == "OVERALL"].to_string(index=False))

plt.figure(figsize=(12, 4), dpi=150)
plt.plot(y_test.values, label="Actual p95", color="black", linewidth=1.2)
plt.plot(xgb_preds, label="XGBoost Pred", color="tab:blue", alpha=0.85)
plt.title(f"Actual vs XGBoost Predicted p95 ({args.tag})")
plt.xlabel("Window Index")
plt.ylabel("Latency (ms)")
plt.legend()
plt.tight_layout()
plt.savefig(f"results/baselines_{args.tag}.png")
plt.close()
