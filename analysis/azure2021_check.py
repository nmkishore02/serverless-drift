import argparse, os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

parser = argparse.ArgumentParser()
parser.add_argument("--trace-file", required=True)
parser.add_argument("--min-invocations", type=int, default=50000)
parser.add_argument("--top", type=int, default=3)
parser.add_argument("--window-s", type=int, default=60)
parser.add_argument("--out-dir", default="data/windows")
args = parser.parse_args()

df = pd.read_csv(args.trace_file)
# Azure 2021 columns: app, func, end_timestamp (s), duration (s) -> convert to ms
df["duration_ms"] = df["duration"] * 1000.0
df["start_ts"] = df["end_timestamp"] - df["duration"]

counts = df["func"].value_counts()
top_funcs = counts[counts >= args.min_invocations].head(args.top).index.tolist()
os.makedirs(args.out_dir, exist_ok=True)

for idx, func_id in enumerate(top_funcs, 1):
    sub = df[df["func"] == func_id].sort_values("start_ts").reset_index(drop=True)
    t0, t1 = sub["start_ts"].iloc[0], sub["start_ts"].iloc[-1]
    n_win = int(np.floor((t1 - t0) / args.window_s)) + 1
    rows = []
    prev_rate, last_p95, last_p50 = np.nan, np.nan, np.nan
    p95_hist = []

    for w in range(n_win):
        ws, we = t0 + w * args.window_s, t0 + (w + 1) * args.window_s
        w_df = sub[(sub["start_ts"] >= ws) & (sub["start_ts"] < we)]
        n_req = len(w_df)
        rate = n_req / args.window_s
        p50_ms = float(np.percentile(w_df["duration_ms"], 50)) if n_req > 0 else np.nan
        p95_ms = float(np.percentile(w_df["duration_ms"], 95)) if n_req > 0 else np.nan
        if n_req > 0:
            last_p95, last_p50 = p95_ms, p50_ms
        iat_cv = float(np.std(np.diff(w_df["start_ts"])) / np.mean(np.diff(w_df["start_ts"]))) if n_req >= 3 else 1.0
        max_conc = int(((sub["start_ts"] < we) & (sub["end_timestamp"] > ws)).sum())
        rate_delta = (rate - prev_rate) if not np.isnan(prev_rate) else 0.0
        prev_rate = rate

        p95_lag0 = p95_ms if not np.isnan(p95_ms) else last_p95
        p50_lag0 = p50_ms if not np.isnan(p50_ms) else last_p50
        p95_lag1 = p95_hist[-1] if len(p95_hist) >= 1 else p95_lag0
        p95_lag2 = p95_hist[-2] if len(p95_hist) >= 2 else p95_lag1
        p95_hist.append(p95_lag0)

        rows.append({
            "run_id": f"az2021_f{idx}", "window_start_ts": ws, "n_req": n_req, "rate": rate,
            "iat_cv": iat_cv, "max_conc": max_conc, "rate_delta": rate_delta,
            "p95_lag0": p95_lag0, "p50_lag0": p50_lag0, "p95_lag1": p95_lag1, "p95_lag2": p95_lag2,
            "p95_ms": p95_ms, "phase": "azure2021"
        })

    w_out = pd.DataFrame(rows)
    w_out["target_h3"] = w_out["p95_ms"].shift(-3)
    w_out["has_target"] = w_out["target_h3"].notna() & w_out["p95_lag0"].notna()
    out_path = os.path.join(args.out_dir, f"az2021_f{idx}.csv")
    w_out.to_csv(out_path, index=False)
    valid = w_out[w_out["has_target"]]
    pers_mae = mean_absolute_error(valid["target_h3"], valid["p95_lag0"]) if len(valid) > 0 else np.nan
    print(f"Saved {out_path} ({len(w_out)} rows), Persistence MAE = {pers_mae:.2f} ms")
