import argparse, json, os
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True)
parser.add_argument("--window-s", type=int, default=10)
parser.add_argument("--warmup-s", type=int, default=60)
parser.add_argument("--out", required=True)
args = parser.parse_args()

df = pd.read_csv(os.path.join(args.run_dir, "requests.csv"))
with open(os.path.join(args.run_dir, "changes.json")) as f:
    changes = json.load(f)

run_id = str(df["run_id"].iloc[0]) if len(df) > 0 else os.path.basename(args.run_dir.rstrip("/"))
t_min = df["sent_ts"].min() + args.warmup_s
df = df[df["sent_ts"] >= t_min].sort_values("sent_ts").reset_index(drop=True)

if len(df) == 0:
    raise SystemExit("No requests remaining after warmup.")

t_start = df["sent_ts"].iloc[0]
t_end = df["sent_ts"].iloc[-1]
n_windows = int(np.floor((t_end - t_start) / args.window_s)) + 1

df["end_ts"] = df["sent_ts"] + (df["e2e_ms"].fillna(0) / 1000.0)

def get_phase(ws, we):
    best_p, best_ov = "unknown", -1.0
    for ch in changes:
        ov = max(0.0, min(we, ch["end_ts"]) - max(ws, ch["start_ts"]))
        if ov > best_ov:
            best_ov = ov
            best_p = ch["phase"]
    return best_p

rows = []
prev_rate = np.nan
last_p95, last_p50 = np.nan, np.nan
p95_hist = []

for w in range(n_windows):
    ws = t_start + w * args.window_s
    we = ws + args.window_s
    sub = df[(df["sent_ts"] >= ws) & (df["sent_ts"] < we)]
    n_req = len(sub)
    ok = sub[sub["status"] == 200]
    n_ok = len(ok)
    rate = n_req / args.window_s
    err_share = (n_req - n_ok) / n_req if n_req > 0 else 0.0

    if n_ok > 0:
        p50_ms = float(np.percentile(ok["e2e_ms"], 50))
        p95_ms = float(np.percentile(ok["e2e_ms"], 95))
        cold_ratio = float((ok["cold"].astype(str).str.lower() == "true").mean())
        last_p95, last_p50 = p95_ms, p50_ms
    else:
        p50_ms, p95_ms, cold_ratio = np.nan, np.nan, np.nan

    if n_req >= 3:
        gaps = np.diff(sub["sent_ts"].values)
        mean_g = np.mean(gaps)
        iat_cv = float(np.std(gaps) / mean_g) if mean_g > 0 else 1.0
    else:
        iat_cv = np.nan

    # Max concurrency including requests started earlier and still in flight
    active = df[(df["sent_ts"] < we) & (df["end_ts"] > ws)]
    if len(active) > 0:
        events = []
        for s_t, e_t in zip(active["sent_ts"], active["end_ts"]):
            events.append((max(ws, s_t), 1))
            events.append((min(we, e_t), -1))
        events.sort(key=lambda x: (x[0], x[1]))
        cur, max_conc = 0, 0
        for _, d in events:
            cur += d
            if cur > max_conc:
                max_conc = cur
    else:
        max_conc = 0

    rate_delta = (rate - prev_rate) if not np.isnan(prev_rate) else 0.0
    prev_rate = rate

    p95_lag0 = p95_ms if not np.isnan(p95_ms) else last_p95
    p50_lag0 = p50_ms if not np.isnan(p50_ms) else last_p50
    p95_lag1 = p95_hist[-1] if len(p95_hist) >= 1 else p95_lag0
    p95_lag2 = p95_hist[-2] if len(p95_hist) >= 2 else p95_lag1
    p95_hist.append(p95_lag0)

    rows.append({
        "run_id": run_id,
        "window_start_ts": ws,
        "n_req": n_req,
        "n_ok": n_ok,
        "rate": rate,
        "err_share": err_share,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "iat_cv": iat_cv,
        "max_conc": max_conc,
        "cold_ratio": cold_ratio,
        "rate_delta": rate_delta,
        "p95_lag0": p95_lag0,
        "p50_lag0": p50_lag0,
        "p95_lag1": p95_lag1,
        "p95_lag2": p95_lag2,
        "phase": get_phase(ws, we),
    })

out_df = pd.DataFrame(rows)
for h in [1, 3, 6]:
    out_df[f"target_h{h}"] = out_df["p95_ms"].shift(-h)

out_df["has_target"] = out_df["target_h1"].notna() & out_df["target_h3"].notna() & out_df["target_h6"].notna() & out_df["p95_lag0"].notna()

os.makedirs(os.path.dirname(args.out), exist_ok=True)
out_df.to_csv(args.out, index=False)
print(f"Saved {args.out}: rows={len(out_df)}, empty_windows={(out_df['n_ok']==0).sum()}, mean_rate={out_df['rate'].mean():.2f}, mean_p95={out_df['p95_ms'].mean():.2f}")
