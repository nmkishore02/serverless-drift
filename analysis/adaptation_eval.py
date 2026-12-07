import argparse, glob, json, os
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--harness-dir", default="results/harness")
parser.add_argument("--out", default="results/adaptation.csv")
args = parser.parse_args()

rows = []
for path in sorted(glob.glob(os.path.join(args.harness_dir, "*.csv"))):
    df = pd.read_csv(path)
    if len(df) == 0:
        continue
    run_id = str(df["run_id"].iloc[0])
    strategy = str(df["strategy"].iloc[0])
    scenario = run_id.rsplit("_", 1)[0]
    changes_path = f"data/raw/{run_id}/changes.json"
    if not os.path.exists(changes_path):
        continue
    with open(changes_path) as f:
        changes = json.load(f)

    events = []
    for i in range(1, len(changes)):
        pr, cr = changes[i - 1]["rate_rps"], changes[i]["rate_rps"]
        if (scenario == "sparse" and ((pr == 0 and cr > 0) or (pr > 0 and cr == 0))) or \
           (pr > 0 and abs(cr - pr) / pr >= 0.30):
            events.append(changes[i]["start_ts"])

    df["abs_err"] = np.abs(df["y_true"] - df["y_pred"])
    for ev_ts in events:
        pre = df[df["window_start_ts"] < ev_ts].tail(12)
        post = df[df["window_start_ts"] >= ev_ts].head(60).reset_index(drop=True)
        if len(pre) < 6 or len(post) < 12:
            continue
        pre_mae = pre["abs_err"].mean()
        post_mae = post["abs_err"].iloc[:12].mean()
        rolling_mae = post["abs_err"].rolling(6).mean()
        rec_idx = rolling_mae[rolling_mae <= 1.25 * pre_mae].index
        rec_win = int(rec_idx[0]) if len(rec_idx) > 0 else 60
        rows.append({
            "scenario": scenario,
            "run_id": run_id,
            "event_time": ev_ts,
            "strategy": strategy,
            "post_change_mae": round(post_mae, 2),
            "recovery_windows": rec_win,
        })

res = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
res.to_csv(args.out, index=False)
if len(res) > 0:
    print(res.groupby(["scenario", "strategy"])[["post_change_mae", "recovery_windows"]].mean().round(2).to_string())
else:
    print("No adaptation events evaluated yet.")
