import argparse, json, os
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("run_dir", help="Path to run directory containing requests.csv and changes.json")
args = parser.parse_args()

df = pd.read_csv(os.path.join(args.run_dir, "requests.csv"))
with open(os.path.join(args.run_dir, "changes.json")) as f:
    changes = json.load(f)

rows = []
for ch in changes:
    sub = df[(df["sent_ts"] >= ch["start_ts"] + 10) & (df["sent_ts"] <= ch["end_ts"])]
    n = len(sub)
    if n == 0:
        continue
    ok = sub[sub["status"] == 200]
    err_share = 1.0 - (len(ok) / n)
    n_pods = ok["pod"].dropna().nunique() if "pod" in ok.columns else 0
    p50 = np.percentile(ok["e2e_ms"], 50) if len(ok) > 0 else np.nan
    p95 = np.percentile(ok["e2e_ms"], 95) if len(ok) > 0 else np.nan
    p99 = np.percentile(ok["e2e_ms"], 99) if len(ok) > 0 else np.nan
    rows.append({
        "phase": ch["phase"],
        "rate_rps": ch["rate_rps"],
        "n": n,
        "error_share": round(err_share, 4),
        "n_pods": n_pods,
        "p50": round(p50, 2),
        "p95": round(p95, 2),
        "p99": round(p99, 2),
    })

res = pd.DataFrame(rows)
print(res.to_string(index=False))
os.makedirs("results", exist_ok=True)
res.to_csv("results/capacity.txt", sep="\t", index=False)
