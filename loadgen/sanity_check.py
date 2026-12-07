import argparse, json, os
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("run_dir", help="Path to run directory")
args = parser.parse_args()

df = pd.read_csv(os.path.join(args.run_dir, "requests.csv"))
with open(os.path.join(args.run_dir, "changes.json")) as f:
    changes = json.load(f)

scenario = str(df["scenario"].iloc[0]) if len(df) > 0 else ""
ok = df[df["status"] == 200]
checks = []

c1 = (len(ok) / len(df)) >= 0.95 if len(df) > 0 else False
checks.append(("1. >=95% status 200", c1))

c2 = (ok["e2e_ms"].min() > 5 and 10 <= ok["e2e_ms"].median() <= 5000) if len(ok) > 0 else False
checks.append(("2. Realistic e2e_ms", c2))

cold_col = ok["cold"].astype(str).str.lower() == "true"
cold_share = cold_col.mean() if len(ok) > 0 else 1.0
c3 = (cold_share < 0.20) and (cold_col.sum() >= 1 if scenario in ["sparse", "spike"] else True)
checks.append(("3. Cold starts valid", c3))

n_pods = ok["pod"].dropna().nunique() if "pod" in ok.columns else 0
c4 = (n_pods > 1) if scenario in ["spike", "ramp", "bursty"] else True
checks.append(("4. Multi-pod scaling", c4))

c5_inc = df["sent_ts"].is_monotonic_increasing
c5_cnt = True
for ch in changes:
    if ch["rate_rps"] > 0:
        expected = ch["rate_rps"] * (ch["end_ts"] - ch["start_ts"])
        actual = len(df[(df["sent_ts"] >= ch["start_ts"]) & (df["sent_ts"] <= ch["end_ts"])])
        if expected > 10 and abs(actual - expected) / expected > 0.10:
            c5_cnt = False
checks.append(("5. Timestamps & phase rates", c5_inc and c5_cnt))

c6 = True
for ch in changes:
    if ch["rate_rps"] > 0:
        sub = df[(df["sent_ts"] >= ch["start_ts"]) & (df["sent_ts"] <= ch["end_ts"])]["sent_ts"]
        if len(sub) > 1 and sub.diff().max() > 30.0:
            c6 = False
checks.append(("6. No >30s gaps in active phases", c6))

for name, passed in checks:
    print(f"{'PASS' if passed else 'FAIL'} - {name}")

verdict = all(p for _, p in checks)
print(f"\nVERDICT: {'PASS' if verdict else 'FAIL'}")
