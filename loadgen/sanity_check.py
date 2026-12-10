import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    df = pd.read_csv(run_dir / "requests.csv")
    with open(run_dir / "changes.json") as f:
        changes = json.load(f)

    scen = str(df["scenario"].iloc[0]) if not df.empty else ""
    ok = df[df["status"] == 200]

    # 1. >=95% status 200
    c1 = (len(ok) / len(df)) >= 0.95 if len(df) > 0 else False

    # 2. Realistic e2e_ms
    c2 = (ok["e2e_ms"].min() > 5.0) and (10.0 <= ok["e2e_ms"].median() <= 2000.0) if len(ok) > 0 else False

    # 3. Cold starts valid
    cold_share = (ok["cold"].astype(str).str.lower() == "true").mean() if len(ok) > 0 else 1.0
    has_cold = (ok["cold"].astype(str).str.lower() == "true").any() if len(ok) > 0 else False
    c3 = (cold_share < 0.20) and (has_cold if scen in ("sparse", "spike") else True)

    # 4. Multi-pod scaling
    n_pods = ok["pod"].dropna().nunique()
    c4 = (n_pods > 1) if scen in ("spike", "ramp", "bursty") else True

    # 5. Timestamps increasing & phase rates within tolerance (relaxed for short phases)
    ts_inc = df["sent_ts"].is_monotonic_increasing
    rate_ok = True
    for ch in changes:
        dur = ch["end_ts"] - ch["start_ts"]
        exp = ch["rate_rps"] * dur
        actual = len(df[(df["sent_ts"] >= ch["start_ts"]) & (df["sent_ts"] < ch["end_ts"])])
        if exp > 0:
            tol = max(0.10 * exp, 5.0) if dur < 60 else 0.10 * exp
            if abs(actual - exp) > tol:
                rate_ok = False
                break
    c5 = ts_inc and rate_ok

    # 6. No >30s gaps in active phases
    c6 = True
    for ch in changes:
        if ch["rate_rps"] > 0:
            sub = df[(df["sent_ts"] >= ch["start_ts"]) & (df["sent_ts"] < ch["end_ts"])]["sent_ts"].sort_values()
            if len(sub) > 1 and sub.diff().max() > 30.0:
                c6 = False
                break

    checks = [
        ("1. >=95% status 200", c1),
        ("2. Realistic e2e_ms", c2),
        ("3. Cold starts valid", c3),
        ("4. Multi-pod scaling", c4),
        ("5. Timestamps & phase rates", c5),
        ("6. No >30s gaps in active phases", c6),
    ]
    for name, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    verdict = all(p for _, p in checks)
    print(f"\nVERDICT: {'PASS' if verdict else 'FAIL'}")
    raise SystemExit(0 if verdict else 1)

if __name__ == "__main__":
    main()
