import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--window-s", type=float, default=10.0)
    parser.add_argument("--warmup-s", type=float, default=60.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    df = pd.read_csv(run_dir / "requests.csv")
    with open(run_dir / "changes.json") as f:
        changes = json.load(f)

    if df.empty:
        raise ValueError(f"Empty requests.csv in {run_dir}")

    run_id = str(df["run_id"].iloc[0])
    t_min = df["sent_ts"].min() + args.warmup_s
    df = df[df["sent_ts"] >= t_min].copy()
    if df.empty:
        raise ValueError("No requests left after warmup")

    t_start = df["sent_ts"].min()
    t_end = df["sent_ts"].max()
    n_win = int(np.floor((t_end - t_start) / args.window_s)) + 1

    df["end_ts"] = df["sent_ts"] + (df["e2e_ms"] / 1000.0)

    rows = []
    prev_rate = 0.0
    last_p95 = np.nan
    last_p50 = np.nan

    for w in range(n_win):
        w_start = t_start + w * args.window_s
        w_end = w_start + args.window_s

        sub = df[(df["sent_ts"] >= w_start) & (df["sent_ts"] < w_end)]
        n_req = len(sub)
        ok = sub[sub["status"] == 200]
        n_ok = len(ok)
        rate = n_req / args.window_s
        err_share = (n_req - n_ok) / n_req if n_req > 0 else 0.0

        if n_ok > 0:
            p50 = float(np.percentile(ok["e2e_ms"], 50))
            p95 = float(np.percentile(ok["e2e_ms"], 95))
            cold_ratio = float((ok["cold"].astype(str).str.lower() == "true").mean())
            last_p95, last_p50 = p95, p50
        else:
            p50, p95, cold_ratio = np.nan, np.nan, np.nan

        if n_req >= 3:
            iats = np.diff(np.sort(sub["sent_ts"].values))
            mean_iat = np.mean(iats)
            iat_cv = float(np.std(iats) / mean_iat) if mean_iat > 0 else 1.0
        else:
            iat_cv = np.nan

        # In-flight requests during [w_start, w_end)
        in_flight = df[(df["sent_ts"] < w_end) & (df["end_ts"] > w_start)]
        if len(in_flight) > 0:
            events = []
            for s, e in zip(in_flight["sent_ts"], in_flight["end_ts"]):
                events.append((max(s, w_start), 1))
                events.append((min(e, w_end), -1))
            events.sort(key=lambda x: (x[0], x[1]))
            conc, max_conc = 0, 0
            for _, delta in events:
                conc += delta
                if conc > max_conc:
                    max_conc = conc
        else:
            max_conc = 0

        # Dominant phase
        phase_name = "unknown"
        best_overlap = -1.0
        for ch in changes:
            overlap = min(w_end, ch["end_ts"]) - max(w_start, ch["start_ts"])
            if overlap > best_overlap:
                best_overlap = overlap
                phase_name = ch["phase"]

        rows.append({
            "run_id": run_id,
            "window_start_ts": w_start,
            "rate": rate,
            "iat_cv": iat_cv,
            "max_conc": max_conc,
            "cold_ratio": cold_ratio,
            "rate_delta": rate - prev_rate if w > 0 else 0.0,
            "p95_ms": p95,
            "p50_ms": p50,
            "n_req": n_req,
            "n_ok": n_ok,
            "err_share": err_share,
            "phase": phase_name,
        })
        prev_rate = rate

    out_df = pd.DataFrame(rows)
    out_df["p95_lag0"] = out_df["p95_ms"].ffill()
    out_df["p50_lag0"] = out_df["p50_ms"].ffill()
    out_df["p95_lag1"] = out_df["p95_lag0"].shift(1).bfill()
    out_df["p95_lag2"] = out_df["p95_lag0"].shift(2).bfill()

    out_df["target_h1"] = out_df["p95_ms"].shift(-1)
    out_df["target_h3"] = out_df["p95_ms"].shift(-3)
    out_df["target_h6"] = out_df["p95_ms"].shift(-6)

    out_df["has_h1"] = out_df["target_h1"].notna()
    out_df["has_h3"] = out_df["target_h3"].notna()
    out_df["has_h6"] = out_df["target_h6"].notna()
    out_df["has_target"] = out_df["has_h1"]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"{run_id}: rows={len(out_df)}, empty={(out_df['n_ok']==0).sum()}, mean_rate={out_df['rate'].mean():.2f}, mean_p95={out_df['p95_ms'].mean():.2f}")

if __name__ == "__main__":
    main()
