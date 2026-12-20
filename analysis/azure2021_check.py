import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def build_windows(fdf: pd.DataFrame, window_s: float, horizon: int = 3) -> pd.DataFrame:
    fdf = fdf.sort_values("start_ts").reset_index(drop=True)
    t0 = fdf["start_ts"].min()
    fdf["win_idx"] = np.floor((fdf["start_ts"] - t0) / window_s).astype(int)
    n_win = int(fdf["win_idx"].max()) + 1

    rows = []
    prev_rate = 0.0
    grouped = {k: v for k, v in fdf.groupby("win_idx")}

    for w in range(n_win):
        sub = grouped.get(w)
        n_req = len(sub) if sub is not None else 0
        rate = n_req / window_s
        if n_req > 0:
            p50 = float(np.percentile(sub["duration_ms"], 50))
            p95 = float(np.percentile(sub["duration_ms"], 95))
            if n_req >= 3:
                iats = np.diff(sub["start_ts"].values)
                m = np.mean(iats)
                iat_cv = float(np.std(iats) / m) if m > 0 else 1.0
            else:
                iat_cv = np.nan
            max_conc = int(max(1, np.ceil(rate * (sub["duration_ms"].mean() / 1000.0))))
        else:
            p50, p95, iat_cv, max_conc = np.nan, np.nan, np.nan, 0

        rows.append({
            "win_idx": w,
            "window_start_ts": t0 + w * window_s,
            "rate": rate,
            "iat_cv": iat_cv,
            "max_conc": max_conc,
            "cold_ratio": 0.0,
            "rate_delta": rate - prev_rate if w > 0 else 0.0,
            "phase": "azure2021",
            "p95_ms": p95,
            "p50_ms": p50,
            "n_req": n_req,
        })
        prev_rate = rate

    out = pd.DataFrame(rows)
    out["p95_lag0"] = out["p95_ms"].ffill()
    out["p50_lag0"] = out["p50_ms"].ffill()
    out["p95_lag1"] = out["p95_lag0"].shift(1).bfill()
    out["p95_lag2"] = out["p95_lag0"].shift(2).bfill()
    out["target_h3"] = out["p95_ms"].shift(-horizon)
    out["has_target"] = out["target_h3"].notna()
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-file", required=True)
    parser.add_argument("--min-invocations", type=int, default=50000)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--window-s", type=float, default=60.0)
    parser.add_argument("--out-dir", default="data/windows")
    args = parser.parse_args()

    df = pd.read_csv(args.trace_file)
    # Normalize expected Azure 2021 columns (end_timestamp in seconds, duration in seconds -> ms)
    if "end_timestamp" not in df.columns or "duration" not in df.columns:
        raise ValueError(f"Unexpected columns: {list(df.columns)}. Expected end_timestamp and duration.")

    df["duration_ms"] = df["duration"] * 1000.0
    df["start_ts"] = df["end_timestamp"] - df["duration"]

    counts = df["func"].value_counts()
    top_funcs = counts[counts >= args.min_invocations].head(args.top).index.tolist()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, func_id in enumerate(top_funcs, 1):
        fdf = df[df["func"] == func_id]
        wdf = build_windows(fdf, args.window_s)
        split_idx = int(len(wdf) * 0.60)
        wdf["split"] = ["tune" if i < split_idx else f"test_b{min(4, 1 + (i - split_idx) * 4 // max(1, len(wdf) - split_idx))}" for i in range(len(wdf))]
        wdf.to_csv(out_dir / f"az21_f{idx}.csv", index=False)

        valid = wdf[wdf["has_target"]]
        pers_mae = np.abs(valid["target_h3"] - valid["p95_lag0"]).mean()
        print(f"az21_f{idx} ({str(func_id)[:8]}): rows={len(wdf)}, persistence_MAE={pers_mae:.2f} ms")

if __name__ == "__main__":
    main()
