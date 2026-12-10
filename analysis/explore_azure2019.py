import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ruptures as rpt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day-file", required=True)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    df = pd.read_csv(args.day_file)
    df = df[df["Trigger"].astype(str).str.lower() == "http"].copy()
    minute_cols = [str(i) for i in range(1, 1441)]
    df["total"] = df[minute_cols].sum(axis=1)
    df = df[(df["total"] >= 3000) & (df["total"] <= 300000)].copy()

    rows = []
    for _, r in df.iterrows():
        series = r[minute_cols].values.astype(float)
        roll = pd.Series(series).rolling(10, min_periods=1).mean()
        score = roll.max() / (roll.median() + 1.0)
        bkps = rpt.Pelt(model="l2").fit(series).predict(pen=np.var(series) * 15)
        n_cp = max(0, len(bkps) - 1)
        rows.append({
            "hash": str(r["HashFunction"])[:8],
            "full_hash": str(r["HashFunction"]),
            "total": int(r["total"]),
            "peak_per_min": int(series.max()),
            "change_score": round(float(score), 2),
            "n_cp": n_cp,
            "series": series,
            "bkps": bkps[:-1],
        })

    res = pd.DataFrame(rows).sort_values("change_score", ascending=False).head(args.top)
    print(res[["hash", "total", "peak_per_min", "change_score", "n_cp"]].to_string(index=False))

    out_dir = Path("results/azure_candidates")
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, r in res.head(5).iterrows():
        plt.figure(figsize=(10, 3))
        plt.plot(r["series"], lw=1)
        for cp in r["bkps"]:
            plt.axvline(cp, color="red", ls="--", lw=1)
        plt.title(f"{r['hash']} (score={r['change_score']}, cp={r['n_cp']})")
        plt.xlabel("Minute of Day")
        plt.ylabel("Invocations/min")
        plt.tight_layout()
        plt.savefig(out_dir / f"{r['hash']}.png", dpi=150)
        plt.close()

if __name__ == "__main__":
    main()
