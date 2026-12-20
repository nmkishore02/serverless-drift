import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Convert Azure Functions 2019 per-minute CSV to an openloop scenario JSON.")
    p.add_argument("--csv", required=True, help="Path to invocations_per_function_md.anon.d01.csv")
    p.add_argument("--out", default="scenarios/azure_real.json")
    p.add_argument("--window-mins", type=int, default=20, help="Slice length in minutes")
    p.add_argument("--max-rps", type=float, default=8.0, help="Peak RPS cap for local Knative cluster")
    p.add_argument("--row-idx", type=int, default=None, help="Optional specific function row index")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    minute_cols = [c for c in df.columns if c.isdigit()]
    counts = df[minute_cols].fillna(0).values

    if args.row_idx is not None:
        idx = args.row_idx
    else:
        totals = counts.sum(axis=1)
        stds = counts.std(axis=1)
        mask = (totals > 1000) & (counts.max(axis=1) > 20)
        candidates = mask.nonzero()[0]
        idx = int(candidates[stds[candidates].argmax()])

    series = counts[idx][: args.window_mins]
    raw_rps = series / 60.0
    peak = raw_rps.max()
    scale = (args.max_rps / peak) if peak > 0 else 1.0
    scaled_rps = [round(float(r * scale), 3) for r in raw_rps]

    scenario = {
        "name": "azure_real",
        "source": f"AzureFunctions2019_row_{idx}",
        "scale_factor": round(float(scale), 4),
        "phases": [
            {"name": f"min_{i}", "duration_s": 60, "rate_rps": r}
            for i, r in enumerate(scaled_rps)
        ],
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(scenario, f, indent=2)

    print(f"Saved {args.out} | row={idx} | peak_raw_rps={peak:.2f} | peak_scaled_rps={max(scaled_rps):.2f}")


if __name__ == "__main__":
    main()
