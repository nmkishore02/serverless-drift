import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import ruptures as rpt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day-file", required=True)
    parser.add_argument("--func-hash", required=True)
    parser.add_argument("--start-min", type=int, required=True)
    parser.add_argument("--length-min", type=int, required=True)
    parser.add_argument("--peak-rps", type=float, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.day_file)
    match = df[df["HashFunction"].astype(str).str.startswith(args.func_hash)]
    if match.empty:
        raise ValueError(f"No function found starting with {args.func_hash}")

    row = match.iloc[0]
    cols = [str(m) for m in range(args.start_min, args.start_min + args.length_min)]
    counts = row[cols].values.astype(float)
    max_rps = counts.max() / 60.0
    scale = args.peak_rps / max_rps if max_rps > 0 else 1.0

    phases = []
    scaled_rps = []
    for m, c in zip(cols, counts):
        r = round(float((c / 60.0) * scale), 4)
        scaled_rps.append(r)
        phases.append({"name": f"min_{m}", "duration_s": 60, "rate_rps": r})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"name": out_path.stem, "phases": phases}, f, indent=2)

    bkps = rpt.Pelt(model="l2").fit(np.array(scaled_rps)).predict(pen=np.var(scaled_rps) * 5)
    meta = {
        "day_file": args.day_file,
        "func_hash": str(row["HashFunction"]),
        "start_min": args.start_min,
        "length_min": args.length_min,
        "scale": scale,
        "counts": counts.tolist(),
        "offline_detected_changepoints_min_offset": [int(b) for b in bkps[:-1]],
    }
    with open(f"{args.out}.meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {args.out} ({len(phases)} phases, scale={scale:.3f})")

if __name__ == "__main__":
    main()
