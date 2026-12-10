import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def parse_scenario(run_id: str) -> str:
    parts = run_id.split("_")
    return parts[1] if len(parts) >= 3 else parts[0]

def get_events(changes_path: Path, scenario: str):
    with open(changes_path) as f:
        changes = json.load(f)
    events = []
    for i in range(1, len(changes)):
        prev_r = changes[i - 1]["rate_rps"]
        curr_r = changes[i]["rate_rps"]
        if scenario == "sparse":
            if (prev_r == 0 and curr_r > 0) or (prev_r > 0 and curr_r == 0):
                events.append(changes[i]["start_ts"])
        else:
            if prev_r > 0 and abs(curr_r - prev_r) / prev_r >= 0.30:
                events.append(changes[i]["start_ts"])
    return events

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-dir", default="results/harness")
    args = parser.parse_args()

    h_dir = Path(args.harness_dir)
    rows = []

    for csv_path in sorted(h_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        run_id = str(df["run_id"].iloc[0])
        strategy = str(df["strategy"].iloc[0])
        scen = parse_scenario(run_id)
        changes_path = Path(f"data/raw/{run_id}/changes.json")
        if not changes_path.exists():
            continue

        events = get_events(changes_path, scen)
        df["abs_err"] = np.abs(df["y_true"] - df["y_pred"])

        for ev in events:
            pre = df[df["window_start_ts"] < ev].tail(12)
            post = df[df["window_start_ts"] >= ev]
            if len(pre) == 0 or len(post) == 0:
                continue

            pre_mae = pre["abs_err"].mean()
            post_mae = post.head(12)["abs_err"].mean()
            rolling = post["abs_err"].rolling(6, min_periods=6).mean().values
            rec = 60
            for idx, val in enumerate(rolling):
                if not np.isnan(val) and val <= 1.25 * pre_mae:
                    rec = idx + 1
                    break

            rows.append({
                "scenario": scen,
                "run_id": run_id,
                "event_time": ev,
                "strategy": strategy,
                "post_change_mae": post_mae,
                "recovery_windows": min(rec, 60)
            })

    out_df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    out_df.to_csv("results/adaptation.csv", index=False)
    if not out_df.empty:
        print(out_df.groupby(["scenario", "strategy"])[["post_change_mae", "recovery_windows"]].mean())

if __name__ == "__main__":
    main()
