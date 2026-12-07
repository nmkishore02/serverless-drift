import argparse, glob, os
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--harness-dir", default="results/harness")
parser.add_argument("--threshold", type=float, default=None, help="SLO threshold L in ms")
parser.add_argument("--horizon", type=int, default=3)
parser.add_argument("--window-s", type=int, default=10)
parser.add_argument("--out", default="results/warning.csv")
args = parser.parse_args()

files = sorted(glob.glob(os.path.join(args.harness_dir, "*.csv")))
if args.threshold is None and files:
    all_y = pd.concat([pd.read_csv(f)["y_true"] for f in files])
    L = float(np.percentile(all_y, 90))
else:
    L = args.threshold or 500.0
print(f"Using SLO threshold L = {L:.2f} ms")

def eval_series(y_true, y_pred, h, win_s):
    bad = y_true > L
    warn = y_pred > L
    tp = np.sum(bad & warn)
    fp = np.sum(~bad & warn)
    fn = np.sum(bad & ~warn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Episodes: >= 2 consecutive bad windows
    episodes = []
    i = 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j < len(bad) and bad[j]:
                j += 1
            if (j - i) >= 2:
                episodes.append((i, j))
            i = j
        else:
            i += 1

    caught = 0
    lead_times = []
    for start, _ in episodes:
        # Warning issued at t about t+h
        earliest = None
        for lookback in range(1, 13):
            t_issue = start - lookback
            if t_issue >= 0 and warn[t_issue]:
                earliest = t_issue
            elif earliest is not None:
                break
        if earliest is not None:
            caught += 1
            lead_times.append((start - earliest) * win_s)

    dur_hr = (len(y_true) * win_s) / 3600.0
    return {
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "episodes_caught_share": round(caught / len(episodes), 3) if episodes else np.nan,
        "median_lead_s": float(np.median(lead_times)) if lead_times else 0.0,
        "false_warnings_per_hr": round(fp / max(dur_hr, 1e-6), 2),
    }

rows = []
for f in files:
    df = pd.read_csv(f)
    if len(df) == 0:
        continue
    run_id = str(df["run_id"].iloc[0])
    strategy = str(df["strategy"].iloc[0])
    scenario = run_id.rsplit("_", 1)[0]
    m = eval_series(df["y_true"].values, df["y_pred"].values, args.horizon, args.window_s)
    rows.append({"scenario": scenario, "run_id": run_id, "strategy": strategy, **m})

res = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
res.to_csv(args.out, index=False)
if len(res) > 0:
    print(res.groupby(["scenario", "strategy"])[["precision", "recall", "episodes_caught_share", "median_lead_s", "false_warnings_per_hr"]].mean().round(3).to_string())
