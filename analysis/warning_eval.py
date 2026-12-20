import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def parse_fn_and_scen(run_id: str):
    parts = run_id.split("_")
    if len(parts) >= 3:
        return parts[0], parts[1]
    return "default", parts[0]

def eval_series(y_true, y_warn, L, horizon, window_s=10.0):
    bad = y_true > L
    warn = y_warn > L

    tp = int(np.sum(bad & warn))
    fp = int(np.sum((~bad) & warn))
    fn = int(np.sum(bad & (~warn)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Episodes: >= 2 consecutive bad windows
    episodes = []
    i = 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j < len(bad) and bad[j]:
                j += 1
            if j - i >= 2:
                episodes.append((i, j - 1))
            i = j
        else:
            i += 1

    caught = 0
    lead_times = []
    for ep_start, ep_end in episodes:
        # Check if any warning was issued before ep_start (up to 12 windows back)
        lookback_start = max(0, ep_start - 12)
        if np.any(warn[lookback_start:ep_start]):
            caught += 1
            # Earliest unbroken chain leading into ep_start
            k = ep_start - 1
            while k >= lookback_start and warn[k]:
                k -= 1
            earliest_warn_idx = k + 1
            # Warning at index k predicts k + horizon; lead time in seconds:
            lead_s = max(0.0, (ep_start - earliest_warn_idx + horizon) * window_s)
            lead_times.append(lead_s)

    ep_share = caught / len(episodes) if episodes else np.nan
    med_lead = float(np.median(lead_times)) if lead_times else 0.0
    dur_hr = (len(y_true) * window_s) / 3600.0
    fa_per_hr = fp / dur_hr if dur_hr > 0 else 0.0
    return prec, rec, ep_share, med_lead, fa_per_hr

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-dir", default="results/harness")
    parser.add_argument("--horizon", type=int, default=3)
    args = parser.parse_args()

    h_dir = Path(args.harness_dir)
    dfs = []
    for p in sorted(h_dir.glob("*.csv")):
        d = pd.read_csv(p)
        if not d.empty:
            dfs.append(d)

    if not dfs:
        print("No harness CSVs found.")
        return

    all_df = pd.concat(dfs, ignore_index=True)
    all_df[["fn", "scenario"]] = all_df["run_id"].apply(lambda x: pd.Series(parse_fn_and_scen(str(x))))

    # Compute L per function strictly from tuning runs (r1-r2) to avoid test leakage
    tune_rows = []
    target_col = f"target_h{args.horizon}"
    for wp in sorted(Path("data/windows").glob("*_r[12].csv")):
        fn, _ = parse_fn_and_scen(wp.stem)
        wdf = pd.read_csv(wp)
        if target_col in wdf.columns:
            vals = wdf[target_col].dropna().values
            for v in vals:
                tune_rows.append({"fn": fn, "y": float(v)})
    if tune_rows:
        thresholds = pd.DataFrame(tune_rows).groupby("fn")["y"].quantile(0.90).to_dict()
        print("Computed SLO thresholds from tuning runs (r1-r2)")
    else:
        thresholds = all_df.groupby("fn")["y_true"].quantile(0.90).to_dict()
        print("Warning: no tuning window CSVs found; fell back to harness y_true")
    for fn, L in thresholds.items():
        print(f"Using SLO threshold L for {fn} = {L:.2f} ms")

    rows = []
    for (fn, scen, run_id, strat), grp in all_df.groupby(["fn", "scenario", "run_id", "strategy"]):
        L = thresholds[fn]
        grp = grp.sort_values("t").reset_index(drop=True)
        y_true = grp["y_true"].values
        y_pred = grp["y_pred"].values
        prec, rec, ep_share, med_lead, fa_hr = eval_series(y_true, y_pred, L, args.horizon)
        rows.append({
            "fn": fn, "scenario": scen, "run_id": run_id, "strategy": strat,
            "precision": prec, "recall": rec, "episodes_caught_share": ep_share,
            "median_lead_s": med_lead, "false_warnings_per_hr": fa_hr
        })

        # Reactive baseline (using observed y_true shifted by horizon as proxy for current p95_lag0)
        if strat == "static":
            y_react = pd.Series(y_true).shift(args.horizon).fillna(0).values
            r_prec, r_rec, r_ep, _, r_fa = eval_series(y_true, y_react, L, 0)
            rows.append({
                "fn": fn, "scenario": scen, "run_id": run_id, "strategy": "reactive",
                "precision": r_prec, "recall": r_rec, "episodes_caught_share": r_ep,
                "median_lead_s": 0.0, "false_warnings_per_hr": r_fa
            })

    out_df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    out_df.to_csv("results/warning.csv", index=False)
    print(out_df.groupby(["fn", "scenario", "strategy"])[["precision", "recall", "episodes_caught_share", "median_lead_s", "false_warnings_per_hr"]].mean())

if __name__ == "__main__":
    main()
