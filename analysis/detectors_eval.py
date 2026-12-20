import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from river.drift import ADWIN, PageHinkley, KSWIN

FEATURES = ["rate", "iat_cv", "max_conc", "cold_ratio", "rate_delta", "p95_lag0", "p50_lag0", "p95_lag1", "p95_lag2"]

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
        elif scenario == "ramp":
            if prev_r > 0 and abs(curr_r - prev_r) / prev_r >= 0.10:
                events.append(changes[i]["start_ts"])
        else:
            if prev_r > 0 and abs(curr_r - prev_r) / prev_r >= 0.30:
                events.append(changes[i]["start_ts"])
    return events

def build_streams(run_id: str, horizon: int):
    df = pd.read_csv(f"data/windows/{run_id}.csv")
    target_col = f"target_h{horizon}"
    df = df[df[target_col].notna()].copy().reset_index(drop=True)
    for c in ["iat_cv"]:
        df[c] = df[c].fillna(1.0)
    df["cold_ratio"] = df["cold_ratio"].fillna(0.0)

    init_n = min(60, max(10, len(df) // 4))
    X = df[FEATURES].values
    y = df[target_col].values

    # Train on first half of init_n, evaluate out-of-sample on second half for standardization
    split = max(5, init_n // 2)
    model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0)
    model.fit(X[:split], y[:split])

    preds = model.predict(X[split:])
    errs = np.abs(y[split:] - preds)
    err_mean = np.mean(errs[:split]) if len(errs) >= split else np.mean(errs)
    err_std = np.std(errs[:split]) if len(errs) >= split else np.std(errs)
    err_std = err_std if err_std > 1e-6 else 1.0
    err_stream = (errs - err_mean) / err_std

    rates = df["rate"].values[split:]
    r_mean = np.mean(rates[:split]) if len(rates) >= split else np.mean(rates)
    r_std = np.std(rates[:split]) if len(rates) >= split else np.std(rates)
    r_std = r_std if r_std > 1e-6 else 1.0
    rate_stream = (rates - r_mean) / r_std

    timestamps_rate = df["window_start_ts"].values[split:] + 10.0  # stamp with window_end_ts
    timestamps_err = timestamps_rate + horizon * 10.0  # error is known only h windows later
    duration_hr = (timestamps_rate[-1] - timestamps_rate[0]) / 3600.0 if len(timestamps_rate) > 1 else 1.0
    return timestamps_err, timestamps_rate, err_stream, rate_stream, duration_hr

def score_detector(det_fn, stream, timestamps, events, duration_hr):
    det = det_fn()
    detections = []
    for ts, val in zip(timestamps, stream):
        det.update(float(val))
        if det.drift_detected:
            detections.append(ts)

    matched_dets = set()
    delays = []
    misses = 0
    for ev in events:
        hits = [d for d in detections if ev <= d <= ev + 120.0]
        if hits:
            first_hit = min(hits)
            delays.append(first_hit - ev)
            for h in hits:
                matched_dets.add(h)
        else:
            misses += 1

    false_alarms = len([d for d in detections if d not in matched_dets])
    miss_rate = misses / len(events) if events else 0.0
    fa_per_hr = false_alarms / duration_hr if duration_hr > 0 else 0.0
    mean_delay = float(np.mean(delays)) if delays else np.nan
    return mean_delay, miss_rate, fa_per_hr

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune-runs", required=True)
    parser.add_argument("--test-runs", required=True)
    parser.add_argument("--horizon", type=int, default=3)
    args = parser.parse_args()

    tune_runs = [r.strip() for r in args.tune_runs.split(",") if r.strip()]
    test_runs = [r.strip() for r in args.test_runs.split(",") if r.strip()]

    configs = []
    for d in [0.0005, 0.002, 0.01, 0.05]:
        configs.append(("adwin", {"delta": d}, lambda d=d: ADWIN(delta=d)))
    for d in [0.005, 0.05, 0.5]:
        for th in [5, 20, 50, 100]:
            configs.append(("ph", {"min_instances": 10, "delta": d, "threshold": th}, lambda d=d, th=th: PageHinkley(min_instances=10, delta=d, threshold=th)))
    for a in [0.001, 0.005, 0.01]:
        for ws in [60, 100]:
            for ss in [20, 30]:
                configs.append(("kswin", {"alpha": a, "window_size": ws, "stat_size": ss, "seed": 0}, lambda a=a, ws=ws, ss=ss: KSWIN(alpha=a, window_size=ws, stat_size=ss, seed=0)))

    tune_rows = []
    for run_id in tune_runs:
        scen = parse_scenario(run_id)
        events = get_events(Path(f"data/raw/{run_id}/changes.json"), scen)
        ts_err, ts_rate, err_s, rate_s, dur_hr = build_streams(run_id, args.horizon)
        for stream_name, stream, ts in [("error", err_s, ts_err), ("rate", rate_s, ts_rate)]:
            for det_name, params, det_fn in configs:
                delay, mr, fa = score_detector(det_fn, stream, ts, events, dur_hr)
                tune_rows.append({
                    "run_id": run_id, "scenario": scen, "detector": det_name,
                    "stream": stream_name, "params": json.dumps(params),
                    "mean_delay": delay, "miss_rate": mr, "fa_per_hr": fa,
                    "score": mr + fa / 10.0
                })

    tune_df = pd.DataFrame(tune_rows)
    Path("results").mkdir(exist_ok=True)
    tune_df.to_csv("results/detectors_tune.csv", index=False)

    best_configs = {}
    for (det_name, stream_name), grp in tune_df.groupby(["detector", "stream"]):
        agg = grp.groupby("params").agg({"score": "mean", "mean_delay": "mean"}).reset_index()
        best_row = agg.sort_values(["score", "mean_delay"]).iloc[0]
        best_configs[(det_name, stream_name)] = json.loads(best_row["params"])

    test_rows = []
    for run_id in test_runs:
        scen = parse_scenario(run_id)
        events = get_events(Path(f"data/raw/{run_id}/changes.json"), scen)
        ts_err, ts_rate, err_s, rate_s, dur_hr = build_streams(run_id, args.horizon)
        for stream_name, stream, ts in [("error", err_s, ts_err), ("rate", rate_s, ts_rate)]:
            for det_name in ["adwin", "ph", "kswin"]:
                p = best_configs[(det_name, stream_name)]
                if det_name == "adwin":
                    fn = lambda p=p: ADWIN(**p)
                elif det_name == "ph":
                    fn = lambda p=p: PageHinkley(**p)
                else:
                    fn = lambda p=p: KSWIN(**p)
                delay, mr, fa = score_detector(fn, stream, ts, events, dur_hr)
                test_rows.append({
                    "run_id": run_id, "scenario": scen, "detector": det_name,
                    "stream": stream_name, "params": json.dumps(p),
                    "mean_delay_s": delay, "miss_rate": mr, "fa_per_hr": fa
                })

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv("results/detectors_test.csv", index=False)
    print(test_df.groupby(["scenario", "detector", "stream"])[["mean_delay_s", "miss_rate", "fa_per_hr"]].mean())

if __name__ == "__main__":
    main()
