import argparse, json, os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from river import drift

parser = argparse.ArgumentParser()
parser.add_argument("--tune-runs", required=True)
parser.add_argument("--test-runs", required=True)
parser.add_argument("--horizon", type=int, default=3)
args = parser.parse_args()

FEATURES = ["rate", "iat_cv", "max_conc", "cold_ratio", "rate_delta", "p95_lag0", "p50_lag0", "p95_lag1", "p95_lag2"]
target_col = f"target_h{args.horizon}"

def load_run(run_id):
    df = pd.read_csv(f"data/windows/{run_id}.csv")
    df = df[df["has_target"] == True].copy().reset_index(drop=True)
    df["iat_cv"] = df["iat_cv"].fillna(1.0)
    df["cold_ratio"] = df["cold_ratio"].fillna(0.0)
    with open(f"data/raw/{run_id}/changes.json") as f:
        changes = json.load(f)
    return df, changes

def get_ground_truth_events(changes, scenario):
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

def build_streams(df):
    init_n = min(60, len(df) // 3)
    model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0)
    model.fit(df[FEATURES].iloc[:init_n], df[target_col].iloc[:init_n])
    preds = model.predict(df[FEATURES])
    err_stream = np.abs(df[target_col].values - preds)
    rate_stream = df["rate"].values

    def standardize(arr):
        mu, sd = np.mean(arr[:init_n]), np.std(arr[:init_n])
        return (arr - mu) / (sd if sd > 1e-9 else 1.0)

    return standardize(err_stream), standardize(rate_stream), df["window_start_ts"].values

def eval_detector(det_fn, stream, timestamps, events):
    det = det_fn()
    detections = []
    for val, ts in zip(stream, timestamps):
        det.update(float(val))
        if det.drift_detected:
            detections.append(ts)

    matched_events = set()
    delays = []
    false_alarms = 0
    for d_ts in detections:
        matched = False
        for idx, ev_ts in enumerate(events):
            if ev_ts <= d_ts <= ev_ts + 120.0 and idx not in matched_events:
                matched_events.add(idx)
                delays.append(d_ts - ev_ts)
                matched = True
                break
        if not matched:
            false_alarms += 1

    misses = len(events) - len(matched_events)
    dur_hours = (timestamps[-1] - timestamps[0]) / 3600.0 if len(timestamps) > 1 else 1.0
    return {
        "n_events": len(events),
        "misses": misses,
        "miss_rate": misses / len(events) if len(events) > 0 else 0.0,
        "fa_per_hr": false_alarms / max(dur_hours, 1e-6),
        "mean_delay": float(np.mean(delays)) if delays else np.nan,
    }

GRID = {
    "adwin": [{"delta": d} for d in [0.0005, 0.002, 0.01, 0.05]],
    "ph": [{"min_instances": 10, "delta": d, "threshold": t} for d in [0.005, 0.05, 0.5] for t in [5, 20, 50, 100]],
    "kswin": [{"alpha": a, "window_size": w, "stat_size": s, "seed": 0} for a in [0.001, 0.005, 0.01] for w in [60, 100] for s in [20, 30]],
}

def make_det(name, params):
    if name == "adwin": return lambda: drift.ADWIN(**params)
    if name == "ph": return lambda: drift.PageHinkley(**params)
    if name == "kswin": return lambda: drift.KSWIN(**params)

tune_list = [r.strip() for r in args.tune_runs.split(",") if r.strip()]
test_list = [r.strip() for r in args.test_runs.split(",") if r.strip()]

tune_rows = []
for r in tune_list:
    df, changes = load_run(r)
    scen = r.rsplit("_", 1)[0]
    events = get_ground_truth_events(changes, scen)
    err_s, rate_s, ts = build_streams(df)
    for stream_name, stream in [("error", err_s), ("rate", rate_s)]:
        for det_name, param_list in GRID.items():
            for p in param_list:
                res = eval_detector(make_det(det_name, p), stream, ts, events)
                tune_rows.append({"run": r, "scenario": scen, "stream": stream_name, "detector": det_name, "params": json.dumps(p), **res})

tune_df = pd.DataFrame(tune_rows)
os.makedirs("results", exist_ok=True)
tune_df.to_csv("results/detectors_tune.csv", index=False)

best_params = {}
for (stream_name, det_name), grp in tune_df.groupby(["stream", "detector"]):
    agg = grp.groupby("params").agg(miss_rate=("miss_rate", "mean"), fa_per_hr=("fa_per_hr", "mean"), mean_delay=("mean_delay", "mean")).reset_index()
    agg["score"] = agg["miss_rate"] + agg["fa_per_hr"] / 10.0
    best = agg.sort_values(["score", "mean_delay"]).iloc[0]
    best_params[(stream_name, det_name)] = json.loads(best["params"])

test_rows = []
for r in test_list:
    df, changes = load_run(r)
    scen = r.rsplit("_", 1)[0]
    events = get_ground_truth_events(changes, scen)
    err_s, rate_s, ts = build_streams(df)
    for stream_name, stream in [("error", err_s), ("rate", rate_s)]:
        for det_name in ["adwin", "ph", "kswin"]:
            p = best_params[(stream_name, det_name)]
            res = eval_detector(make_det(det_name, p), stream, ts, events)
            test_rows.append({"run": r, "scenario": scen, "stream": stream_name, "detector": det_name, "params": json.dumps(p), **res})

test_df = pd.DataFrame(test_rows)
test_df.to_csv("results/detectors_test.csv", index=False)
print(test_df.groupby(["scenario", "stream", "detector"])[["mean_delay", "miss_rate", "fa_per_hr"]].mean().round(3).to_string())
