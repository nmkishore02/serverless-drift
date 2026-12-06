import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from river.drift import ADWIN, PageHinkley, KSWIN

INPUT_CSV = "data/open_loop_telemetry.csv"
WINDOW_CSV = "data/window_features.csv"
RESULTS_CSV = "data/window_model_comparison.csv"

WINDOW_SEC = 2
TRAIN_BUF_SIZE = 6  # 60 seconds of history for both Periodic & Adaptive

def pinball_loss(y_true, y_pred, q=0.95):
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1) * err)))

def build_windows(df):
    df = df[df["status_code"] == 200].copy()
    t0 = df["epoch_s"].min()
    df["win_id"] = ((df["epoch_s"] - t0) // WINDOW_SEC).astype(int)

    rows = []
    for wid, grp in df.groupby("win_id"):
        if len(grp) < 2:
            continue
        ia_mean = grp["inter_arrival_ms"].mean()
        ia_cv = grp["inter_arrival_ms"].std() / ia_mean if ia_mean > 0 else 0.0
        rows.append({
            "win_id": int(wid),
            "time_s": int(wid * WINDOW_SEC),
            "phase": grp["phase"].mode()[0],
            "req_rate": len(grp) / WINDOW_SEC,
            "ia_cv": float(ia_cv),
            "mean_concurrency": float(grp["concurrency"].mean()),
            "cold_ratio": float(grp["cold_start"].mean()),
            "curr_p95_ms": float(np.percentile(grp["e2e_ms"], 95)),
        })

    wdf = pd.DataFrame(rows).sort_values("win_id").reset_index(drop=True)
    wdf["next_p95_ms"] = wdf["curr_p95_ms"].shift(-1)
    wdf = wdf.dropna(subset=["next_p95_ms"]).reset_index(drop=True)
    return wdf

def make_model(name):
    if name == "LinearRegression":
        return LinearRegression()
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42)
    return xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=0.95,
        n_estimators=50, max_depth=3, verbosity=0, random_state=42
    )

def evaluate_strategy(wdf, model_name, strategy, detector_name=None, sla_ms=None):
    features = ["req_rate", "ia_cv", "mean_concurrency", "cold_ratio", "curr_p95_ms"]
    X = wdf[features].values
    y = wdf["next_p95_ms"].values
    phases = wdf["phase"].values
    times = wdf["time_s"].values

    # Identify true phase-change timestamps
    change_times = [times[i] for i in range(1, len(phases)) if phases[i] != phases[i - 1]]

    # Initial training on first TRAIN_BUF_SIZE windows
    model = make_model(model_name)
    model.fit(X[:TRAIN_BUF_SIZE], y[:TRAIN_BUF_SIZE])

    detector = None
    if detector_name == "ADWIN":
        detector = ADWIN(delta=0.05)
    elif detector_name == "PageHinkley":
        detector = PageHinkley(min_instances=5, delta=0.005, threshold=20.0)
    elif detector_name == "KSWIN":
        detector = KSWIN(alpha=0.05, window_size=12, stat_size=6)

    preds, trues, alarm_times = [], [], []
    retrains = 0

    for i in range(TRAIN_BUF_SIZE, len(wdf)):
        y_pred = max(0.0, float(model.predict(X[i:i + 1])[0]))
        y_true = float(y[i])
        preds.append(y_pred)
        trues.append(y_true)

        err = abs(y_true - y_pred)

        if strategy == "Periodic" and (i - TRAIN_BUF_SIZE) % TRAIN_BUF_SIZE == 0 and i > TRAIN_BUF_SIZE:
            model = make_model(model_name)
            model.fit(X[i - TRAIN_BUF_SIZE:i], y[i - TRAIN_BUF_SIZE:i])
            retrains += 1
        elif strategy == "Adaptive" and detector is not None:
            detector.update(err)
            if detector.drift_detected:
                alarm_times.append(times[i])
                model = make_model(model_name)
                model.fit(X[i - TRAIN_BUF_SIZE:i], y[i - TRAIN_BUF_SIZE:i])
                retrains += 1

    preds = np.array(preds)
    trues = np.array(trues)
    mae = float(np.mean(np.abs(trues - preds)))
    p95_pinball = pinball_loss(trues, preds, 0.95)

    # SLA warning metrics
    warn = preds > sla_ms
    actual_breach = trues > sla_ms
    tp = int(np.sum(warn & actual_breach))
    fp = int(np.sum(warn & ~actual_breach))
    fn = int(np.sum(~warn & actual_breach))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Detection delay (seconds) & false alarms
    delays = []
    matched_alarms = set()
    for ct in change_times:
        later = [at for at in alarm_times if at >= ct]
        if later:
            first_hit = later[0]
            delays.append(first_hit - ct)
            matched_alarms.add(first_hit)
    false_alarms = len([at for at in alarm_times if at not in matched_alarms])

    return {
        "model": model_name,
        "strategy": f"{strategy}" + (f" ({detector_name})" if detector_name else ""),
        "mae_ms": round(mae, 2),
        "p95_pinball": round(p95_pinball, 2),
        "sla_precision": round(precision, 2),
        "sla_recall": round(recall, 2),
        "retrains": retrains,
        "avg_delay_s": round(float(np.mean(delays)), 1) if delays else None,
        "false_alarms": false_alarms if strategy == "Adaptive" else 0,
    }

def main():
    df = pd.read_csv(INPUT_CSV)
    wdf = build_windows(df)
    wdf.to_csv(WINDOW_CSV, index=False)

    # Data-driven SLA threshold (70th percentile of window p95 so breaches are well-represented)
    sla_ms = float(np.percentile(wdf["next_p95_ms"], 70))
    print(f"Built {len(wdf)} 10s windows | Data-driven SLA threshold: {sla_ms:.1f} ms\n")

    results = []
    for m in ["LinearRegression", "RandomForest", "XGBoost"]:
        results.append(evaluate_strategy(wdf, m, "Static", sla_ms=sla_ms))
        results.append(evaluate_strategy(wdf, m, "Periodic", sla_ms=sla_ms))
        for det in ["ADWIN", "PageHinkley", "KSWIN"]:
            results.append(evaluate_strategy(wdf, m, "Adaptive", det, sla_ms=sla_ms))

    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_CSV, index=False)
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    main()
