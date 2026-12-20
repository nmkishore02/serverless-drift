import glob, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

files = sorted(glob.glob("results/harness/*.csv"))
summary_rows = []
for f in files:
    df = pd.read_csv(f)
    if len(df) == 0:
        continue
    run_id = str(df["run_id"].iloc[0])
    # Extract strategy label from filename (e.g., periodic8, periodic15, drift_ph, static)
    base = os.path.splitext(os.path.basename(f))[0]
    prefix = run_id + "_"
    strategy = base[len(prefix):] if base.startswith(prefix) else str(df["strategy"].iloc[0])
    scenario = run_id.rsplit("_", 1)[0]
    mae = mean_absolute_error(df["y_true"], df["y_pred"])
    rmse = root_mean_squared_error(df["y_true"], df["y_pred"])
    hi = df["y_true"] > np.percentile(df["y_true"], 90)
    mae_hi = mean_absolute_error(df.loc[hi, "y_true"], df.loc[hi, "y_pred"]) if hi.sum() > 0 else np.nan
    retrains = int(df["retrained"].sum())
    summary_rows.append({
        "scenario": scenario,
        "run_id": run_id,
        "strategy": strategy,
        "MAE": mae,
        "RMSE": rmse,
        "MAE_high": mae_hi,
        "retrains": retrains,
    })

sum_df = pd.DataFrame(summary_rows)
if len(sum_df) > 0:
    def ci95(x):
        x = x.dropna()
        return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan

    t1 = sum_df.groupby(["scenario", "strategy"])[["MAE", "RMSE", "MAE_high", "retrains"]].agg(
        ["mean", "std", ci95]
    ).round(3)
    t1.to_csv("results/tables/summary_by_strategy.csv")
    print("Saved results/tables/summary_by_strategy.csv")

    # Paired Wilcoxon signed-rank tests across runs (MAE)
    test_rows = []
    for scen, grp in sum_df.groupby("scenario"):
        piv_w = grp.pivot_table(index="run_id", columns="strategy", values="MAE")
        for a, b in [("drift_ph", "static"), ("drift_ph", "periodic8"), ("periodic8", "static")]:
            if a in piv_w.columns and b in piv_w.columns:
                pair = piv_w[[a, b]].dropna()
                if len(pair) >= 2 and not np.allclose(pair[a], pair[b]):
                    stat, pval = wilcoxon(pair[a], pair[b])
                    test_rows.append({
                        "scenario": scen,
                        "compare": f"{a}_vs_{b}",
                        "n_runs": len(pair),
                        "mean_diff_ms": round(float((pair[a] - pair[b]).mean()), 3),
                        "wilcoxon_stat": round(float(stat), 4),
                        "p_value": round(float(pval), 4),
                    })
    if test_rows:
        pd.DataFrame(test_rows).to_csv("results/tables/wilcoxon_tests.csv", index=False)
        print("Saved results/tables/wilcoxon_tests.csv")

    # Bar chart of MAE per strategy and scenario
    piv = sum_df.pivot_table(index="scenario", columns="strategy", values="MAE", aggfunc="mean")
    err = sum_df.pivot_table(index="scenario", columns="strategy", values="MAE", aggfunc="std")
    ax = piv.plot(kind="bar", yerr=err, capsize=3, figsize=(11, 5), rot=25)
    ax.set_ylabel("MAE (ms)")
    ax.set_title("MAE by Scenario and Strategy")
    plt.tight_layout()
    plt.savefig("results/figures/mae_comparison.png", dpi=200)
    plt.close()

    # Scatter plot: Retrains vs MAE
    plt.figure(figsize=(7, 5), dpi=200)
    for strat, grp in sum_df.groupby("strategy"):
        plt.scatter(grp["retrains"], grp["MAE"], label=strat, alpha=0.8)
    plt.xlabel("Number of Retrains")
    plt.ylabel("MAE (ms)")
    plt.title("Cost-Accuracy Trade-off: Retrains vs MAE")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("results/figures/retrains_vs_mae.png", dpi=200)
    plt.close()
    print("Saved figures to results/figures/")
