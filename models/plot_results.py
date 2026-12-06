import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

knative_df = pd.read_csv("data/window_model_comparison.csv")
azure_df = pd.read_csv("data/azure_trace_comparison.csv")

def make_plot(df, title, out_path):
    strategies = ["Static", "Periodic", "Adaptive (ADWIN)", "Adaptive (PageHinkley)", "Adaptive (KSWIN)"]
    models = ["LinearRegression", "RandomForest", "XGBoost"]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    x = np.arange(len(strategies))
    width = 0.25

    for idx, metric in enumerate(["mae_ms", "p95_pinball"]):
        ax = axes[idx]
        for i, m in enumerate(models):
            sub = df[df["model"] == m].set_index("strategy").reindex(strategies)
            ax.bar(x + (i - 1) * width, sub[metric].values, width, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(["Static", "Periodic", "ADWIN", "PageHinkley", "KSWIN"], rotation=20, ha="right")
        ax.set_ylabel("Error (ms)" if metric == "mae_ms" else "p95 Pinball Loss (ms)")
        ax.set_title("MAE Comparison" if metric == "mae_ms" else "p95 Pinball Loss Comparison")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if idx == 0:
            ax.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")

make_plot(knative_df, "Knative Open-Loop (2s Windows) — Strategy Comparison", "data/knative_results.png")
make_plot(azure_df, "Azure Functions 2019 Trace Replay — Strategy Comparison", "data/azure_results.png")

print("\n### Best Strategy per Model (Azure 2019 Replay)")
best = azure_df.loc[azure_df.groupby("model")["p95_pinball"].idxmin()]
print(best[["model", "strategy", "mae_ms", "p95_pinball", "sla_precision", "sla_recall", "retrains", "false_alarms"]].to_string(index=False))
