import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold
from featurise import FEATURE_LABELS

C = {"a": "#4C72B0", "b": "#DD8452", "ref": "#555555"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

def short(s: str) -> str:
    """Trim the Magpie prefix so feature names fit on a chart axis."""
    return s.replace("MagpieData ", "").replace("mean ", "mean ").replace("avg_dev ", "spread ")

def main() -> None:
    """Write the four figures and the permutation-importance table."""
    df = pd.read_csv("data/na_features.csv")
    X, y, g = df[FEATURE_LABELS].values, df["average_voltage"].values, df["group"].values
    res = json.load(open("data/results.json"))
    P = np.load("data/preds_grouped.npz")

    # 1. voltage distribution
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.hist(y, bins=40, color=C["a"])
    ax.axvline(y.mean(), color=C["ref"], ls="--", lw=1, label=f"mean {y.mean():.2f} V")
    ax.set_xlabel("average voltage (V)"); ax.set_ylabel("electrodes")
    ax.set_title(f"{len(y)} sodium insertion electrodes")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figures/01_voltage_distribution.png"); plt.close(fig)

    # 2. predicted vs actual
    best = max((m for m in res["framework-grouped"] if m != "Mean baseline"),
               key=lambda m: res["framework-grouped"][m]["R2"])
    p = P[best]; r = res["framework-grouped"][best]
    fig, ax = plt.subplots(figsize=(3.9, 3.7))
    ax.scatter(y, p, s=14, alpha=0.5, color=C["a"], edgecolor="none")
    lim = [min(y.min(), p.min()) - 0.3, max(y.max(), p.max()) + 0.3]
    ax.plot(lim, lim, color=C["ref"], ls="--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("DFT average voltage (V)"); ax.set_ylabel("predicted (V)")
    ax.set_title(f"{best}, framework-grouped\nMAE {r['MAE']:.3f} V, R$^2$ {r['R2']:.2f}")
    fig.tight_layout(); fig.savefig("figures/02_pred_vs_actual.png"); plt.close(fig)

    # 3. split comparison
    ms = list(res["random"]); x = np.arange(len(ms)); w = 0.38
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(x - w/2, [res["random"][m]["MAE"] for m in ms], w, label="random split", color=C["a"])
    ax.bar(x + w/2, [res["framework-grouped"][m]["MAE"] for m in ms], w,
           label="framework-grouped", color=C["b"])
    ax.set_xticks(x); ax.set_xticklabels([m.replace(" ", "\n") for m in ms], fontsize=7)
    ax.set_ylabel("MAE (V)"); ax.set_title("Grouping by host framework costs little here")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figures/03_split_comparison.png"); plt.close(fig)

    # 4. permutation importance on one held-out framework fold
    tr, te = next(GroupKFold(n_splits=5).split(X, y, groups=g))
    m = RandomForestRegressor(500, random_state=42, n_jobs=2).fit(X[tr], y[tr])
    imp = permutation_importance(m, X[te], y[te], n_repeats=15, random_state=42, n_jobs=2)
    order = np.argsort(imp.importances_mean)[-12:]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.barh([short(FEATURE_LABELS[i]) for i in order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color=C["a"])
    ax.set_xlabel("drop in R$^2$ when shuffled"); ax.set_title("What drives the predicted voltage")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig("figures/04_feature_importance.png"); plt.close(fig)
    pd.DataFrame({"feature": [FEATURE_LABELS[i] for i in order[::-1]],
                  "importance": imp.importances_mean[order[::-1]].round(4)}
                 ).to_csv("data/feature_importance.csv", index=False)
    print("figures written")
    print(pd.read_csv("data/feature_importance.csv").head(8).to_string(index=False))

if __name__ == "__main__":
    main()
