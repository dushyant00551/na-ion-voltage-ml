"""Predict average voltage from composition, with a framework-grouped split."""
import json
import numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from featurise import FEATURE_LABELS

SEED = 42

def sc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Mean absolute error, root mean squared error and R2 for one set of predictions."""
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}

def models() -> dict:
    """The models compared, from a mean baseline up to tree ensembles."""
    return {
        "Mean baseline":     DummyRegressor(strategy="mean"),
        "Ridge regression":  make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))),
        "Random forest":     RandomForestRegressor(500, random_state=SEED, n_jobs=2),
        "Gradient boosting": GradientBoostingRegressor(random_state=SEED),
    }

def main() -> None:
    """Run both validation schemes, write results.json and the largest errors."""
    df = pd.read_csv("data/na_features.csv")
    X, y = df[FEATURE_LABELS].values, df["average_voltage"].values
    g = df["group"].values

    res, preds = {}, {}
    for split, cv, kw in [("random", KFold(5, shuffle=True, random_state=SEED), {}),
                          ("framework-grouped", GroupKFold(n_splits=5), {"groups": g})]:
        res[split] = {}
        for name, m in models().items():
            p = cross_val_predict(m, X, y, cv=cv, **kw)
            res[split][name] = sc(y, p)
            if split == "framework-grouped":
                preds[name] = p
        print(f"--- {split} ---")
        for name, r in res[split].items():
            print(f"  {name:20s} MAE {r['MAE']:.3f} V   RMSE {r['RMSE']:.3f} V   R2 {r['R2']:6.3f}")

    json.dump(res, open("data/results.json", "w"), indent=2)
    np.savez("data/preds_grouped.npz", **preds)

    best = max((m for m in res["framework-grouped"] if m != "Mean baseline"),
               key=lambda m: res["framework-grouped"][m]["R2"])
    err = np.abs(preds[best] - y)
    worst = np.argsort(err)[-10:][::-1]
    df.iloc[worst].assign(predicted=preds[best][worst].round(3),
                          abs_error=err[worst].round(3))[
        ["framework_formula", "formula_discharge", "average_voltage",
         "predicted", "abs_error", "max_delta_volume"]].to_csv(
        "data/worst_predictions.csv", index=False)
    print(f"\nbest: {best}; worst error {err.max():.2f} V")

if __name__ == "__main__":
    main()
