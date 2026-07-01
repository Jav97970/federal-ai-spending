"""
Predictive model for state AI spending — prediction as a complement to inference.

Where the regressions ask "which forces are associated with AI spending, and
with what sign," this asks "how well can we predict a state's AI spending, and
which features carry the prediction?" We use grouped cross-validation (folds
split by STATE) so the model is always scored on states it never trained on.

Two honest results worth reporting:
  * A plain linear model (Ridge) out-predicts gradient boosting on held-out
    states (R^2 ~0.26 vs ~0.18). With ~50 states and a mostly structural
    signal, the flexible model overfits — prefer the simpler one.
  * SHAP importances point at economic size, federal footprint, and the
    professional/scientific/technical sector (NAICS 54) — the same story the
    econometrics tell, reached by a completely different method.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score
from sklearn.impute import SimpleImputer

PANEL = "data/processed/state_year_panel.xlsx"

FEATURES = [
    "ln_Fed_Footprint", "Pol_Alignment", "Gov_Dem", "Pres_Dem", "ln_GDP", "ln_Population",
    "Emp_51", "Emp_54", "Emp_518", "Wages_51", "Wages_54", "Wages_518",
    "NonCompete_Share_lag", "Repeat_Contractor_Share_lag", "HHI_lag",
    "Large_Biz_Share_lag", "n_AI_Contractors_lag",
]


def build_xy(path=PANEL):
    df = pd.read_excel(path, sheet_name="Panel_Data")
    y = np.arcsinh(df["total_obligated_amount"])            # asinh handles zeros + skew
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df[FEATURES]), columns=FEATURES)
    return df, X, y


def main():
    df, X, y = build_xy()
    gkf = GroupKFold(n_splits=5)
    groups = df["State"]

    gbr = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                    subsample=0.8, random_state=0)
    r2_gbr = r2_score(y, cross_val_predict(gbr, X, y, cv=gkf, groups=groups))
    r2_rid = r2_score(y, cross_val_predict(Ridge(alpha=1.0), X, y, cv=gkf, groups=groups))
    print(f"Grouped 5-fold CV R^2 | GradientBoosting: {r2_gbr:.3f}   Ridge: {r2_rid:.3f}")

    # SHAP importance (direction via feature/SHAP correlation)
    import shap
    gbr.fit(X, y)
    sv = shap.TreeExplainer(gbr).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    print("\nTop features by mean |SHAP|:")
    for f, v in imp.head(10).items():
        corr = np.corrcoef(X[f], sv[:, FEATURES.index(f)])[0, 1]
        print(f"  {f:28s} {v:6.3f}   {'+' if corr > 0 else '-'}")


if __name__ == "__main__":
    main()
