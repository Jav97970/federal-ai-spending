"""
Core econometrics for "The Political Economy of Federal AI Spending."

Outcome: total federal AI contract dollars per state-year (FY2020-2024).
Question: what predicts which states capture federal AI spending?

Key modeling choice: the outcome is skewed, nonnegative, and ~27% zeros.
We prefer PPML (Poisson pseudo-maximum-likelihood) on dollar LEVELS, which
handles zeros natively and is robust to heteroskedasticity in levels
(Santos Silva & Tenreyro 2006). We report log-OLS and asinh-OLS alongside
it so readers can see how sensitive the market-structure coefficients are
to the outcome specification. Standard errors are clustered by state.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import warnings

warnings.filterwarnings("ignore")

PANEL = "data/processed/state_year_panel.xlsx"  # sheet: Panel_Data

# Political-economy specification: federal footprint + (lagged) market
# structure + size controls + year fixed effects. Lags are used to reduce
# simultaneity between current spending and current market structure.
TERMS = [
    "Pol_Alignment",
    "ln_Fed_Footprint",
    "NonCompete_Share_lag",
    "Repeat_Contractor_Share_lag",
    "HHI_lag",
    "Large_Biz_Share_lag",
    "ln_GDP",
    "ln_Population",
    "C(Year)",
]


def load_panel(path=PANEL):
    df = pd.read_excel(path, sheet_name="Panel_Data")
    # asinh keeps zero-spending state-years in the sample honestly (asinh(0)=0),
    # unlike an ad hoc ln(0)->0 recode.
    df["asinh_AI"] = np.arcsinh(df["total_obligated_amount"])
    return df


def ppml(data, formula):
    """Poisson PSeudo-ML with state-clustered SEs."""
    return smf.glm(formula, data=data, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": data["State"]}
    )


def ols(data, formula):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["State"]}
    )


def main():
    df = load_panel()
    rhs = " + ".join(TERMS)
    # Lags drop the first panel year -> N = 200.
    d = df.dropna(subset=["NonCompete_Share_lag"]).copy()

    # --- Main table: three outcome specifications -------------------------
    m_log = ols(d, "ln_AI_Spending ~ " + rhs)
    m_ppml = ppml(d, "total_obligated_amount ~ " + rhs)
    m_asinh = ols(d, "asinh_AI ~ " + rhs)
    print(
        sm.iolib.summary2.summary_col(
            [m_log, m_ppml, m_asinh],
            model_names=["log-OLS", "PPML", "asinh-OLS"],
            stars=True,
            regressor_order=TERMS[:-1],
            drop_omitted=True,
        )
    )

    # --- Robustness ------------------------------------------------------
    # Market-structure variables are only meaningful where there is real
    # contracting activity, so we re-estimate on active subsets. We also
    # show two-way FE (which, by construction, removes the cross-state
    # variation footprint captures) and a parsimonious footprint model.
    def line(name, res):
        out = f"{name:34s} N={int(res.nobs):>3} | "
        for k in ["ln_Fed_Footprint", "NonCompete_Share_lag",
                  "Repeat_Contractor_Share_lag", "Pol_Alignment"]:
            if k in res.params:
                p = res.pvalues[k]
                s = "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""
                out += f"{k.split('_')[0][:8]}={res.params[k]:+.2f}{s:<3} "
        print(out)

    print("\nRobustness (PPML):")
    line("1. Full (year FE)", m_ppml)
    line("2. Active: >=1 contractor (lag)", ppml(d[d.n_AI_Contractors_lag >= 1], "total_obligated_amount ~ " + rhs))
    line("3. Active: >=3 contracts", ppml(d[d.n_Contracts >= 3], "total_obligated_amount ~ " + rhs))
    line("4. Two-way FE (state+year)", ppml(d, "total_obligated_amount ~ " + rhs + " + C(State)"))
    line("5. Parsimonious", ppml(d, "total_obligated_amount ~ ln_Fed_Footprint + ln_GDP + ln_Population + C(Year)"))


if __name__ == "__main__":
    main()
