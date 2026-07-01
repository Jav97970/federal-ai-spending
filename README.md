# The Political Economy of Federal AI Spending

**Where do federal AI contract dollars go, and what predicts their distribution?**

This project examines U.S. federal contracts related to artificial intelligence. Using prime-award records from USAspending.gov, I build a state-by-fiscal-year panel for FY2020–2024 and ask three descriptive questions: where AI contract dollars are performed, what kinds of contracts account for most of the money, and which state-level features are associated with larger AI contract totals. I then check the associations two ways — with a Poisson regression and with a cross-validated machine-learning model.

The short answer: federal AI contracting is concentrated, heavily defense-oriented, and more closely associated with a state's existing federal-contracting footprint than with partisan alignment. These are descriptive findings, not causal ones.

---

## Headline findings

**1. Spending is concentrated in a few states.** Virginia, California, Maryland, Massachusetts, and Texas account for about **71%** of AI contract obligations in the 50-state FY2020–2024 panel; the top ten account for about **83%**. The pattern reflects both the Beltway contracting ecosystem and the coastal technology and R&D hubs.

**2. Most dollars are defense and R&D.** About **70%** of AI contract dollars are awarded by the Department of Defense. Grouping contracts by their Product/Service Codes, defense-R&D descriptions account for **just over half** of obligations (~52%), depending on how broadly the defense-R&D codes are grouped.

**3. Federal-contracting footprint predicts a state's AI dollars; political alignment does not.** In a PPML model with state-clustered standard errors, a state's broader federal-contracting footprint is strongly and robustly associated with higher AI obligations (p < 0.01). Alignment between a state's politics and the sitting president shows no meaningful association in this specification.

**4. Predictive models point in the same direction, but the sample is small.** Cross-validating with folds that hold out entire states, the models again point to economic size and federal-contracting footprint as important features. A Ridge model (CV R² ≈ 0.26) out-predicts a gradient-boosted model, whose score is lower and more sensitive to implementation. With only 50 states, the ceiling on prediction is low and the linear model is the safer choice.

**5. Lobbying is weakly related to AI contract totals.** Matching the 50 largest AI contractors to 2024 federal lobbying data from OpenSecrets, most report no federal lobbying that year, and the correlation between a firm's AI dollars and its lobbying spend is weak (r ≈ 0.12). This is a descriptive firm-level exercise; it does not test whether lobbying affects awards. Palantir is an outlier, with both substantial AI dollars and substantial reported lobbying.

![State concentration](figures/fig1_state_concentration.png)
![Category breakdown](figures/fig2_category_breakdown.png)
![Spending over time](figures/fig3_spending_over_time.png)
![PPML coefficients](figures/fig4_ppml_coefficients.png)
![Lobbying vs AI dollars](figures/fig5_lobbying_vs_ai.png)

---

## Data

**Source.** Prime-award contract records from [USAspending.gov](https://www.usaspending.gov), pulled through the public API and a bulk download. The AI universe is contracts whose descriptions match AI/ML terms (artificial intelligence, machine learning, deep learning, autonomy, and related phrases). Precision is high on inspection; recall against the full universe of AI-relevant contracts is not guaranteed.

**Panel.** Contracts are aggregated to a **state × fiscal-year panel, FY2020–2024 (50 states × 5 years = 250 rows)**. The outcome is total AI contract obligations per state-year. Each panel spending figure reproduces exactly from the raw file once you restrict to the 50 panel states and the FY2020–2024 window.

**Two disclosures that matter for interpretation:**

- *The panel is 50 states only.* It excludes the District of Columbia, U.S. territories, and foreign/missing performance locations. Those exclusions total **$92.4M** of FY2020–2024 obligations.
- *The panel mixes two geographies.* The outcome (spending) is assigned by **place of performance**, while several firm-market variables (non-compete share, HHI, large-business share, repeat-contractor share, number of contracts) are assigned by **recipient/headquarters state**. This is a meaningful design choice — for example, an Alaska-based recipient performing work in Virginia contributes to Alaska's market-structure variables but to Virginia's spending. The federal-footprint, economic-size, and political controls are state-level measures and are not affected by this recipient/performance-state distinction; the **market-structure coefficients should be read with this caveat in mind** (see Limitations).

**Contract universe.** The raw file contains 1,767 AI contract records spanning FY2010–2025; the panel uses the FY2020–2024 window.

---

## Method

**Why PPML.** The outcome — dollars per state-year — is skewed, nonnegative, and about a quarter zeros. Logging it forces an arbitrary choice about the zeros. Poisson pseudo-maximum-likelihood on levels handles zeros natively and is robust to heteroskedasticity (Santos Silva & Tenreyro 2006). I report log-OLS and inverse-hyperbolic-sine specifications alongside it so the reader can see where conclusions are sensitive to the outcome transform — and the market-structure coefficients are sensitive, which the writeup states plainly.

**Robustness.** Results are re-estimated on the active-contracting subset, under two-way fixed effects, and in a parsimonious footprint-only model. The federal-footprint association holds in the main, active-contracting, and parsimonious specifications; in the two-way fixed-effects model, state fixed effects absorb most of the cross-state footprint variation.

**Prediction.** A gradient-boosted regressor and a Ridge baseline are cross-validated with folds split by state, so every score is on unseen states. Imputation is fit inside each fold. SHAP summarizes which features carry the predictions.

**A categorization attempt that didn't validate.** I tried to label contracts by *purpose* with a keyword weak-supervision classifier. It scored 81% in cross-validation, but that only measures how well it reproduces the keyword rules. Against a hand-labeled gold set of 72 contracts, accuracy fell to **49%**. Short contract descriptions don't separate "defense autonomy research" from "foundational ML research" reliably, so I use the official Product/Service Codes for the category breakdown and keep the classifier in `src/03_contract_categories.py` as a documented negative result.

---

## Limitations

This is a descriptive, associational analysis. With 50 states there isn't the statistical power or identifying variation for causal claims, and the writeup doesn't make them. The contract universe is keyword-defined (precision high, recall unverified). The panel mixes place-of-performance spending with recipient-state firm-market variables, so the **market-structure coefficients describe the characteristics of firms headquartered in a state rather than of the AI work performed there** — a follow-up that rebuilds those variables by place of performance would put the whole panel on one geography. Market-structure variables are also mechanically noisy for the many states with little AI contracting. The gradient-boosted R² varies by environment, and the predictive models should be read as a robustness and pattern-detection exercise rather than a high-powered forecasting model. The firm-level lobbying layer is descriptive only: lobbying is reported at the parent-organization level, is not AI-specific, and too few firms lobby for it to enter the panel.

---

## Repository structure

```
federal-ai-spending/
├── data/
│   ├── raw/          # USAspending contract download + firm lookup
│   └── processed/    # canonical state-year panel + firm clout table
├── notebooks/        # narrative walkthrough
├── src/              # analysis scripts
│   ├── 02_core_regressions.py     # PPML + robustness
│   ├── 03_contract_categories.py  # NLP vignette + PSC categorization
│   ├── 04_predictive_model.py     # gradient boosting + SHAP
│   └── 05_lobbying_clout.py       # firm-level lobbying layer
├── figures/          # charts
├── requirements.txt
└── README.md
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
python src/02_core_regressions.py     # regression table + robustness
python src/03_contract_categories.py  # gold-set validation + category breakdown
python src/04_predictive_model.py     # CV R^2 + SHAP importances
python src/05_lobbying_clout.py       # firm lobbying vs AI dollars
```

## Data sources & attribution

Federal contract data from [USAspending.gov](https://www.usaspending.gov) (public domain). Economic indicators from the Bureau of Economic Analysis, Census Bureau, and Bureau of Labor Statistics. Firm lobbying from [OpenSecrets](https://www.opensecrets.org). Code released under the MIT License.
