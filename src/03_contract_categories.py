"""
Categorizing federal AI contracts by purpose — a methods vignette.

The honest arc this file documents:
  1. We tried WEAK SUPERVISION: keyword rules over the contract description
     assign one of six purpose categories, then a TF-IDF + logistic model
     learns those labels. In cross-validation it scored ~0.81 accuracy.
  2. That number is a mirage: it measures how well the model reproduces our
     keyword RULES, not whether the categories are correct. So we built a
     GOLD SET (72 contracts hand-labeled by reading each description) and
     re-scored. Against human judgment the weak labels are only ~0.49
     accurate (Cohen's kappa ~0.35); collapsing to 4 classes barely helps.
     100 characters of contract text simply do not separate, say, "defense
     autonomy research" from "foundational ML research" reliably.
  3. Conclusion: do not headline a categorization that fails validation.
     For the actual analysis we use the government's own Product/Service
     Codes (PSC), which are structured and reliable. The classifier stays
     in the writeup as evidence of ML judgment, not as a result.

Takeaway for the paper: federal AI procurement is ~52% Defense R&D and
~70% DoD by sponsor — a conclusion that needs no ML to defend.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report

RAW = "data/raw/usaspending_ai_contracts_raw.csv"

# ---------------------------------------------------------------------------
# 1. Weak-supervision labeling (the approach we ultimately reject)
# ---------------------------------------------------------------------------
CATS = {
    "Health & biomedical": ["medical", "clinical", "health", "patient", "diagnos", "endoscop",
                             "imaging", "cancer", "wound", "biomedical", "disease", "surgical", "drug", "therap"],
    "Autonomy & weapons": ["autonom", "weapon", "missile", "munition", "target recognition", "targeting",
                           "combat", "warfare", "lethal", "uav", "unmanned", "drone", "hypersonic",
                           "fire control", "small arms", "warfighter", "maneuver", "kill"],
    "Intelligence, surveillance & sensing": ["surveillance", "reconnaissance", "isr", "sigint", "imint",
                           "sensor", "radar", "sonar", "biometric", "facial", "detection", "tracking",
                           "exploitation", "electronic warfare", "signal", "spectrum"],
    "IT, software, data & cyber": ["software", "application", "cloud", "data labeling", "data curation",
                           "mlops", "aiops", "information technology", " it ", "network", "cyber", "dns",
                           "database", "platform", "infrastructure", "devops", "modernization"],
    "Business & mission support": ["acquisition", "procurement", "logistics", "financial", "audit", "fraud",
                           "administrative", "decision support", "workforce", "human resources", "back office"],
}
DEFAULT = "Foundational AI/ML R&D"
PRIORITY = list(CATS.keys())


def weak_label(s):
    scores = {c: sum(s.count(k) for k in kw) for c, kw in CATS.items()}
    if max(scores.values()) == 0:
        return DEFAULT
    best = max(scores.values())
    for c in PRIORITY:           # priority tie-break
        if scores[c] == best:
            return c
    return max(scores, key=scores.get)


# 72-contract gold set: hand labels for raw.sample(72, random_state=42), in order.
GOLD_CODES = ["INTEL","AUTONOMY","INTEL","HEALTH","IT","AUTONOMY","RND","BIZ","RND","RND","BIZ",
"AUTONOMY","HEALTH","RND","IT","BIZ","RND","BIZ","IT","HEALTH","AUTONOMY","RND","IT","INTEL","INTEL",
"RND","HEALTH","IT","RND","RND","IT","IT","BIZ","RND","RND","BIZ","INTEL","INTEL","RND","RND","BIZ",
"BIZ","AUTONOMY","RND","BIZ","HEALTH","RND","INTEL","INTEL","IT","INTEL","INTEL","RND","IT","INTEL",
"IT","AUTONOMY","AUTONOMY","AUTONOMY","RND","IT","IT","IT","IT","RND","HEALTH","INTEL","IT","HEALTH",
"BIZ","HEALTH","AUTONOMY"]
CODE = {"HEALTH": "Health & biomedical", "AUTONOMY": "Autonomy & weapons",
        "INTEL": "Intelligence, surveillance & sensing", "IT": "IT, software, data & cyber",
        "BIZ": "Business & mission support", "RND": "Foundational AI/ML R&D"}


def prep_text(raw):
    return ((raw["prime_award_base_transaction_description"].astype(str) + " "
             + raw["product_or_service_code_description"].astype(str))
            .str.lower().str.replace("-", " ", regex=False))


def run_validation(raw):
    txt = prep_text(raw)
    y = txt.apply(weak_label)
    samp = raw.sample(72, random_state=42).reset_index()
    idx = samp["index"].values
    gold = [CODE[c] for c in GOLD_CODES]

    # Classifier trained WITHOUT the gold sample, evaluated on human labels.
    X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_features=5000).fit_transform(txt)
    in_samp = raw.index.isin(idx)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(X[~in_samp], y[~in_samp])
    pred = pd.Series(clf.predict(X[in_samp]), index=raw.index[in_samp]).loc[idx].values

    print("Weak labels vs gold:  acc=%.3f  kappa=%.3f"
          % (accuracy_score(gold, y.loc[idx].values), cohen_kappa_score(gold, y.loc[idx].values)))
    print("Classifier vs gold:   acc=%.3f  kappa=%.3f"
          % (accuracy_score(gold, pred), cohen_kappa_score(gold, pred)))
    print(classification_report(gold, pred, digits=2, zero_division=0))


# ---------------------------------------------------------------------------
# 2. Reliable categorization via official Product/Service Codes (what we use)
# ---------------------------------------------------------------------------
def psc_category(p):
    p = str(p).upper()
    if "HEALTH" in p: return "Health & biomedical"
    if "IT AND TELECOM" in p: return "IT & telecom"
    if "INTELLIGENCE" in p: return "Intelligence support"
    if "NATIONAL DEFENSE R&D" in p or "R&D- DEFENSE" in p: return "Defense R&D"
    if "GENERAL SCIENCE" in p: return "General science R&D"
    if "SPECIAL STUDIES" in p or "SUPPORT- PROFESSIONAL" in p or "SUPPORT- MANAGEMENT" in p:
        return "Professional/analysis support"
    return "Other (supplies/equip/services)"


def reliable_breakdown(raw):
    c = raw["product_or_service_code_description"].map(psc_category)
    amt = raw["total_obligated_amount"]
    out = pd.DataFrame({"category": c, "amount": amt}).groupby("category")["amount"].agg(["count", "sum"])
    out["pct"] = out["sum"] / out["sum"].sum()
    return out.sort_values("sum", ascending=False)


if __name__ == "__main__":
    raw = pd.read_csv(RAW, low_memory=False)
    print("=== Gold-set validation (why weak supervision is rejected) ===")
    run_validation(raw)
    print("\n=== Reliable PSC-based category breakdown (used in the paper) ===")
    print(reliable_breakdown(raw).round(3).to_string())
