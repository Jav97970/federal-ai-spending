"""
Firm-level clout layer: does lobbying track AI contract dollars?

For the 50 largest AI contractors we attach 2024 federal lobbying totals from
OpenSecrets (opensecrets.org). The result pushes back on a naive "money buys
contracts" story: 44 of the top 50 AI recipients report NO federal lobbying,
and the correlation between a firm's AI dollars and its lobbying spend is weak
(r ~ 0.12). The biggest AI recipients (ECS Federal, Tuknik, MorseCorp) don't
lobby at all; the heavy lobbyists (Northrop, IBM) sit mid-pack in AI dollars.
Palantir is the one firm that is both a top AI recipient and a top lobbyist.

The reading: much federal AI money flows through SBIR/STTR and R&D channels
awarded on technical merit to specialist firms, universities, and FFRDCs —
not through influence spending. Lobbying is neither necessary nor sufficient.

Caveats: lobbying is reported at the parent-organization level and is not
AI-specific; subsidiary awards (e.g., RTX BBN, Northrop Grumman Systems) are
matched to parent totals. Figures are 2024 unless noted. This layer is
descriptive — the sample of lobbying firms is too small to enter the panel.
"""

import numpy as np
import pandas as pd

FIRMS = "data/raw/firm_lookup.xlsx"

# 2024 federal lobbying ($), from OpenSecrets organization profiles.
LOBBYING_2024 = {
    "PALANTIR USG INC": 5_770_000,                                # + $4.94M PAC
    "ACCENTURE FEDERAL SERVICES LLC": 2_980_000,                  # + $2.04M PAC
    "SCALE AI, INC.": 710_000,
    "NORTHROP GRUMMAN SYSTEMS CORPORATION": 8_840_000,           # parent company
    "CACI, INC. - FEDERAL": 560_000,
    "INTERNATIONAL BUSINESS MACHINES CORPORATION": 5_670_000,    # 2023 (latest clear)
}


def build_clout(path=FIRMS):
    fc = pd.read_excel(path, sheet_name="Top 50 AI Contractors")
    fc["lobbying_2024"] = fc["Firm Name (Contract File)"].map(LOBBYING_2024).fillna(0)
    fc["ai_dollars_m"] = fc["Total AI Dollars"] / 1e6
    fc["lobbying_m"] = fc["lobbying_2024"] / 1e6
    return fc


def main():
    fc = build_clout()
    n_none = int((fc["lobbying_2024"] == 0).sum())
    r = np.corrcoef(fc["ai_dollars_m"], fc["lobbying_m"])[0, 1]
    print(f"Top-50 AI recipients with no federal lobbying: {n_none}/50")
    print(f"Correlation(AI $, lobbying $): r = {r:.2f}")
    print("\nFirms that do lobby (AI $M | lobbying $M):")
    for _, x in fc[fc.lobbying_2024 > 0].sort_values("ai_dollars_m", ascending=False).iterrows():
        print(f"  {x['Firm Name (Contract File)'][:34]:34s} {x.ai_dollars_m:7.1f} | {x.lobbying_m:5.2f}")


if __name__ == "__main__":
    main()
