"""Donor components used for ODA-elasticity forecasts (as in the user's elasticity handoff,
Input Data/press_oda_elasticity_handoff.zip, Scenario_2025_2027 sheet).

Each component follows a different ODA envelope: the US and other DAC members their own bilateral
ODA, other multilaterals DAC multilateral ODA, the World Bank DAC contributions to it (+6.4% in 2025
and -6.3% in 2026 per the OECD June 2026 brief; flat after); EU Institutions (multi-year budget),
non-DAC donors and private foundations are held flat by assumption.

Mapping: fixed donor codes for the US, EU Institutions and the World Bank; otherwise PRESS's own
`donor_type` (press_long_clean.parquet, 1973-2024); donors PRESS has never seen fall back on the
CRS bi_multi code (6 = private, 4 = multilateral, else non-DAC bilateral).
"""
import pandas as pd

from config import OUTPUT

COMPONENTS = ["United States", "Other DAC", "EU Institutions", "Non-DAC bilateral", "World Bank (IDA + IBRD)",
              "Other multilaterals", "Private foundations"]
FIXED = {302: "United States", 918: "EU Institutions", 905: "World Bank (IDA + IBRD)", 901: "World Bank (IDA + IBRD)"}
BY_TYPE = {"DAC": "Other DAC", "non-DAC": "Non-DAC bilateral", "multilateral": "Other multilaterals",
           "private": "Private foundations"}


def donor_types():
    L = pd.read_parquet(OUTPUT / "press_long_clean.parquet", columns=["donor_code", "donor_type"]).dropna()
    return L.groupby("donor_code").donor_type.agg(lambda s: s.mode().iloc[0]).to_dict()


def component(donor_code, bi_multi, types):
    code = int(donor_code)
    if code in FIXED:
        return FIXED[code]
    if code in types:
        return BY_TYPE[types[code]]
    return {6: "Private foundations", 4: "Other multilaterals"}.get(int(bi_multi) if pd.notna(bi_multi) else -1,
                                                                    "Non-DAC bilateral")


def add_component(df):
    types = donor_types()
    df = df.copy()
    df["component"] = [component(c, b, types) for c, b in zip(df.donor_code, df.bi_multi)]
    return df
