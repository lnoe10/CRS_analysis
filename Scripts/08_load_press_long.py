"""Load the long PRESS file (1973-2024, CRS columns + PARIS21 classification fields) into parquet.

Input : Input Data/press_1973-2024_after_data_update.xlsx (read-only, supplied by user 2026-12-11)
Output: Output Data/press_long_clean.parquet  (press_long_row = Excel row number)
Amounts are CRS units (USD millions).
"""
import pandas as pd

from config import INPUT, OUTPUT
from provenance import log, log_input

STEP = "08_load_press_long"
RAW = INPUT / "press_1973-2024_after_data_update.xlsx"
CLEAN = OUTPUT / "press_long_clean.parquet"

INT = ["year", "donor_code", "agency_code", "recipient_code", "flow_code", "bi_multi", "category",
       "finance_t", "purpose_code", "sector_code", "channel_code", "parent_channel_code", "initial_report"]
FLOAT = ["usd_commitment", "usd_disbursement", "usd_commitment_defl", "usd_disbursement_defl",
         "usd_received_defl", "probability_is_statistics", "probability_is_gender"]


def main():
    log_input(STEP, RAW, source="Long PRESS file 1973-2024 (after data update), supplied by user")
    p = pd.read_excel(RAW, sheet_name="Sheet1", dtype=str)
    p.insert(0, "press_long_row", range(2, len(p) + 2))
    for c in INT:
        p[c] = pd.to_numeric(p[c], errors="coerce").astype("Int64")
    for c in FLOAT:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["crs_id"] = p["crs_id"].str.strip()
    p.to_parquet(CLEAN, index=False)
    log(STEP, "load", rows=len(p), years=f"{p.year.min()}-{p.year.max()}",
        usd_disb_defl_musd=round(p.usd_disbursement_defl.sum(), 1), output=CLEAN.name,
        note="CRS units: USD millions")


if __name__ == "__main__":
    main()
