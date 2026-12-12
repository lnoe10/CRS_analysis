"""Step 1b: read the PRESS 2026 workbook into a typed parquet copy (raw xlsx untouched)."""
import pandas as pd

from config import PRESS_RAW, PRESS_CLEAN
from provenance import log, log_input

STEP = "02_load_press"
NUM = ["usd_commitment_defl", "usd_disbursement_defl", "commitment", "disbursements", "usd_cost_estimate"]
INT = ["reporting_year", "commitment_year", "expected_end_date", "bi_multi", "ida", "oda",
       "gender_marker_crs", "gend"]


def main():
    log_input(STEP, PRESS_RAW, source="PARIS21 PRESS 2026 project database (xlsx, Sheet1), supplied by user")
    p = pd.read_excel(PRESS_RAW, sheet_name="Sheet1", dtype=str)
    p.insert(0, "press_row", range(2, len(p) + 2))  # Excel row number (header is row 1)
    for c in NUM:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    for c in INT:
        p[c] = pd.to_numeric(p[c], errors="coerce").astype("Int64")
    p = p.rename(columns={"Project name": "project_name"})
    p["crs_id"] = p["crs_id"].str.strip()

    p.to_parquet(PRESS_CLEAN, index=False)
    log(STEP, "load", rows=len(p), usd_disb_defl_musd=round(p.usd_disbursement_defl.sum() / 1e6, 1),
        years=f"{p.reporting_year.min()}-{p.reporting_year.max()}", output=PRESS_CLEAN.name,
        note="amounts parsed from text; usd_*_defl are constant prices (base year per PRESS 2026)")
    print(p.groupby("reporting_year").usd_disbursement_defl.agg(["count", "sum"])
          .assign(sum=lambda d: (d["sum"] / 1e6).round(1)).to_string())


if __name__ == "__main__":
    main()
