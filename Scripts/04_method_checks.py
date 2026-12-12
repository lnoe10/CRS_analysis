"""Step 1d: look for breaks in the PRESS identification method over 2010-2024.

Compares, by year: how much of CRS purpose code 16062 (statistical capacity building) PRESS
includes, how much of PRESS sits outside 16062, row counts, and donor coverage.
Outputs: method_checks_by_year.csv, press_purpose_share_by_year.csv
"""
import pandas as pd

from config import CRS_SLIM, JOINED, OUTPUT, duck
from provenance import log

STEP = "04_method_checks"


def main():
    j = pd.read_parquet(JOINED)
    con = duck()
    con.register("jm", j.loc[j.raw_row.notna(), ["raw_row"]].astype("int64"))
    crs = con.execute(f"""
        SELECT year, purpose_code, (raw_row IN (SELECT raw_row FROM jm)) AS in_press,
               count(*) n, sum(usd_disbursement_defl) usd_m
        FROM read_parquet('{CRS_SLIM.as_posix()}') GROUP BY ALL""").fetchdf()

    s = crs[crs.purpose_code == 16062].groupby(["year", "in_press"]).usd_m.sum().unstack(fill_value=0)
    n = crs[crs.purpose_code == 16062].groupby(["year", "in_press"]).n.sum().unstack(fill_value=0)
    out = pd.DataFrame({
        "crs_16062_usd_m": s.sum(axis=1),
        "pct_16062_usd_in_press": 100 * s[True] / s.sum(axis=1),
        "pct_16062_rows_in_press": 100 * n[True] / n.sum(axis=1),
    })
    pr = crs[crs.in_press].groupby("year")
    out["press_matched_usd_m"] = pr.usd_m.sum()
    out["press_matched_rows"] = pr.n.sum()
    out["pct_press_usd_in_16062"] = 100 * s[True] / out.press_matched_usd_m
    out["n_purpose_codes_in_press"] = crs[crs.in_press].groupby("year").purpose_code.nunique()
    out["n_press_donors"] = j.groupby("reporting_year").donor.nunique()
    out = out.round(1)
    out.to_csv(OUTPUT / "method_checks_by_year.csv")

    ps = (crs[crs.in_press].groupby(["year", "purpose_code"]).usd_m.sum()
          .groupby(level=0).transform(lambda x: 100 * x / x.sum()).unstack(fill_value=0))
    top = ps.mean().sort_values(ascending=False).head(12).index
    ps[top].round(1).to_csv(OUTPUT / "press_purpose_share_by_year.csv")
    log(STEP, "written", outputs="method_checks_by_year.csv, press_purpose_share_by_year.csv")
    print(out.to_string())
    print("\nShare of PRESS (matched) USD by purpose code, top 12\n", ps[top].round(1).to_string())


if __name__ == "__main__":
    main()
