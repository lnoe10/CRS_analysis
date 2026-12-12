"""Step 1c: match every PRESS row to one CRS row (2010-2024) and report match rates.

Matching
  Pass 1 (crs_id): candidates are CRS rows with the same crs_id and year. Each PRESS-CRS pair is
      scored on deflated disbursement equal (+4), recipient compatible (+2), title equal (+2),
      deflated commitment equal (+1). Pairs are assigned one-to-one, best score first; a pair
      needs score >= 2 to be accepted.
  Pass 2 (fallback, PRESS rows left over): same year, same normalised title, deflated
      disbursement equal; accepted only if exactly one free CRS row qualifies.

PRESS amounts are USD; CRS amounts are USD millions (converted with * 1e6 here).
Outputs: press_crs_joined.parquet, match_rate_by_year.csv, match_rate_by_donor.csv,
         press_share_vs_crs.csv
"""
import numpy as np
import pandas as pd

from config import CRS_SLIM, JOINED, OUTPUT, PRESS_CLEAN, duck
from provenance import log

STEP = "03_join_press_crs"
REL_TOL, ABS_TOL = 0.005, 1.0  # amounts equal if within 0.5% or USD 1

CRS_COLS = """raw_row, year, crs_id, donor_name, agency_name, recipient_name, de_recipientcode,
    project_title, purpose_code, flow_name,
    usd_disbursement_defl * 1e6 AS crs_disb, usd_commitment_defl * 1e6 AS crs_comm"""


def norm(s):
    return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def close(a, b):
    a, b = a.fillna(0.0), b.fillna(0.0)
    return (a - b).abs() <= np.maximum(ABS_TOL, REL_TOL * b.abs())


def assign_one_to_one(pairs):
    """Greedy: best-scoring pairs first; each PRESS row and each CRS row used at most once."""
    pairs = pairs.sort_values(["score", "amt_gap"], ascending=[False, True])
    used_p, used_c, keep = set(), set(), []
    for i, pr, cr in zip(pairs.index, pairs.press_row.to_numpy(), pairs.raw_row.to_numpy()):
        if pr in used_p or cr in used_c:
            continue
        used_p.add(pr)
        used_c.add(cr)
        keep.append(i)
    return pairs.loc[keep]


def rates(df, by):
    d = df.assign(m=df.raw_row.notna(), usd=df.usd_disbursement_defl.fillna(0))
    d["usd_m"] = d.usd.where(d.m, 0)
    out = d.groupby(by).agg(press_rows=("m", "size"), matched_rows=("m", "sum"),
                            press_usd_m=("usd", "sum"), matched_usd_m=("usd_m", "sum"))
    out[["press_usd_m", "matched_usd_m"]] /= 1e6
    out["row_match_pct"] = 100 * out.matched_rows / out.press_rows
    out["usd_match_pct"] = 100 * out.matched_usd_m / out.press_usd_m.where(out.press_usd_m != 0)
    out["unmatched_usd_m"] = out.press_usd_m - out.matched_usd_m
    return out.round(2)


def main():
    p = pd.read_parquet(PRESS_CLEAN)
    con = duck()
    con.register("pk", p[["crs_id", "reporting_year"]].drop_duplicates())
    cand = con.execute(
        f"""SELECT {CRS_COLS} FROM read_parquet('{CRS_SLIM.as_posix()}') c
            SEMI JOIN pk ON c.crs_id = pk.crs_id AND c.year = pk.reporting_year"""
    ).fetchdf()
    log(STEP, "candidates_by_crs_id", press_rows=len(p), crs_candidate_rows=len(cand))

    # ---- pass 1: crs_id + year ------------------------------------------------------------
    pairs = p[["press_row", "crs_id", "reporting_year", "project_name", "recipient", "recipient_code",
               "usd_disbursement_defl", "usd_commitment_defl"]].merge(
        cand, left_on=["crs_id", "reporting_year"], right_on=["crs_id", "year"])
    rec_code_eq = pairs.recipient_code.notna() & (pairs.recipient_code == pairs.de_recipientcode)
    rec_name_eq = norm(pairs.recipient) == norm(pairs.recipient_name)
    rec_unspec = pairs.recipient_code.isna() & pairs.recipient_name.str.contains(
        "regional|unspecified", case=False, na=False)
    pairs["rec_ok"] = rec_code_eq | rec_name_eq | rec_unspec
    pairs["title_eq"] = norm(pairs.project_name) == norm(pairs.project_title)
    pairs["disb_eq"] = close(pairs.usd_disbursement_defl, pairs.crs_disb)
    pairs["comm_eq"] = close(pairs.usd_commitment_defl, pairs.crs_comm)
    pairs["score"] = 4 * pairs.disb_eq + 2 * pairs.rec_ok + 2 * pairs.title_eq + pairs.comm_eq
    pairs["amt_gap"] = (pairs.usd_disbursement_defl.fillna(0) - pairs.crs_disb.fillna(0)).abs()
    m1 = assign_one_to_one(pairs[pairs.score >= 2])
    m1["match_method"] = "crs_id"
    log(STEP, "pass1_crs_id", pairs=len(pairs), matched_press_rows=len(m1),
        matched_usd_m=round(m1.usd_disbursement_defl.sum() / 1e6, 1))

    # ---- pass 2: year + title + amount, for leftovers ---------------------------------------
    left = p[~p.press_row.isin(m1.press_row)].copy()
    left["title_n"] = norm(left.project_name)
    con.register("lk", left[["reporting_year", "title_n"]].drop_duplicates())
    cand2 = con.execute(
        f"""SELECT {CRS_COLS}, regexp_replace(lower(trim(project_title)), '\\s+', ' ', 'g') AS title_n
            FROM read_parquet('{CRS_SLIM.as_posix()}') c
            SEMI JOIN lk ON c.year = lk.reporting_year
              AND regexp_replace(lower(trim(c.project_title)), '\\s+', ' ', 'g') = lk.title_n"""
    ).fetchdf()
    cand2 = cand2[~cand2.raw_row.isin(m1.raw_row)]
    pairs2 = left[["press_row", "reporting_year", "title_n", "crs_id", "usd_disbursement_defl",
                   "usd_commitment_defl"]].merge(cand2.drop(columns="crs_id"),
                                                 left_on=["reporting_year", "title_n"],
                                                 right_on=["year", "title_n"])
    pairs2 = pairs2[close(pairs2.usd_disbursement_defl, pairs2.crs_disb)
                    & (pairs2.usd_disbursement_defl.fillna(0) != 0)]
    n_c = pairs2.groupby("press_row").raw_row.transform("size")
    n_p = pairs2.groupby("raw_row").press_row.transform("size")
    m2 = pairs2[(n_c == 1) & (n_p == 1)].copy()
    m2["match_method"] = "title_amount"
    log(STEP, "pass2_title_amount", leftover_press_rows=len(left), crs_candidates=len(cand2),
        matched_press_rows=len(m2), matched_usd_m=round(m2.usd_disbursement_defl.sum() / 1e6, 1))

    # ---- assemble ------------------------------------------------------------------------
    keep = ["press_row", "raw_row", "match_method", "crs_disb", "crs_comm", "purpose_code",
            "donor_name", "agency_name", "recipient_name", "flow_name", "project_title"]
    for c in ["rec_ok", "title_eq", "disb_eq", "comm_eq", "score"]:
        m2[c] = np.nan
    m2["disb_eq"] = True
    matches = pd.concat([m1[keep + ["rec_ok", "title_eq", "disb_eq", "comm_eq", "score"]],
                         m2[keep + ["rec_ok", "title_eq", "disb_eq", "comm_eq", "score"]]])
    j = p.merge(matches.rename(columns={"donor_name": "crs_donor_name", "project_title": "crs_project_title",
                                        "recipient_name": "crs_recipient_name"}),
                on="press_row", how="left")
    j["press_share"] = np.where(j.crs_disb.abs() > 0, j.usd_disbursement_defl / j.crs_disb, np.nan)
    j.to_parquet(JOINED, index=False)

    tot = p.usd_disbursement_defl.sum()
    mt = j.loc[j.raw_row.notna(), "usd_disbursement_defl"].sum()
    log(STEP, "join_result", press_rows=len(p), matched_rows=int(j.raw_row.notna().sum()),
        press_usd_m=round(tot / 1e6, 1), matched_usd_m=round(mt / 1e6, 1),
        usd_match_pct=round(100 * mt / tot, 2), output=JOINED.name)

    by_year = rates(j, "reporting_year")
    by_donor = rates(j, "donor").sort_values("unmatched_usd_m", ascending=False)
    by_year.to_csv(OUTPUT / "match_rate_by_year.csv")
    by_donor.to_csv(OUTPUT / "match_rate_by_donor.csv")

    # ---- does PRESS count only part of a CRS amount? ---------------------------------------
    mm = j[j.raw_row.notna() & (j.crs_disb.abs() > 0)]
    bins = [-np.inf, 0, 0.25, 0.5, 0.75, 0.95, 0.995, 1.005, np.inf]
    share = (mm.groupby(pd.cut(mm.press_share, bins), observed=False)
               .agg(rows=("press_row", "size"), press_usd_m=("usd_disbursement_defl", "sum")))
    share["press_usd_m"] = (share.press_usd_m / 1e6).round(1)
    share.to_csv(OUTPUT / "press_share_vs_crs.csv")

    print("\nMatch rate by year\n", by_year.to_string())
    print("\nTop donors by unmatched USD\n", by_donor.head(12).to_string())
    print("\nMatch method / quality\n",
          j.assign(q=j.match_method.fillna("unmatched") + j.score.map(lambda s: "" if pd.isna(s) else f" score={int(s)}"))
           .groupby("q").agg(rows=("press_row", "size"), usd_m=("usd_disbursement_defl", lambda s: round(s.sum() / 1e6, 1))).to_string())
    print("\nPRESS amount / CRS amount (matched rows with CRS disbursement != 0)\n", share.to_string())


if __name__ == "__main__":
    main()
