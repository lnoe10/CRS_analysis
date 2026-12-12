"""Step 5: list of the largest projects in a year's estimate, for a quick manual check.

On release day the estimate counts every row the rebuilt rule flags in full. PARIS21's review list
only knows projects seen before, so a large new false hit is counted until someone removes it (in
2024 one IDA budget-support loan with "D4D" in its title added USD 298m, 20% of PRESS). This list
puts the rows that move the estimate most in front of a reviewer.

Rows: release-day rule rows (review list entries known before YEAR only) with p = 1, and model
rows (rows the rule does not flag, nonrule model trained to YEAR-1) with their probability;
sorted by expected USD (p x disbursement); top N (default 200).

Columns to help the check:
  hit_terms        keywords / acronyms that triggered the rule (empty for 16062 and model rows)
  acronym_only     the rule hit only through an acronym (the riskiest kind: USD 321m of the
                   USD 326m of 2024 rows PARIS21 later removed)
  prev3y_rows / prev3y_in_press   same donor + title in the previous 3 years, and how many of
                   those rows PRESS counted (labels up to YEAR-1 only)
  review_decision  empty, for the reviewer: put "drop" to exclude a row
Test mode (--test, needs PRESS labels for YEAR): adds in_press and removed_on_review columns and
prints how much of the later-removed money the top 25/50/100/200 rows contain.

Usage: python 14_large_projects.py YEAR [--test] [--top N]
Output: Output Data/large_projects_<YEAR>.csv (large_projects_<YEAR>_test.csv in test mode)
"""
import sys

import numpy as np
import pandas as pd

from config import CRS_SLIM, OUTPUT, duck
from provenance import log
from review import candidates, rule_asof

STEP = "14_large_projects"
PRED = OUTPUT / "predictions" / "leftover"
DETAIL = ["donor_code", "donor_name", "agency_name", "recipient_name", "crs_id", "project_title",
          "short_description", "long_description", "purpose_code", "purpose_name", "title_key"]


def aslist(v):
    return list(v) if hasattr(v, "__iter__") and not isinstance(v, str) else []


def terms(k, a):
    return "; ".join([str(x) for x in aslist(k)] + [str(x).strip() for x in aslist(a)])


def main(year, test=False, top=200):
    con = duck()
    c = candidates(con)
    c = c[(c.year == year) & ~c.excluded].copy()
    c["release_rule"] = rule_asof(c, year)
    rule = c[c.release_rule].copy()
    rule["source"] = "rule"
    rule["p"] = 1.0
    rule["removed_on_review"] = ~rule.rule_final  # only meaningful in test mode
    rule["acronym_only"] = rule.rule_route == "title acronym"  # route order: 16062, keyword, acronym
    rule["hit_terms"] = [terms(k, a) for k, a in zip(rule.stat_keywords, rule.stat_acronyms)]

    pred = pd.read_parquet(PRED / f"nonrule_to{year - 1}_{year}.parquet", columns=["raw_row", "y", "disb", "p"])
    pred = pred[~pred.raw_row.isin(rule.raw_row)]
    pred = pred.assign(e=pred.p * pred.disb.fillna(0)).sort_values("e", ascending=False).head(top)
    con.register("mrows", pred[["raw_row"]])
    det = con.execute(f"""SELECT raw_row, {', '.join(c for c in DETAIL if c != 'title_key')},
            regexp_replace(lower(trim(coalesce(project_title, short_description))), '\\s+', ' ', 'g') AS title_key
        FROM read_parquet('{CRS_SLIM.as_posix()}') SEMI JOIN mrows USING (raw_row)""").fetchdf()
    model = pred.drop(columns="e").merge(det, on="raw_row")
    model["source"] = "model"
    model["rule_route"], model["hit_terms"], model["acronym_only"], model["removed_on_review"] = "", "", False, False

    cols = ["raw_row", "source", "y", "disb", "p", "rule_route", "hit_terms", "acronym_only",
            "removed_on_review"] + DETAIL
    d = pd.concat([rule[cols], model[cols]], ignore_index=True)
    d["disb"] = d.disb.fillna(0)
    d["expected_usd_m"] = d.p * d.disb
    total_rule = rule.disb.sum()
    total_model = (pd.read_parquet(PRED / f"nonrule_to{year - 1}_{year}.parquet", columns=["raw_row", "disb", "p"])
                   .query("raw_row not in @rule.raw_row").pipe(lambda x: (x.p * x.disb.fillna(0)).sum()))
    estimate = total_rule + total_model
    d = d.sort_values("expected_usd_m", ascending=False).head(top).reset_index(drop=True)
    d.insert(0, "rank", np.arange(1, len(d) + 1))
    d["cum_share_of_estimate_pct"] = (100 * d.expected_usd_m.cumsum() / estimate).round(1)

    # same donor + title in the previous 3 years (labels up to year-1)
    h = pd.read_parquet(OUTPUT / "history_titles.parquet")
    h = h[(h.year < year) & (h.year >= year - 3)].groupby(["donor_code", "title_key"])[["n", "pos"]].sum()
    h.columns = ["prev3y_rows", "prev3y_in_press"]
    d = d.merge(h, left_on=["donor_code", "title_key"], right_index=True, how="left")
    d[["prev3y_rows", "prev3y_in_press"]] = d[["prev3y_rows", "prev3y_in_press"]].fillna(0).astype(int)
    d["long_description"] = d.long_description.fillna("").str[:300]
    d["review_decision"] = ""
    out_cols = ["rank", "source", "expected_usd_m", "disb", "p", "cum_share_of_estimate_pct", "donor_name",
                "agency_name", "recipient_name", "crs_id", "project_title", "short_description",
                "long_description", "purpose_code", "purpose_name", "rule_route", "hit_terms", "acronym_only",
                "prev3y_rows", "prev3y_in_press", "raw_row"]
    if test:
        out_cols += ["in_press", "removed_on_review"]
        d["in_press"] = d.y.astype(bool)
    out_cols += ["review_decision"]
    d = d.rename(columns={"disb": "disb_usd_m"})
    out_cols = [x if x != "disb" else "disb_usd_m" for x in out_cols]
    d["expected_usd_m"] = d.expected_usd_m.round(3)
    d["p"] = d.p.round(3)
    f = OUTPUT / f"large_projects_{year}{'_test' if test else ''}.csv"
    d[out_cols].to_csv(f, index=False, encoding="utf-8-sig")

    info = dict(year=year, rows=len(d), estimate_usd_m=round(estimate, 1), rule_usd_m=round(total_rule, 1),
                model_usd_m=round(total_model, 1), listed_share_pct=float(d.cum_share_of_estimate_pct.iloc[-1]),
                acronym_only_rule_usd_m=round(rule.disb[rule.acronym_only].sum(), 1), output=f.name)
    if test:
        removed = rule.disb[rule.removed_on_review].sum()
        info["removed_on_review_usd_m"] = round(removed, 1)
        for n in (25, 50, 100, 200):
            got = d.head(n)
            info[f"top{n}_catches_removed_pct"] = round(100 * got.disb_usd_m[got.removed_on_review].sum() / max(removed, 1e-9), 1)
        info["estimate_after_removals_usd_m"] = round(estimate - removed, 1)
        info["press_usd_m"] = round(con.execute(f"""SELECT sum(coalesce(c.usd_disbursement_defl,0))
            FROM read_parquet('{(OUTPUT / 'labels.parquet').as_posix()}') l
            JOIN read_parquet('{CRS_SLIM.as_posix()}') c USING (raw_row) WHERE l.y AND l.year = {year}""").fetchone()[0], 1)
    log(STEP, f"large_projects_{year}", test=test, **info)
    print(d[out_cols].head(30).assign(project_title=d.project_title.str[:50]).drop(
        columns=["short_description", "long_description", "agency_name", "purpose_name"]).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    top = int(a[a.index("--top") + 1]) if "--top" in a else 200
    main(int(a[0]), test="--test" in a, top=top)
