"""Step 2d: check the rebuilt PRESS rule (09) against PRESS, 2010-2024.

A. Title level: keyword/acronym hits depend only on the title, so for every PRESS title in the
   long file compare PARIS21's stored hits (stat_keywords / stat_acronyms) with ours.
B. Row level: rows our final rule selects vs PRESS labels (labels.parquet), rows and USD by year:
     rule & PRESS      -> reproduced
     rule & not PRESS  -> false inclusions (rule rebuild error, or PRESS-side filters we miss)
     PRESS & not rule  -> left for the model (PARIS21's XLM step, or rule misses)
Outputs: metrics/rule_validation_by_year.csv, rule_title_disagreements.csv,
         rule_false_inclusions.csv (largest 300)
"""
import numpy as np
import pandas as pd

from config import CRS_SLIM, OUTPUT, duck
from provenance import log

STEP = "10_validate_rule"
MET = OUTPUT / "metrics"


def main():
    MET.mkdir(exist_ok=True)
    titles = pd.read_parquet(OUTPUT / "rule_titles.parquet")
    L = pd.read_parquet(OUTPUT / "press_long_clean.parquet",
                        columns=["year", "project_title", "title_language", "stat_keywords", "stat_acronyms"])
    L = L[(L.year >= 2010) & L.project_title.notna()].drop_duplicates("project_title")
    t = L.merge(titles, on="project_title", how="left", suffixes=("_p21", "_ours"))
    t["p21_hit"] = t.stat_keywords_p21.notna() | t.stat_acronyms_p21.notna()
    t["our_hit"] = (t.stat_keywords_ours.notna() | t.stat_acronyms_ours.notna()) & t.stat_blacklist.isna()
    agree = (t.p21_hit == t.our_hit).mean()
    ct = pd.crosstab(t.p21_hit, t.our_hit, rownames=["PARIS21 hit"], colnames=["our hit"])
    log(STEP, "title_level", press_titles=len(t), agreement_pct=round(100 * agree, 2),
        p21_hit_we_miss=int((t.p21_hit & ~t.our_hit).sum()), we_hit_p21_not=int((~t.p21_hit & t.our_hit).sum()))
    print(ct)
    dis = t[t.p21_hit != t.our_hit][["project_title", "title_language", "language", "stat_keywords_p21",
                                       "stat_acronyms_p21", "stat_keywords_ours", "stat_acronyms_ours",
                                       "stat_blacklist", "lemmatized_title"]]
    dis.astype(str).to_csv(OUTPUT / "rule_title_disagreements.csv", index=False)

    con = duck()
    r = pd.read_parquet(OUTPUT / "press_rule.parquet", columns=["raw_row", "year", "rule_route", "rule_final"])
    lab = pd.read_parquet(OUTPUT / "labels.parquet", columns=["raw_row", "y"])
    disb = con.execute(f"SELECT raw_row, usd_disbursement_defl AS disb, donor_name, purpose_code, project_title "
                       f"FROM read_parquet('{CRS_SLIM.as_posix()}')").fetchdf()
    r = r.merge(lab, on="raw_row").merge(disb, on="raw_row")
    r["disb"] = r.disb.fillna(0)
    r["cell"] = np.select([r.rule_final & r.y, r.rule_final & ~r.y, ~r.rule_final & r.y],
                          ["reproduced", "false_inclusion", "left_for_model"], "neither")
    g = r[r.cell != "neither"].pivot_table(index="year", columns="cell", values="disb",
                                           aggfunc=["size", "sum"], fill_value=0)
    g.columns = [f"{c}_{'rows' if a == 'size' else 'usd_m'}" for a, c in g.columns]
    g["press_usd_m"] = g.reproduced_usd_m + g.left_for_model_usd_m
    g["pct_press_usd_reproduced"] = 100 * g.reproduced_usd_m / g.press_usd_m
    g["false_inclusion_pct_of_press_usd"] = 100 * g.false_inclusion_usd_m / g.press_usd_m
    g = g.round(1)
    g.to_csv(MET / "rule_validation_by_year.csv")
    tot = g.sum(numeric_only=True)
    log(STEP, "row_level", reproduced_usd_m=round(tot.reproduced_usd_m, 1),
        left_for_model_usd_m=round(tot.left_for_model_usd_m, 1), false_inclusion_usd_m=round(tot.false_inclusion_usd_m, 1),
        false_inclusion_rows=int(tot.false_inclusion_rows), reproduced_rows=int(tot.reproduced_rows))
    print(g.to_string())
    fi = r[r.cell == "false_inclusion"].sort_values("disb", ascending=False)
    fi[["year", "donor_name", "purpose_code", "rule_route", "disb", "project_title"]].head(300).to_csv(
        OUTPUT / "rule_false_inclusions.csv", index=False)
    print(fi.groupby("rule_route").agg(rows=("disb", "size"), usd_m=("disb", "sum")).round(1))


if __name__ == "__main__":
    main()
