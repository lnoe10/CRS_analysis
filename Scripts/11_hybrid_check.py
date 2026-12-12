"""Step 4b: quick check of rule + existing model (no retraining).

Rows the rebuilt rule (09) flags count in full (p = 1). The existing baseline model's
probabilities (06) are used only on the rows the rule does not flag. Same calibration pairs as 07
(isotonic fitted on the previous year's out-of-sample predictions, but now on non-rule rows only):

  calibrate on V_2022 2022 -> apply to A_brief 2023
  calibrate on A_brief 2023 -> apply to B_ahead24 2024

Reports, per test year: the model's project-level and dollar accuracy on non-rule rows, and the
hybrid total (rule + model) against CRS-matched PRESS, next to the model-only figures from 07.
Output: metrics/hybrid_check.csv
"""
import json

import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from config import OUTPUT
from provenance import log

STEP = "11_hybrid_check"
PRED = OUTPUT / "predictions"
MET = OUTPUT / "metrics"
THR = json.load(open(MET / "tuning.json"))["thr"]
PAIRS = [("V_2022", 2022, "A_brief", 2023), ("A_brief", 2023, "B_ahead24", 2024)]


def load(name, year, rule):
    d = pd.read_parquet(PRED / f"pred_{name}_{year}.parquet")
    d["disb"] = d.disb.fillna(0)
    d["y"] = d.y.astype(bool)
    d = d.merge(rule, on="raw_row", how="left")
    d["rule"] = d.rule_final.fillna(False).astype(bool)
    return d


def main():
    rule = pd.read_parquet(OUTPUT / "press_rule.parquet", columns=["raw_row", "rule_final"])
    model_only = pd.read_csv(MET / "dollar_calibration.csv").set_index("year")
    rows = []
    for cal_name, cal_year, test_name, year in PAIRS:
        cal, tst = load(cal_name, cal_year, rule), load(test_name, year, rule)
        cal_n, n = cal[~cal.rule], tst[~tst.rule]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(cal_n.p, cal_n.y.astype(float), sample_weight=cal_n.disb.clip(lower=0) + 1e-9)
        q = iso.predict(n.p)
        actual = tst.disb[tst.y].sum()
        rule_usd = tst.disb[tst.rule].sum()
        left = n.disb[n.y].sum()
        pred = n.p >= THR
        tp = (pred & n.y).sum()
        r = dict(year=year, calibrated_on=f"{cal_name} {cal_year}", test_model=test_name,
                 press_crs_matched_usd_m=round(actual, 1),
                 rule_usd_m=round(rule_usd, 1), rule_not_press_usd_m=round(tst.disb[tst.rule & ~tst.y].sum(), 1),
                 nonrule_press_usd_m=round(left, 1), nonrule_press_rows=int(n.y.sum()),
                 nonrule_rows=len(n),
                 nonrule_avg_precision=round(average_precision_score(n.y, n.p), 3),
                 nonrule_precision=round(tp / max(pred.sum(), 1), 3),
                 nonrule_recall=round(tp / max(n.y.sum(), 1), 3),
                 nonrule_raw_usd_m=round((n.p * n.disb).sum(), 1),
                 nonrule_threshold_usd_m=round(n.disb[pred].sum(), 1),
                 nonrule_calibrated_usd_m=round((q * n.disb).sum(), 1),
                 nonrule_added_usd_m=round(n.disb[pred & ~n.y].sum(), 1),
                 nonrule_missed_usd_m=round(n.disb[~pred & n.y].sum(), 1))
        for k in ["raw", "threshold", "calibrated"]:
            r[f"nonrule_{k}_err_pct"] = round(100 * (r[f"nonrule_{k}_usd_m"] / left - 1), 1)
            hyb = rule_usd + r[f"nonrule_{k}_usd_m"]
            r[f"hybrid_{k}_usd_m"] = round(hyb, 1)
            r[f"hybrid_{k}_err_pct"] = round(100 * (hyb / actual - 1), 1)
        for k, c in [("raw", "raw_expected"), ("threshold", "threshold"), ("calibrated", "calibrated")]:
            r[f"model_only_{k}_err_pct"] = model_only.loc[year, f"{c}_err_vs_matched_pct"]
        log(STEP, f"hybrid_{year}", **r)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(MET / "hybrid_check.csv", index=False)
    print(out.set_index("year").T.to_string())


if __name__ == "__main__":
    main()
