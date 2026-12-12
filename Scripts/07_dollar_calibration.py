"""Step 4 (first pass): turn project probabilities into a dollar estimate.

Compares three ways to get a dollar total from project probabilities p: the plain sum of
p x disbursement, the sum over rows with p >= the tuned threshold, and isotonic recalibration of
p fitted on the PREVIOUS year's out-of-sample predictions, weighted by disbursement (calibrated
per dollar), applied to the test year. This mirrors release day: calibrate on 2024 predictions from a model trained to 2023,
apply to 2025 predictions from a model trained to 2024.

  calibrate on V_2022 (model to 2021) -> apply to A_brief 2023 (model to 2022)
  calibrate on A_brief 2023 (model to 2022) -> apply to B_ahead24 2024 (model to 2023)

Output: metrics/dollar_calibration.csv, metrics/donor_top10_calibrated_<year>.csv
"""
import json

import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

from config import OUTPUT, PRESS_CLEAN
from provenance import log

STEP = "07_dollar_calibration"
PRED = OUTPUT / "predictions"
MET = OUTPUT / "metrics"
THR = json.load(open(OUTPUT / "metrics" / "tuning.json"))["thr"]  # threshold chosen in 06 tuning
PAIRS = [("V_2022", 2022, "A_brief", 2023), ("A_brief", 2023, "B_ahead24", 2024)]


def load(name, year):
    d = pd.read_parquet(PRED / f"pred_{name}_{year}.parquet")
    d["disb"] = d.disb.fillna(0)
    d["y"] = d.y.astype(bool)
    return d


def main():
    press = pd.read_parquet(PRESS_CLEAN, columns=["reporting_year", "usd_disbursement_defl"])
    published = press.groupby("reporting_year").usd_disbursement_defl.sum() / 1e6
    rows = []
    for cal_name, cal_year, test_name, year in PAIRS:
        cal, tst = load(cal_name, cal_year), load(test_name, year)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(cal.p, cal.y.astype(float), sample_weight=cal.disb.clip(lower=0) + 1e-9)
        tst["q"] = iso.predict(tst.p)
        actual = tst.disb[tst.y].sum()
        r = dict(year=year, calibrated_on=f"{cal_name} {cal_year}", test_model=test_name,
                 press_published_usd_m=round(published[year], 1), press_crs_matched_usd_m=round(actual, 1),
                 raw_expected_usd_m=round((tst.p * tst.disb).sum(), 1),
                 threshold_usd_m=round(tst.disb[tst.p >= THR].sum(), 1),
                 calibrated_usd_m=round((tst.q * tst.disb).sum(), 1))
        for k in ["raw_expected", "threshold", "calibrated"]:
            r[f"{k}_err_vs_matched_pct"] = round(100 * (r[f"{k}_usd_m"] / actual - 1), 1)
            r[f"{k}_err_vs_published_pct"] = round(100 * (r[f"{k}_usd_m"] / published[year] - 1), 1)
        g = tst.assign(act=tst.disb.where(tst.y, 0), est=tst.q * tst.disb).groupby("donor_name")[["act", "est"]].sum()
        g["rank_actual"] = g.act.rank(ascending=False, method="min").astype(int)
        g["rank_pred"] = g.est.rank(ascending=False, method="min").astype(int)
        top = g.sort_values("act", ascending=False).head(10)
        r["top10_overlap"] = int(g.sort_values("est", ascending=False).head(10).index.isin(top.index).sum())
        r["top10_spearman"] = round(spearmanr(top.rank_actual, top.rank_pred).statistic, 3)
        top.round(1).to_csv(MET / f"donor_top10_calibrated_{year}.csv")
        log(STEP, f"calibrated_{year}", **r)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(MET / "dollar_calibration.csv", index=False)
    print(out.set_index("year").T.to_string())


if __name__ == "__main__":
    main()
