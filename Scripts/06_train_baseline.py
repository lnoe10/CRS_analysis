"""Step 2b/3: baseline model (logistic regression on hashed TF-IDF text + structured features).

Temporal validation only.
  tune      : train 2010-2021, validate on a weighted sample of 2022 -> pick C and threshold
  A_brief   : train 2010-2022, test on all 2023 and all 2024 rows (protocol in the brief)
  A_nohist  : as A_brief without project-history features (ablation)
  A_2018on  : as A_brief, training on 2018-2022 only (candidate method break in 2018)
  B_ahead24 : train 2010-2023, test 2024 (one year ahead, as on release day)
  V_2022    : train 2010-2021, score all 2022 rows (out-of-sample input for dollar calibration)
  A_title   : as A_brief plus donor+title history features (experiment; worse on 2023/2024)

Training uses all positives plus a stratified, deterministic sample of negatives (keyword hits
at KW_RATE, others at OTHER_RATE), weighted by 1/rate so probabilities refer to all CRS rows.
Purpose code 16062 is set to p = 1 after scoring (PRESS includes 99-100% of it every year).

Usage: python 06_train_baseline.py [setup ...]   (default: all)
"""
import json
import warnings
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from config import OUTPUT, PRESS_CLEAN, duck
from features import Featurizer, fetch, iter_chunks, rows_query
from provenance import log

warnings.filterwarnings("ignore", category=FutureWarning)
STEP = "06_train_baseline"
SAMPLE = (1.0, 0.3, 0.015)  # positives, keyword negatives, other negatives
C_GRID = [1.0, 3.0, 10.0, 30.0]
PRED_DIR = OUTPUT / "predictions"
METRICS_DIR = OUTPUT / "metrics"

SETUPS = {
    "V_2022": dict(train=(2010, 2021), tests=[2022], history=True),  # feeds dollar calibration for 2023
    "A_brief": dict(train=(2010, 2022), tests=[2023, 2024], history=True),
    "A_nohist": dict(train=(2010, 2022), tests=[2023, 2024], history=False),
    "A_2018on": dict(train=(2018, 2022), tests=[2023, 2024], history=True),
    "B_ahead24": dict(train=(2010, 2023), tests=[2024], history=True),
    "A_title": dict(train=(2010, 2022), tests=[2023, 2024], history=True, title_history=True),  # experiment, worse
}


def fit(con, y0, y1, history, C, title_history=False):
    df = fetch(con, rows_query(f"c.year BETWEEN {y0} AND {y1}", label_cutoff=y1, sample=SAMPLE))
    fz = Featurizer(use_history=history, use_title_history=title_history)
    X = fz.fit_transform(df)
    model = LogisticRegression(C=C, solver="liblinear", max_iter=200)
    model.fit(X, df.y.astype(int), sample_weight=df.w)
    info = dict(train_rows=len(df), train_pos=int(df.y.sum()), weighted_rows=round(df.w.sum()),
                features=X.shape[1])
    del X, df
    return fz, model, info


def apply_rules(df, p):
    return np.where(df.purpose_code == 16062, 1.0, p)


def tune(con):
    """Pick C (by weighted average precision) and threshold (max weighted F1) on 2022."""
    val = fetch(con, rows_query("c.year = 2022", label_cutoff=2021, sample=SAMPLE))
    best = None
    for C in C_GRID:
        t = time.time()
        fz, model, info = fit(con, 2010, 2021, True, C)
        p = apply_rules(val, model.predict_proba(fz.transform(val))[:, 1])
        ap = average_precision_score(val.y, p, sample_weight=val.w)
        thr_grid = np.arange(0.05, 0.96, 0.05)
        f1s = [precision_recall_fscore_support(val.y, p >= t_, average="binary", sample_weight=val.w,
                                               zero_division=0)[2] for t_ in thr_grid]
        thr = float(thr_grid[int(np.argmax(f1s))])
        log(STEP, "tune", C=C, weighted_ap=round(ap, 4), best_thr=thr, weighted_f1=round(max(f1s), 4),
            secs=round(time.time() - t), **info)
        if best is None or ap > best["ap"]:
            best = dict(C=C, thr=thr, ap=ap)
    json.dump(best, open(METRICS_DIR / "tuning.json", "w"), indent=2)
    return best


def evaluate(pred, year, thr, published):
    y, p, d = pred.y.astype(bool), pred.p, pred.disb.fillna(0)
    yhat = p >= thr
    prec, rec, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    actual = d[y].sum()
    out = dict(year=year, rows=len(pred), positives=int(y.sum()), threshold=thr,
               precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
               press_published_usd_m=round(published, 1), press_crs_matched_usd_m=round(actual, 1),
               est_expected_usd_m=round((p * d).sum(), 1), est_threshold_usd_m=round(d[yhat].sum(), 1))
    for k in ["expected", "threshold"]:
        out[f"err_{k}_vs_matched_pct"] = round(100 * (out[f"est_{k}_usd_m"] / actual - 1), 1)
        out[f"err_{k}_vs_published_pct"] = round(100 * (out[f"est_{k}_usd_m"] / published - 1), 1)

    g = pred.assign(act=d.where(y, 0), est=p * d).groupby("donor_name")[["act", "est"]].sum()
    g["rank_actual"] = g.act.rank(ascending=False, method="min").astype(int)
    g["rank_pred"] = g.est.rank(ascending=False, method="min").astype(int)
    top = g.sort_values("act", ascending=False).head(10)
    out["top10_overlap"] = int((g.sort_values("est", ascending=False).head(10).index.isin(top.index)).sum())
    out["top10_spearman"] = round(spearmanr(top.rank_actual, top.rank_pred).statistic, 3)
    return out, top.round(1)


def run_setup(con, name, cfg, best, published):
    t = time.time()
    y0, y1 = cfg["train"]
    fz, model, info = fit(con, y0, y1, cfg["history"], best["C"], cfg.get("title_history", False))
    log(STEP, f"fit_{name}", train_years=f"{y0}-{y1}", history=cfg["history"],
        title_history=cfg.get("title_history", False), C=best["C"],
        sample_rates=SAMPLE, secs=round(time.time() - t), **info)
    results = []
    for year in cfg["tests"]:
        parts = []
        for ch in iter_chunks(con, rows_query(f"c.year = {year}", label_cutoff=y1)):
            p = apply_rules(ch, model.predict_proba(fz.transform(ch))[:, 1])
            parts.append(ch[["raw_row", "year", "y", "disb", "donor_name", "purpose_code", "hist_state", "title_state"]]
                         .assign(p=p))
        pred = pd.concat(parts, ignore_index=True)
        pred.to_parquet(PRED_DIR / f"pred_{name}_{year}.parquet", index=False)
        m, top = evaluate(pred, year, best["thr"], published[year])
        m.update(setup=name, train_years=f"{y0}-{y1}", history=cfg["history"],
                 title_history=cfg.get("title_history", False))
        results.append(m)
        top.to_csv(METRICS_DIR / f"donor_top10_{name}_{year}.csv")
        log(STEP, f"test_{name}_{year}", **{k: v for k, v in m.items() if k not in ("setup",)})
    json.dump(results, open(METRICS_DIR / f"metrics_{name}.json", "w"), indent=2)
    return results


def main(names):
    PRED_DIR.mkdir(exist_ok=True)
    METRICS_DIR.mkdir(exist_ok=True)
    con = duck()
    press = pd.read_parquet(PRESS_CLEAN, columns=["reporting_year", "usd_disbursement_defl"])
    published = (press.groupby("reporting_year").usd_disbursement_defl.sum() / 1e6).to_dict()
    tfile = METRICS_DIR / "tuning.json"
    best = json.load(open(tfile)) if tfile.exists() else tune(con)
    print("tuning:", best)
    for n in names:
        run_setup(con, n, SETUPS[n], best, published)
    rows = [r for f in sorted(METRICS_DIR.glob("metrics_*.json")) for r in json.load(open(f))]
    pd.DataFrame(rows).to_csv(METRICS_DIR / "model_metrics.csv", index=False)
    print(pd.DataFrame(rows).set_index(["setup", "year"]).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or list(SETUPS))
