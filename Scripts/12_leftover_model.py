"""Step 4c: model for the rows the rebuilt PRESS rule (09) does not flag, and rolling backtest.

Estimate for year T = USD of rows the rule flags + model estimate on all other rows.
Everything is one-year-ahead, as on release day:
  fold(train_end): fit on 2010..train_end, score the non-rule rows of train_end + 1
  evaluate year T: model = fold(T-1) scores of T;
                   threshold (max F1) and isotonic dollar calibration fitted on fold(T-2) scores of T-1
                   (so nothing tuned on year T or later).

Variants (same features as 06 unless stated; C fixed at 06's tuned value):
  base         : trained on all rows (= 06 baseline)
  all_flag     : all rows + a feature "rule flags this row"
  nonrule      : trained on non-rule rows only
  nonrule_long : non-rule rows only, 2,000 characters of text instead of 600

Usage:
  python 12_leftover_model.py compare                  # all variants, test 2023-2024
  python 12_leftover_model.py backtest VARIANT 2018 2024
Outputs: predictions/leftover/<variant>_to<train_end>_<year>.parquet,
         metrics/leftover_<mode>.csv, metrics/leftover_donor_top10_<variant>_<year>.csv
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from config import OUTPUT, duck
from features import Featurizer, fetch, iter_chunks, rows_query
from provenance import log

warnings.filterwarnings("ignore", category=FutureWarning)
STEP = "12_leftover_model"
SAMPLE = (1.0, 0.3, 0.015)
C = json.load(open(OUTPUT / "metrics" / "tuning.json"))["C"]
PRED = OUTPUT / "predictions" / "leftover"
MET = OUTPUT / "metrics"
NONRULE = "NOT coalesce(r.rule_final, false)"
VARIANTS = {
    "base": dict(train="all", use_rule=False, text_chars=600),
    "all_flag": dict(train="all", use_rule=True, text_chars=600),
    "nonrule": dict(train="nonrule", use_rule=False, text_chars=600),
    "nonrule_long": dict(train="nonrule", use_rule=False, text_chars=2000),
}
THR_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def fold(con, name, train_end):
    """Fit on 2010..train_end; score non-rule rows of train_end+1. Cached on disk."""
    year = train_end + 1
    out = PRED / f"{name}_to{train_end}_{year}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    v = VARIANTS[name]
    t = time.time()
    where = f"c.year BETWEEN 2010 AND {train_end}" + (f" AND {NONRULE}" if v["train"] == "nonrule" else "")
    df = fetch(con, rows_query(where, label_cutoff=train_end, sample=SAMPLE, with_rule=True,
                               text_chars=v["text_chars"]))
    fz = Featurizer(use_history=True, use_rule=v["use_rule"])
    X = fz.fit_transform(df)
    model = LogisticRegression(C=C, solver="liblinear", max_iter=200).fit(X, df.y.astype(int), sample_weight=df.w)
    info = dict(train_rows=len(df), train_pos=int(df.y.sum()), features=X.shape[1])
    del X, df
    parts = []
    for ch in iter_chunks(con, rows_query(f"c.year = {year} AND {NONRULE}", label_cutoff=train_end,
                                          with_rule=True, text_chars=v["text_chars"])):
        parts.append(ch[["raw_row", "year", "y", "disb", "donor_name", "purpose_code"]]
                     .assign(p=model.predict_proba(fz.transform(ch))[:, 1]))
    pred = pd.concat(parts, ignore_index=True)
    pred["disb"] = pred.disb.fillna(0)
    pred["y"] = pred.y.astype(bool)
    pred.to_parquet(out, index=False)
    log(STEP, f"fold_{name}_to{train_end}", C=C, sample_rates=SAMPLE, secs=round(time.time() - t),
        scored_year=year, scored_rows=len(pred), **info, **v)
    return pred


def rule_totals(con):
    return con.execute(f"""
        SELECT l.year, sum(coalesce(c.usd_disbursement_defl, 0)) FILTER (WHERE r.rule_final) AS rule_usd,
               sum(coalesce(c.usd_disbursement_defl, 0)) FILTER (WHERE l.y) AS press_usd
        FROM read_parquet('{(OUTPUT / 'labels.parquet').as_posix()}') l
        JOIN read_parquet('{(OUTPUT / 'press_rule.parquet').as_posix()}') r USING (raw_row)
        JOIN read_parquet('{(OUTPUT / 'crs_slim_2010_2024.parquet').as_posix()}') c USING (raw_row)
        WHERE NOT l.excluded GROUP BY 1""").fetchdf().set_index("year")


def evaluate(name, year, cal, tst, totals):
    f1 = [precision_recall_fscore_support(cal.y, cal.p >= t, average="binary", zero_division=0)[2] for t in THR_GRID]
    thr = float(THR_GRID[int(np.argmax(f1))])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(cal.p, cal.y.astype(float), sample_weight=cal.disb.clip(lower=0) + 1e-9)
    q = iso.predict(tst.p)
    yhat = tst.p >= thr
    prec, rec, f, _ = precision_recall_fscore_support(tst.y, yhat, average="binary", zero_division=0)
    left = tst.disb[tst.y].sum()
    rule_usd, press = totals.loc[year, "rule_usd"], totals.loc[year, "press_usd"]
    r = dict(variant=name, year=year, thr=thr, press_usd_m=round(press, 1), rule_usd_m=round(rule_usd, 1),
             left_usd_m=round(left, 1), left_rows=int(tst.y.sum()),
             ap=round(average_precision_score(tst.y, tst.p), 3), precision=round(prec, 3), recall=round(rec, 3),
             f1=round(f, 3), added_usd_m=round(tst.disb[yhat & ~tst.y].sum(), 1),
             missed_usd_m=round(tst.disb[~yhat & tst.y].sum(), 1),
             left_threshold_usd_m=round(tst.disb[yhat].sum(), 1), left_calibrated_usd_m=round((q * tst.disb).sum(), 1),
             left_raw_usd_m=round((tst.p * tst.disb).sum(), 1))
    for k in ["threshold", "calibrated", "raw"]:
        r[f"left_{k}_err_pct"] = round(100 * (r[f"left_{k}_usd_m"] / left - 1), 1)
        r[f"total_{k}_usd_m"] = round(rule_usd + r[f"left_{k}_usd_m"], 1)
        r[f"total_{k}_err_pct"] = round(100 * (r[f"total_{k}_usd_m"] / press - 1), 1)
    return r, tst.assign(q=q)


def donor_top10(name, year, tst, con):
    """Donor ranking of the full estimate (rule rows + calibrated model) vs PRESS."""
    rule = con.execute(f"""
        SELECT c.donor_name, sum(coalesce(c.usd_disbursement_defl, 0)) AS rule_usd,
               sum(coalesce(c.usd_disbursement_defl, 0)) FILTER (WHERE l.y) AS rule_act
        FROM read_parquet('{(OUTPUT / 'press_rule.parquet').as_posix()}') r
        JOIN read_parquet('{(OUTPUT / 'labels.parquet').as_posix()}') l USING (raw_row)
        JOIN read_parquet('{(OUTPUT / 'crs_slim_2010_2024.parquet').as_posix()}') c USING (raw_row)
        WHERE r.rule_final AND NOT l.excluded AND l.year = {year} GROUP BY 1""").fetchdf().set_index("donor_name")
    g = tst.assign(act=tst.disb.where(tst.y, 0), est=tst.q * tst.disb).groupby("donor_name")[["act", "est"]].sum()
    g = g.add(rule.rename(columns={"rule_act": "act", "rule_usd": "est"}), fill_value=0).fillna(0)
    g["rank_actual"] = g.act.rank(ascending=False, method="min").astype(int)
    g["rank_pred"] = g.est.rank(ascending=False, method="min").astype(int)
    top = g.sort_values("act", ascending=False).head(10)
    top.round(1).to_csv(MET / f"leftover_donor_top10_{name}_{year}.csv")
    return dict(top10_overlap=int(g.sort_values("est", ascending=False).head(10).index.isin(top.index).sum()),
                top10_spearman=round(spearmanr(top.rank_actual, top.rank_pred).statistic, 3))


def run(con, names, years, mode):
    totals = rule_totals(con)
    rows = []
    for name in names:
        for year in years:
            cal, tst = fold(con, name, year - 2), fold(con, name, year - 1)
            r, tq = evaluate(name, year, cal, tst, totals)
            r.update(donor_top10(name, year, tq, con))
            log(STEP, f"{mode}_{name}_{year}", **r)
            rows.append(r)
            print({k: r[k] for k in ["variant", "year", "ap", "recall", "added_usd_m", "missed_usd_m",
                                     "total_threshold_err_pct", "total_calibrated_err_pct"]}, flush=True)
    out = pd.DataFrame(rows)
    f = MET / f"leftover_{mode}.csv"
    out.to_csv(f, index=False)
    print(out.set_index(["variant", "year"]).T.to_string())


def main(args):
    PRED.mkdir(parents=True, exist_ok=True)
    con = duck()
    if args[0] == "compare":
        run(con, list(VARIANTS), [2023, 2024], "compare")
    elif args[0] == "backtest":
        run(con, [args[1]], list(range(int(args[2]), int(args[3]) + 1)), f"backtest_{args[1]}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["compare"])
