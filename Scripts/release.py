"""Release day: estimate year T's data and statistics financing from a new CRS file.

Results are "estimated from CRS using the PRESS method": an early, unofficial read of where the
next PRESS will go, not a PRESS figure.

  1. python release.py 2025 --crs "Input Data/<new CRS file>.parquet"
       slims year T from the new file, applies the rebuilt PRESS rule (09, PARIS21's full review
       list), trains the nonrule model on 2010..T-1 (12), scores T's other rows, and writes
       Output Data/release_<T>/:
         estimate_<T>.csv            central estimate and range (before review)
         estimate_by_donor_<T>.csv
         large_projects_<T>.csv      rows that move the estimate most, for a manual check
  2. Open large_projects_<T>.csv and write "drop" in review_decision for projects that are
     clearly not data/statistics support. One "drop" removes every row of year T with the same
     donor and title.
  3. python release.py 2025 --apply-review
       re-reads the decisions and rewrites estimate_<T>.csv with before/after-review figures;
       lists every dropped row in review_dropped_<T>.csv.

Estimate = USD of rows the rule flags + sum of p x disbursement on all other rows (the estimator
with the smallest backtest error, 13). Range = central / (1 + e) for the smallest and largest
backtest errors e of 2018-2024 (metrics/leftover_backtest_nonrule.csv; only years before T in
--test). The range assumes the large projects have been reviewed (see validation_report.md).

Options:
  --test       rehearsal on a past year with the pipeline's own CRS file: review list limited to
               entries first seen before T, compared with PRESS. Writes release_<T>_test/.
  --dry-run    run on a year whose CRS data is incomplete, to check the code path. Writes
               release_<T>_dryrun/.
  --top N      rows in large_projects (default 200).

Amounts: USD millions in the new file's constant prices (usd_disbursement_defl) and in current
prices (usd_disbursement). The price base is the new file's, so it may differ from the 2024
prices used in the backtest.
"""
import importlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import CRS_RAW, OUTPUT, PRESS_FORECASTS, YEAR_MAX, duck
from features import Featurizer, fetch, iter_chunks, rows_query
from components import add_component
from provenance import log, log_input

warnings.filterwarnings("ignore", category=FutureWarning)
slim01 = importlib.import_module("01_slim_crs")
lab05 = importlib.import_module("05_build_labels")
rule09 = importlib.import_module("09_press_rule")
leftover12 = importlib.import_module("12_leftover_model")

STEP = "release"
NONRULE = "NOT coalesce(r.rule_final, false)"
LABEL = "estimated from CRS using the PRESS method"
DETAIL = ["donor_code", "donor_name", "agency_name", "recipient_name", "crs_id", "project_title",
          "short_description", "long_description", "purpose_code", "purpose_name"]


class Paths:
    def __init__(self, year, mode):
        self.dir = OUTPUT / f"release_{year}{'_' + mode if mode != 'release' else ''}"
        self.slim = self.dir / f"crs_slim_{year}.parquet"
        self.labels = self.dir / f"labels_{year}.parquet"
        self.titles = self.dir / f"rule_titles_{year}.parquet"
        self.rule = self.dir / f"press_rule_{year}.parquet"
        self.scores = self.dir / f"scores_{year}.parquet"
        self.estimate = self.dir / f"estimate_{year}.csv"
        self.by_donor = self.dir / f"estimate_by_donor_{year}.csv"
        self.large = self.dir / f"large_projects_{year}.csv"
        self.dropped = self.dir / f"review_dropped_{year}.csv"


# ------------------------------------------------------------------ build steps
def slim(con, crs, year, P):
    log_input(STEP, crs, source="OECD CRS bulk download (parquet) for the release estimate")
    src = f"read_parquet('{crs.as_posix()}', file_row_number=true)"
    con.execute(f"""COPY (SELECT file_row_number AS raw_row, {', '.join(slim01.KEEP)} FROM {src} WHERE year = {year})
                    TO '{P.slim.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    n, cur, defl = con.execute(f"""SELECT count(*), sum(usd_disbursement), sum(usd_disbursement_defl)
                                   FROM read_parquet('{P.slim.as_posix()}')""").fetchone()
    log(STEP, "slim", year=year, source=crs.name, rows=n, usd_disb_current_m=round(cur or 0, 1),
        usd_disb_defl_m=round(defl or 0, 1), defl_over_current=round((defl or 0) / (cur or 1), 4),
        note="defl/current near 1 means the file's price base is this year", output=P.slim.name)
    if not n:
        raise SystemExit(f"No {year} rows in {crs}")
    # factor to restate this file's constant prices in the forecast benchmark's price base (2024):
    # value of a 2024 dollar in the file's prices, from the file's own 2024 rows (1.0 for a 2024-base file)
    base = 2024
    c24, d24 = con.execute(f"SELECT sum(usd_disbursement), sum(usd_disbursement_defl) FROM {src} WHERE year = {base}").fetchone()
    factor = (d24 / c24) if c24 else None
    json.dump(dict(price_base_target=base, factor_file_prices_per_2024_usd=factor), open(P.dir / "price_factor.json", "w"))
    log(STEP, "price_factor", target_base=base, factor=round(factor, 4) if factor else None,
        note="estimate in 2024 prices = estimate in file prices / factor")


def labels(con, year, P, test):
    aid = ", ".join(f"'{a}'" for a in lab05.EXCLUDE_AID_T)
    cat = ", ".join(str(c) for c in lab05.EXCLUDE_CATEGORY)
    y = "coalesce(k.y, false)" if test else "false"
    join = f"LEFT JOIN read_parquet('{lab05.LABELS.as_posix()}') k USING (raw_row)" if test else ""
    con.execute(f"""COPY (
        SELECT s.raw_row, s.year, {y} AS y,
               CASE WHEN aid_t IN ({aid}) THEN 'aid type ' || aid_t
                    WHEN category IN ({cat}) THEN 'category ' || category::VARCHAR END AS exclusion_reason,
               exclusion_reason IS NOT NULL AS excluded, false AS kw
        FROM read_parquet('{P.slim.as_posix()}') s {join}) TO '{P.labels.as_posix()}' (FORMAT parquet)""")
    n, ex, usd = con.execute(f"""SELECT count(*), sum(excluded::INT),
            sum(CASE WHEN excluded THEN coalesce(c.usd_disbursement_defl, 0) END)
        FROM read_parquet('{P.labels.as_posix()}') JOIN read_parquet('{P.slim.as_posix()}') c USING (raw_row)""").fetchone()
    log(STEP, "exclusions", year=year, rule=f"aid_t in {lab05.EXCLUDE_AID_T} or category in {lab05.EXCLUDE_CATEGORY}",
        rows=n, excluded_rows=ex, excluded_usd_m=round(usd or 0, 1), labels_from_press=test)


def rule(con, year, P, test):
    res = rule09.load_resources(step=STEP)
    d = rule09.titles_for(con, P.slim, res, cache=pd.read_parquet(rule09.TITLES))
    d.to_parquet(P.titles, index=False)
    if test:
        from review import entries_known_before
        entries = entries_known_before(con, year)
        log(STEP, "review_list_asof", year=year, entries_used=len(entries),
            note="rehearsal: only entries first matched before this year")
    else:
        entries = None  # PARIS21's full list
    rule09.build_rule(con, P.slim, d, P.rule, entries=entries, step=STEP)


def model(con, year, P):
    if year - 1 > YEAR_MAX:
        raise SystemExit(f"Training data end in {YEAR_MAX}; extend the pipeline before estimating {year}")
    t = time.time()
    train_end = year - 1
    df = fetch(con, rows_query(f"c.year BETWEEN 2010 AND {train_end} AND {NONRULE}", label_cutoff=train_end,
                               sample=leftover12.SAMPLE, with_rule=True))
    fz = Featurizer(use_history=True)
    X = fz.fit_transform(df)
    m = LogisticRegression(C=leftover12.C, solver="liblinear", max_iter=200, random_state=0).fit(X, df.y.astype(int), sample_weight=df.w)
    info = dict(train_years=f"2010-{train_end}", train_rows=len(df), train_pos=int(df.y.sum()), C=leftover12.C,
                sample_rates=leftover12.SAMPLE)
    del X, df
    parts = []
    q = rows_query(f"c.year = {year} AND {NONRULE}", label_cutoff=train_end, with_rule=True,
                   slim=P.slim, labels=P.labels, rule=P.rule)
    for ch in iter_chunks(con, q):
        parts.append(ch[["raw_row", "y", "disb", "donor_name"]].assign(p=m.predict_proba(fz.transform(ch))[:, 1]))
    s = pd.concat(parts, ignore_index=True)
    s["disb"] = s.disb.fillna(0)
    s.to_parquet(P.scores, index=False)
    log(STEP, "model", year=year, scored_rows=len(s), secs=round(time.time() - t), output=P.scores.name, **info)


# ------------------------------------------------------------------ estimate
def rows_in_estimate(con, P):
    """Every row with p > 0: rule rows (p = 1) and scored rows, with details and amounts."""
    con.register("sc", pd.read_parquet(P.scores, columns=["raw_row", "p"]))
    d = con.execute(f"""
        SELECT c.raw_row, CASE WHEN r.rule_final THEN 'rule' ELSE 'model' END AS source,
               CASE WHEN r.rule_final THEN 1.0 ELSE sc.p END AS p, l.y,
               coalesce(c.usd_disbursement_defl, 0) AS disb, coalesce(c.usd_disbursement, 0) AS disb_current,
               r.rule_route, r.stat_keywords, r.stat_acronyms, c.bi_multi,
               {', '.join('c.' + x for x in DETAIL)},
               regexp_replace(lower(trim(coalesce(c.project_title, c.short_description))), '\\s+', ' ', 'g') AS title_key
        FROM read_parquet('{P.slim.as_posix()}') c
        JOIN read_parquet('{P.labels.as_posix()}') l USING (raw_row)
        JOIN read_parquet('{P.rule.as_posix()}') r USING (raw_row)
        LEFT JOIN sc USING (raw_row)
        WHERE NOT l.excluded AND (r.rule_final OR sc.p IS NOT NULL)""").fetchdf()
    con.unregister("sc")
    d["expected_usd_m"] = d.p * d.disb
    d["expected_current_usd_m"] = d.p * d.disb_current
    return d


def backtest_range(year, test):
    bt = pd.read_csv(OUTPUT / "metrics" / "leftover_backtest_nonrule.csv")
    if test:
        bt = bt[bt.year < year]
    e = bt.total_raw_err_pct / 100
    return float(e.min()), float(e.max()), f"{bt.year.min()}-{bt.year.max()}"


def press_actual(con, year, P):
    return con.execute(f"""SELECT sum(coalesce(c.usd_disbursement_defl, 0))
        FROM read_parquet('{P.labels.as_posix()}') l JOIN read_parquet('{P.slim.as_posix()}') c USING (raw_row)
        WHERE l.y AND NOT l.excluded""").fetchone()[0]


def write_estimate(con, year, P, d, mode, crs, dropped=None):
    lo, hi, yrs = backtest_range(year, mode == "test")
    keep = d if dropped is None else d[~d.raw_row.isin(dropped.raw_row)]
    rule_usd, model_usd = keep.disb[keep.source == "rule"].sum(), keep.expected_usd_m[keep.source == "model"].sum()
    central = rule_usd + model_usd
    r = dict(year=year, label=LABEL, mode=mode, review_applied=dropped is not None,
             central_usd_m=round(central, 1), low_usd_m=round(central / (1 + hi), 1),
             high_usd_m=round(central / (1 + lo), 1), rule_usd_m=round(rule_usd, 1), model_usd_m=round(model_usd, 1),
             central_current_usd_m=round(keep.expected_current_usd_m.sum(), 1),
             range_from_backtest_years=yrs, backtest_err_min_pct=round(100 * lo, 1),
             backtest_err_max_pct=round(100 * hi, 1), price_base="constant prices of the CRS file used (usd_disbursement_defl)",
             crs_file=crs, model_train_years=f"2010-{year - 1}")
    if dropped is not None:
        full = d.disb[d.source == "rule"].sum() + d.expected_usd_m[d.source == "model"].sum()
        r.update(central_before_review_usd_m=round(full, 1), review_dropped_usd_m=round(full - central, 1),
                 review_dropped_rows=len(dropped), review_dropped_titles=int(dropped[["donor_name", "project_title"]]
                                                                             .drop_duplicates().shape[0]))
    pf = json.load(open(P.dir / "price_factor.json")) if (P.dir / "price_factor.json").exists() else {}
    f24 = pf.get("factor_file_prices_per_2024_usd")
    if not f24:
        print("WARNING: the CRS file has no 2024 rows, so the estimate cannot be restated in 2024 prices; "
              "the '2024prices' columns and the comparison with the PRESS forecast use the file's own prices. "
              "Use a CRS file that includes 2024 (the full time series).")
        r["price_factor_note"] = "no 2024 rows in CRS file: NOT restated in 2024 prices"
        f24 = 1.0
    r.update(price_factor_to_2024=round(f24, 4), central_2024prices_usd_m=round(central / f24, 1),
             low_2024prices_usd_m=round(r["low_usd_m"] / f24, 1), high_2024prices_usd_m=round(r["high_usd_m"] / f24, 1))
    if year in PRESS_FORECASTS:
        fc = PRESS_FORECASTS[year]
        c, lo_, hi_ = r["central_2024prices_usd_m"], r["low_2024prices_usd_m"], r["high_2024prices_usd_m"]
        r.update(press_forecast_usd_m=fc["usd_m"], press_forecast_price_base=fc.get("price_base"),
                 estimate_vs_forecast_pct=round(100 * (c / fc["usd_m"] - 1), 1),
                 forecast_within_range=bool(lo_ <= fc["usd_m"] <= hi_),
                 forecast_position=("below range" if fc["usd_m"] < lo_ else
                                    "above range" if fc["usd_m"] > hi_ else "within range"),
                 forecast_source=fc["source"], forecast_note=fc["note"] + "; compared in 2024 prices")
    if mode == "test":
        press = press_actual(con, year, P)
        r.update(press_crs_matched_usd_m=round(press, 1), central_err_pct=round(100 * (central / press - 1), 1),
                 press_within_range=bool(r["low_usd_m"] <= press <= r["high_usd_m"]))
    pd.DataFrame([r]).to_csv(P.estimate, index=False)
    g = add_component(keep).assign(rule_usd_m=keep.disb.where(keep.source == "rule", 0),
                                   model_usd_m=keep.expected_usd_m.where(keep.source == "model", 0)).groupby(
        ["donor_code", "donor_name", "component"], dropna=False)[["rule_usd_m", "model_usd_m", "expected_usd_m"]].sum(
    ).sort_values("expected_usd_m", ascending=False)
    g["share_pct"] = 100 * g.expected_usd_m / central
    g.round(2).to_csv(P.by_donor)
    log(STEP, "estimate", **{k: v for k, v in r.items() if k != "label"}, output=P.estimate.name)
    return r


def as_list(v):
    return list(v) if hasattr(v, "__iter__") and not isinstance(v, str) else []


def write_large(year, P, d, mode, top):
    x = d.sort_values("expected_usd_m", ascending=False).head(top).reset_index(drop=True)
    central = d.disb[d.source == "rule"].sum() + d.expected_usd_m[d.source == "model"].sum()
    x.insert(0, "rank", np.arange(1, len(x) + 1))
    x["cum_share_of_estimate_pct"] = (100 * x.expected_usd_m.cumsum() / central).round(1)
    x["hit_terms"] = ["; ".join([str(k) for k in as_list(a)] + [str(c).strip() for c in as_list(b)])
                      for a, b in zip(x.stat_keywords, x.stat_acronyms)]
    x["acronym_only"] = x.rule_route.eq("title acronym") & x.source.eq("rule")
    x.loc[x.source == "model", "rule_route"] = ""
    h = pd.read_parquet(OUTPUT / "history_titles.parquet")
    h = h[(h.year < year) & (h.year >= year - 3)].groupby(["donor_code", "title_key"])[["n", "pos"]].sum()
    h.columns = ["prev3y_rows", "prev3y_in_press"]
    x = x.merge(h, left_on=["donor_code", "title_key"], right_index=True, how="left")
    x[["prev3y_rows", "prev3y_in_press"]] = x[["prev3y_rows", "prev3y_in_press"]].fillna(0).astype(int)
    x["long_description"] = x.long_description.fillna("").str[:300]
    x["review_decision"] = ""
    cols = ["rank", "source", "expected_usd_m", "p", "cum_share_of_estimate_pct", "donor_name", "agency_name",
            "recipient_name", "crs_id", "project_title", "short_description", "long_description", "purpose_code",
            "purpose_name", "rule_route", "hit_terms", "acronym_only", "prev3y_rows", "prev3y_in_press", "raw_row"]
    if mode == "test":
        x["in_press"] = x.y.astype(bool)
        cols.append("in_press")
    cols.append("review_decision")
    x["expected_usd_m"], x["p"] = x.expected_usd_m.round(3), x.p.round(3)
    out = P.large
    if out.exists() and pd.read_csv(out, dtype=str).review_decision.fillna("").str.strip().ne("").any():
        out = P.dir / f"large_projects_{year}_new.csv"
        print(f"{P.large.name} already has review decisions; not overwritten. New list: {out.name}")
    x[cols].to_csv(out, index=False, encoding="utf-8-sig")
    log(STEP, "large_projects", year=year, rows=len(x), share_of_estimate_pct=float(x.cum_share_of_estimate_pct.iloc[-1]),
        acronym_only_rows=int(x.acronym_only.sum()), output=out.name)


def read_review(P, d):
    lp = pd.read_csv(P.large, dtype=str, encoding="utf-8-sig")
    marks = lp[lp.review_decision.fillna("").str.strip().str.lower() == "drop"][["donor_name", "project_title"]]
    marks = marks.drop_duplicates()
    m = d.merge(marks.assign(_drop=True), on=["donor_name", "project_title"], how="left")
    dropped = d[m._drop.fillna(False).astype(bool).values]
    other = lp.review_decision.fillna("").str.strip().str.lower()
    unknown = sorted(set(other[(other != "") & (other != "drop")]))
    if unknown:
        print(f"Ignored review_decision values (only 'drop' is used): {unknown}")
    return marks, dropped


# ------------------------------------------------------------------ main
def main(a):
    year = int(a[0])
    mode = "test" if "--test" in a else "dryrun" if "--dry-run" in a else "release"
    top = int(a[a.index("--top") + 1]) if "--top" in a else 200
    P = Paths(year, mode)
    con = duck()
    if "--apply-review" in a:
        crs = pd.read_csv(P.estimate).crs_file.iloc[0]
        d = rows_in_estimate(con, P)
        marks, dropped = read_review(P, d)
        dropped[["raw_row", "source", "expected_usd_m", "donor_name", "recipient_name", "crs_id", "project_title"]].to_csv(
            P.dropped, index=False, encoding="utf-8-sig")
        log(STEP, "review_applied", year=year, titles_marked=len(marks), rows_dropped=len(dropped),
            usd_dropped_m=round(dropped.expected_usd_m.sum(), 1), output=P.dropped.name)
        r = write_estimate(con, year, P, d, mode, crs, dropped=dropped)
    else:
        if mode == "test":
            crs = CRS_RAW
        else:
            if "--crs" not in a:
                raise SystemExit("Give the new CRS file: --crs \"Input Data/<file>.parquet\"")
            crs = Path(a[a.index("--crs") + 1])
            crs = crs if crs.is_absolute() else (OUTPUT.parent / crs).resolve()
        P.dir.mkdir(parents=True, exist_ok=True)
        log(STEP, "start", year=year, mode=mode, crs=str(crs), output_dir=P.dir.name)
        slim(con, crs, year, P)
        labels(con, year, P, mode == "test")
        rule(con, year, P, mode == "test")
        con.close()
        con = duck()  # fresh connection: training on 2010..T-1 needs DuckDB's full memory allowance
        model(con, year, P)
        d = rows_in_estimate(con, P)
        r = write_estimate(con, year, P, d, mode, crs.name)
        write_large(year, P, d, mode, top)
    print(pd.Series(r).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
