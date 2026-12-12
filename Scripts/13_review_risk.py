"""Step 4d: how much would unreviewed new projects add on release day?

The 12 backtest used PARIS21's current review removal list for every year. On release day for
year T, removals of projects first seen in T are not known yet, so those rows would be counted
in full by the rule. For each year 2011-2024 this script:
  - splits the list's removals in T into entries already seen before T and new in T;
  - adds the new-in-T rows to the estimate (they become rule rows with p = 1; in the backtest the
    nonrule model gave them p, so the change is sum((1 - p) x disb));
  - recomputes the backtest's total error "as on release day";
  - checks how much of the new-in-T removal money a reviewer would catch by checking only the
    largest rule rows (top 25 / 50 / 100 / 200 by disbursement).
Output: metrics/review_risk_by_year.csv
"""
import pandas as pd

from config import OUTPUT, duck
from provenance import log
from review import candidates, rule_asof

STEP = "13_review_risk"
MET = OUTPUT / "metrics"
PRED = OUTPUT / "predictions" / "leftover"
TOPS = [25, 50, 100, 200]


def main():
    con = duck()
    c = candidates(con)
    c = c[~c.excluded]
    bt = pd.read_csv(MET / "leftover_backtest_nonrule.csv").set_index("year")
    rows = []
    for T in range(2011, 2025):
        d = c[c.year == T].copy()
        d["release_rule"] = rule_asof(d, T)
        listed = d.other_ok & d.on_list
        new = d.release_rule & ~d.rule_final  # removed by entries first seen in T: counted on release day
        r = dict(year=T, list_removed_rows=int(listed.sum()), list_removed_usd_m=round(d.disb[listed].sum(), 1),
                 new_rows=int(new.sum()), new_usd_m=round(d.disb[new].sum(), 1),
                 new_in_press_rows=int((new & d.y).sum()))
        # rank of release-day rule rows by disbursement: does reviewing the top N catch the new removals?
        ranked = d[d.release_rule].sort_values("disb", ascending=False).reset_index(drop=True)
        for n in TOPS:
            top = ranked.head(n)
            caught = top.disb[~top.rule_final].sum()
            r[f"caught_top{n}_pct"] = round(100 * caught / max(r["new_usd_m"], 1e-9), 1) if r["new_usd_m"] else None
        r["top200_min_disb_usd_m"] = round(ranked.disb.iloc[min(199, len(ranked) - 1)], 2)
        if T in bt.index:
            p = pd.read_parquet(PRED / f"nonrule_to{T - 1}_{T}.parquet", columns=["raw_row", "p"])
            nd = d[new].merge(p, on="raw_row", how="left")
            add = ((1 - nd.p.fillna(0)) * nd.disb).sum()
            press = bt.loc[T, "press_usd_m"]
            r["backtest_err_pct"] = bt.loc[T, "total_raw_err_pct"]
            r["release_day_add_usd_m"] = round(add, 1)
            r["release_day_err_pct"] = round(bt.loc[T, "total_raw_err_pct"] + 100 * add / press, 1)
            r["new_pct_of_press"] = round(100 * r["new_usd_m"] / press, 1)
        log(STEP, f"risk_{T}", **r)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(MET / "review_risk_by_year.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
