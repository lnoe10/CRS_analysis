"""Extend the release estimate forward with ODA paths: data and statistics disbursements, year T+1 (+2 ...).

Starts from the reviewed release estimate for year T (release_<T>/estimate_<T>.csv and the donor
breakdown), and projects each later year that has an ODA path in config.ODA_GROWTH.

Two methods (both labelled "projected from the CRS-based estimate", not PRESS figures):
  A. Straight cut: total(t) = total(t-1) x (1 + DAC ODA growth in t), elasticity 1, no lag
     (as PRESS 2026 Annex A applies OECD scenarios one-for-one).
  B. Elasticity by component (user's handoff model): for each component c,
       S_c(t) = S_c(t-1) x exp(b x [lam x ln(1+g_c(t)) + (1-lam) x ln(1+g_c(t-1))] + drift)
     with b = 0.6 / 1.0 / 1.4 and lam = 0.4 (headline) or 1.0 (no carry-over). The US, other DAC
     and other multilaterals follow their ODA envelopes; the World Bank follows DAC contributions to it
     where config gives one (2025: +6.4%, 2026: -6.3%); EU, non-DAC and private are flat.

Ranges carry the estimate year's range forward: low = estimate low x path factor (lowest case),
high = estimate high x path factor (highest case).

Also reports, per component, the change from PRESS 2024 to the year-T estimate next to the ODA
change: how far the CRS data confirm the elasticity assumption in year T.

Usage:
  python forecast.py 2025                 # from Output Data/release_2025/ (after --apply-review)
  python forecast.py 2025 --dir release_2025_dryrun
  python forecast.py 2024 --press-base    # check: project from PRESS 2024 (reproduces the handoff's 2025 paths)
Outputs (in the release folder, or metrics/ for --press-base): forecast_<T>.csv, forecast_components_<T>.csv
"""
import sys

import numpy as np
import pandas as pd

from components import COMPONENTS, add_component
from config import COMPONENT_KEYS, CRS_SLIM, FORECAST, ODA_GROWTH, OUTPUT, duck
from provenance import log

STEP = "forecast"
LABEL = "projected from the CRS-based estimate using OECD ODA paths (not a PRESS figure)"


def growth(year, scenario=None):
    e = ODA_GROWTH[year]
    name = scenario or e["use"]
    return name, e["scenarios"][name]


def press_components(year):
    con = duck()
    d = con.execute(f"""SELECT c.donor_code, c.bi_multi, sum(coalesce(c.usd_disbursement_defl, 0)) AS usd
        FROM read_parquet('{(OUTPUT / 'labels.parquet').as_posix()}') l
        JOIN read_parquet('{CRS_SLIM.as_posix()}') c USING (raw_row)
        WHERE l.y AND l.year = {year} GROUP BY ALL""").fetchdf()
    return add_component(d).groupby("component").usd.sum().reindex(COMPONENTS, fill_value=0.0)


def estimate_components(rdir, year):
    g = pd.read_csv(rdir / f"estimate_by_donor_{year}.csv")
    return g.groupby("component").expected_usd_m.sum().reindex(COMPONENTS, fill_value=0.0)


def path(base, year0, years, b, lam, scen):
    """Component levels for each year in `years`, starting from `base` in year0."""
    S, out = base.copy(), {}
    for t in years:
        _, gt = growth(t, scen.get(t))
        _, gp = growth(t - 1, scen.get(t - 1))
        k = np.array([b * (lam * np.log1p(gt[COMPONENT_KEYS[c]]) + (1 - lam) * np.log1p(gp[COMPONENT_KEYS[c]]))
                      + FORECAST["drift"] for c in base.index])
        S = S * np.exp(k)
        out[t] = S.copy()
    return out


def main(a):
    year = int(a[0])
    press_base = "--press-base" in a
    rdir = OUTPUT / (a[a.index("--dir") + 1] if "--dir" in a else f"release_{year}")
    years = sorted(y for y in ODA_GROWTH if y > year)
    if not years:
        raise SystemExit(f"No ODA path after {year} in config.ODA_GROWTH")
    if press_base:
        base = press_components(year)
        lo_r = hi_r = 1.0
        outdir, tag = OUTPUT / "metrics", f"{year}_press_base"
    else:
        est = pd.read_csv(rdir / f"estimate_{year}.csv").iloc[0]
        if not est.get("review_applied", False):
            print("Warning: estimate has no review applied yet (run release.py --apply-review first).")
        base = estimate_components(rdir, year)
        scale = est.central_usd_m / base.sum()  # by-donor sums equal the central estimate; guard rounding
        base = base * scale
        lo_r, hi_r = est.low_usd_m / est.central_usd_m, est.high_usd_m / est.central_usd_m
        outdir, tag = rdir, str(year)
    total0 = base.sum()
    rows, comp_rows = [], []
    # scenarios to show for each forecast year: every scenario recorded for that year
    scen_sets = [dict()]  # default ('use') for every year
    for t in years:
        for name in ODA_GROWTH[t]["scenarios"]:
            if name != ODA_GROWTH[t]["use"]:
                scen_sets.append({t: name})
    for scen in scen_sets:
        sname = " / ".join(f"{t}: {growth(t, scen.get(t))[0]}" for t in years)
        # A. straight cut
        tot = total0
        for t in years:
            tot *= 1 + growth(t, scen.get(t))[1]["dac_total"]
            rows.append(dict(method="A. straight cut (elasticity 1, no lag)", case="central", lam=None, b=1.0,
                             scenario=sname, year=t, central_usd_m=tot, low_usd_m=tot * lo_r, high_usd_m=tot * hi_r))
        # B. elasticity by component
        for lam, lam_label in [(FORECAST["lam"], "headline"), (FORECAST["lam_sensitivity"], "no carry-over")]:
            paths = {case: path(base, year, years, b, lam, scen) for case, b in FORECAST["elasticities"].items()}
            for t in years:
                tots = {case: p[t].sum() for case, p in paths.items()}
                rows.append(dict(method=f"B. elasticity by component, lam={lam} ({lam_label})", case="central",
                                 lam=lam, b=FORECAST["elasticities"]["central"], scenario=sname, year=t,
                                 central_usd_m=tots["central"], low_usd_m=min(tots.values()) * lo_r,
                                 high_usd_m=max(tots.values()) * hi_r,
                                 **{f"b={FORECAST['elasticities'][c]}_usd_m": v for c, v in tots.items()}))
                if lam == FORECAST["lam"]:
                    for case, p in paths.items():
                        for c in COMPONENTS:
                            comp_rows.append(dict(scenario=sname, case=case, b=FORECAST["elasticities"][case],
                                                  lam=lam, component=c, year=t, usd_m=p[t][c]))
    out = pd.DataFrame(rows)
    out.insert(0, "base_year", year)
    out.insert(1, "base_usd_m", total0)
    out["change_vs_base_pct"] = 100 * (out.central_usd_m / total0 - 1)
    out["label"] = LABEL
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(1)
    out.to_csv(outdir / f"forecast_{tag}.csv", index=False)

    comp = pd.DataFrame(comp_rows)
    base_df = pd.DataFrame(dict(component=COMPONENTS, base_usd_m=base.values))
    if not press_base and year - 1 in ODA_GROWTH:
        # does the year-T estimate confirm the elasticity? change from PRESS (T-1) vs ODA change in T
        prev = press_components(year - 1) if year - 1 <= 2024 else None
        if prev is not None:
            _, g = growth(year)
            base_df["press_prev_usd_m"] = prev.values
            base_df["change_pct"] = 100 * (base.values / prev.values - 1)
            base_df["oda_change_pct"] = [100 * g[COMPONENT_KEYS[c]] for c in COMPONENTS]
            with np.errstate(divide="ignore", invalid="ignore"):
                base_df["implied_elasticity"] = [np.log(s / p_) / np.log1p(g[COMPONENT_KEYS[c]])
                                                 if p_ > 0 and s > 0 and g[COMPONENT_KEYS[c]] != 0 else np.nan
                                                 for s, p_, c in zip(base.values, prev.values, COMPONENTS)]
    comp = comp.merge(base_df, on="component", how="left") if len(comp) else base_df
    comp.round(3).to_csv(outdir / f"forecast_components_{tag}.csv", index=False)
    base_df.round(3).to_csv(outdir / f"forecast_base_components_{tag}.csv", index=False)
    log(STEP, f"forecast_{tag}", base_year=year, base_usd_m=round(total0, 1), years=years,
        rows=len(out), press_base=press_base, elasticity_source=FORECAST["source"],
        oda_sources={t: ODA_GROWTH[t]["source"][:120] for t in [year] + years if t in ODA_GROWTH})
    pd.set_option("display.width", 220)
    print(base_df.round(1).to_string(index=False))
    print(out[["method", "scenario", "year", "central_usd_m", "low_usd_m", "high_usd_m", "change_vs_base_pct"]
              + [c for c in out.columns if c.startswith("b=")]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
