"""Shared paths and settings for the PRESS-from-CRS pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "Input Data"
OUTPUT = ROOT / "Output Data"
GRAPHS = ROOT / "Graphs"

# Raw inputs (read-only; never written to)
CRS_RAW = INPUT / "CRS.parquet"
PRESS_RAW = INPUT / "PRESS 2026 data Dec 2026.xlsx"

# Derived files
CRS_SLIM = OUTPUT / "crs_slim_2010_2024.parquet"
PRESS_CLEAN = OUTPUT / "press_2026_clean.parquet"
JOINED = OUTPUT / "press_crs_joined.parquet"
PROVENANCE_LOG = OUTPUT / "provenance_log.jsonl"

YEAR_MIN, YEAR_MAX = 2010, 2024

# DuckDB settings for an 8 GB machine
DUCKDB_MEMORY_LIMIT = "1500MB"
DUCKDB_THREADS = 2
DUCKDB_TEMP = OUTPUT / "_duckdb_tmp"


def duck():
    import duckdb

    DUCKDB_TEMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"SET threads={DUCKDB_THREADS}")
    con.execute(f"SET temp_directory='{DUCKDB_TEMP.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET enable_progress_bar=false")
    return con

# PARIS21's own forecasts from published PRESS reports: benchmarks the release estimate is compared
# with (USD millions). Source and price base as given by the user on 2026-12-11.
PRESS_FORECASTS = {
    2025: dict(usd_m=1340.0, source="PRESS 2026 report, PARIS21 forecasting methodology",
               price_base=2024, note="constant 2024 USD (confirmed by user 2026-12-11); PRESS totals include IMF rows, which CRS-based estimates miss"),
}

# ---------------------------------------------------------------- forecasts beyond the estimate year
# Elasticity of data/statistics disbursements to ODA, from the user's elasticity analysis
# (Input Data/press_oda_elasticity_handoff.zip: HANDOFF.md and press_oda_elasticity.xlsx, Scenario_2025_2027).
# Formula per component c and year t (handoff):  S_c(t) = S_c(t-1) * exp(b * [lam*ln(1+g_c(t)) + (1-lam)*ln(1+g_c(t-1))] + drift)
FORECAST = dict(
    elasticities={"low pass-through": 0.6, "central": 1.0, "downside": 1.4},
    lam=0.4,      # share of the response in the same year; rest follows next year (handoff: annual 0.36 / medium-run 0.89)
    lam_sensitivity=1.0,  # all of the response in the same year (no carry-over of earlier cuts)
    drift=0.0,
    source="press_oda_elasticity_handoff.zip (user's analysis, 6-12 Dec 2026): elasticity about 1.0, range 0.6-1.4",
)
_OECD_APR = ("OECD data explainer 'A historic decline in foreign aid: Preliminary 2025 ODA data', 9 Apr 2026, "
             "updated 23 Jun 2026, https://www.oecd.org/en/data/insights/data-explainers/2026/04/"
             "a-historic-decline-in-foreign-aid-preliminary-2025-oda-data.html (read 2026-12-11)")
_OECD_JUN = ("OECD Policy Brief 'ODA projections for 2026 and the near-term', 19 Jun 2026, "
             "https://doi.org/10.1787/d7c74fa2-en, full report https://www.oecd.org/en/publications/2026/06/"
             "oda-projections-for-2026-and-the-near-term_10979bc6/full-report.html (read 2026-12-11): net ODA "
             "(cash basis, constant 2024 USD) -23.3% in 2025, -6.9% projected 2026, 2028 9.9% below 2025; multilateral "
             "ODA -12.7% 2025, -3.4% 2026; by institution 2026: UN -4.8%, World Bank -6.3%, regional banks -5%")
_FLAT = dict(eu=0.0, non_dac=0.0, world_bank=0.0, private=0.0)
# Real growth of the ODA envelope each component follows (keys: us, other_dac, eu, non_dac, world_bank,
# other_multi, private), plus dac_total for the straight-cut method. One or more scenarios per year;
# 'use' names the scenario forecasts use. In April 2027 add an 'actual' scenario for 2026 (preliminary
# 2026 ODA) and set use='actual'; add a 2027 entry to extend the forecast a year.
ODA_GROWTH = {
    2024: dict(use="crs", scenarios={"crs": dict(
        us=-0.0348, other_dac=-0.0476, eu=-0.0540, non_dac=-0.0248, world_bank=0.0518, other_multi=-0.0744,
        private=0.0, dac_total=-0.061)},
        source="Components: handoff Scenario sheet col C (CRS gross ODA disbursements, constant 2024 USD, "
               "OECD Data Explorer export 2026-12-06). dac_total: ODA fell 6.1% in 2024 (" + _OECD_APR + ")"),
    2025: dict(use="oecd_jun2026", scenarios={
        "oecd_jun2026": dict(_FLAT, us=-0.569, other_dac=-0.061, other_multi=-0.127, world_bank=0.064,
                             dac_total=-0.233),
        "oecd_apr2026": dict(us=-0.569, other_dac=-0.058, other_multi=-0.127, dac_total=-0.231, **_FLAT)},
        source="Default (user's choice 2026-12-11, latest OECD figures): net ODA -23.3% (" + _OECD_JUN + "). "
               "US -56.9% and multilateral ODA -12.7% (" + _OECD_APR + "; the June brief abstract gives no "
               "component split). Other DAC derived as in the handoff from the total less the US, using the "
               "US share of CRS DAC disbursements 2024 (33.9%): (-0.233 + 0.339 x 0.569) / 0.661 = -6.1% "
               "(April total -23.1% gives -5.8%). World Bank +6.4%: DAC core support to the World Bank in 2025 "
               "(" + _OECD_JUN + "; applied at the user's request 2026-12-11; the April scenario keeps it flat). "
               "EU, non-DAC, private: flat (handoff assumptions)."),
    2026: dict(use="oecd_jun2026", scenarios={
        "oecd_apr2026": dict(us=-0.058, other_dac=-0.058, other_multi=-0.058, dac_total=-0.058, **_FLAT),
        "oecd_jun2026": dict(_FLAT, us=-0.069, other_dac=-0.069, other_multi=-0.049, world_bank=-0.063,
                             dac_total=-0.069)},
        source="Default (user's choice 2026-12-11, latest OECD projection): net ODA -6.9% for US and other DAC; "
               "other multilaterals -4.9%, the mean of DAC contributions to the UN (-4.8%) and regional banks (-5%) "
               "(" + _OECD_JUN + "). World Bank -6.3%: projected 2026 change in DAC core contributions to the World Bank "
               "(same brief; applied at the user's request 2026-12-11, replacing the handoff's flat assumption for "
               "2026). Alternative: -5.8% DAC ODA for all, World Bank flat (" + _OECD_APR + "). "
               "Applied to US, other DAC and other multilaterals alike (no US-specific path; the OECD attributes "
               "most of the 2026 fall to the US, so likely optimistic for the US). EU, non-DAC, private flat."),
    2027: dict(use="oecd_jun2026", scenarios={
        "oecd_jun2026": dict(us=-0.016, other_dac=-0.016, other_multi=-0.016, dac_total=-0.016, **_FLAT)},
        source="PROVISIONAL. Derived: the OECD projects net ODA in 2028 9.9% below 2025 after -6.9% in 2026, "
               "i.e. (0.901 / 0.931)^(1/2) - 1 = -1.6% a year in 2027-28 (" + _OECD_JUN + "). The OECD notes the "
               "flatter post-2026 trend partly reflects flatlining ODA/GNI for non-reporting members and may "
               "understate cuts. World Bank flat in 2027 (no OECD institution figure beyond 2026). Replace after "
               "April 2027 (actual 2026, new projections)."),
}
COMPONENT_KEYS = {"United States": "us", "Other DAC": "other_dac", "EU Institutions": "eu",
                  "Non-DAC bilateral": "non_dac", "World Bank (IDA + IBRD)": "world_bank",
                  "Other multilaterals": "other_multi", "Private foundations": "private"}
