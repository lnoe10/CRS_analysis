# CRS 2025 data and statistics estimate (PRESS method)

Estimates 2025 financing for data and statistics from the OECD CRS by learning which CRS
projects PRESS (PARIS21) counts. Results are "estimated from CRS using the PRESS method",
not PRESS figures. Plan and rules: `press_2025_estimate_brief.md`.

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
for %m in (en_core_web_sm fr_core_news_sm es_core_news_sm de_core_news_sm) do .venv\Scripts\python -m spacy download %m
```

## Inputs (read-only, in `Input Data/`)

- `CRS.parquet`: OECD CRS bulk download, 1973-2025 (2025 partial). Amounts in USD millions.
- `PRESS 2026 data Dec 2026.xlsx`: PRESS 2026 project database, 2010-2024. Amounts in USD.
- `press_1973-2024_after_data_update.xlsx`: PRESS rows 1973-2024 with CRS columns and PARIS21
  classification fields. Amounts in USD millions.
- `press_method/`: PARIS21's keyword workbook and review removal list, copied from
  github.com/PARIS21-DATA/PRESS (commit and date in `press_method/SOURCE.md`).

## Pipeline (run from `Scripts/`, in order)

| Script | Does | Writes to `Output Data/` |
|---|---|---|
| `01_slim_crs.py` | DuckDB on disk: needed columns, 2010-2024 | `crs_slim_2010_2024.parquet` |
| `02_load_press.py` | Typed copy of the PRESS workbook | `press_2026_clean.parquet` |
| `03_join_press_crs.py` | One-to-one PRESS-to-CRS match, match rates, share check | `press_crs_joined.parquet`, `match_rate_by_*.csv`, `press_share_vs_crs.csv` |
| `04_method_checks.py` | Break checks over 2010-2024 | `method_checks_by_year.csv`, `press_purpose_share_by_year.csv` |
| `05_build_labels.py` | Labels, exclusions, keyword flag | `labels.parquet`, `history_keys.parquet` |
| `06_train_baseline.py [setup ...]` | Tune, fit and score the baseline (uses `features.py`) | `metrics/`, `predictions/` |
| `07_dollar_calibration.py` | Dollar-weighted recalibration, dollar and donor checks | `metrics/dollar_calibration.csv` |
| `08_load_press_long.py` | Typed copy of the long PRESS file (1973-2024) | `press_long_clean.parquet` |
| `09_press_rule.py` | Rebuild PRESS's rule step (title keywords/acronyms, 16062, blacklist, review list, final filters); ~15 min | `rule_titles.parquet`, `press_rule.parquet` |
| `10_validate_rule.py` | Rule vs PRESS labels and vs PARIS21's stored keyword hits | `metrics/rule_validation_by_year.csv`, `rule_title_disagreements.csv`, `rule_false_inclusions.csv` |
| `11_hybrid_check.py` | Rule + existing 06 model on non-rule rows (no retraining) | `metrics/hybrid_check.csv` |
| `12_leftover_model.py compare` / `backtest VARIANT 2018 2024` | Model for rows the rule does not flag; variant comparison and rolling one-year-ahead backtest (~2 min per fit, cached) | `predictions/leftover/`, `metrics/leftover_*.csv` |
| `13_review_risk.py` | What unreviewed new projects would add on release day (review list as known before each year) | `metrics/review_risk_by_year.csv` |
| `14_large_projects.py YEAR [--test] [--top N]` | Largest rows in the year's estimate (release-day rule + model), for a quick manual check; uses `review.py` | `large_projects_<YEAR>.csv` |

Every step appends to `Output Data/provenance_log.jsonl` (input hashes, row counts, USD totals).
`raw_row` in derived files is the row's position in the raw `CRS.parquet`; `press_row` is the Excel row.

## Release day (new CRS year)

Results are *estimated from CRS using the PRESS method*: an early, unofficial read of where the
next PRESS will go, not a PRESS figure. Run from `Scripts/`:

1. Save the new CRS bulk download under `Input Data/` with a new name. Never overwrite
   `CRS.parquet`; the training data and labels are tied to it.
2. Build:
   ```
   ..\.venv\Scripts\python release.py 2025 --crs "Input Data/<new file>.parquet"
   ```
   This takes about 5 minutes. It writes to `Output Data/release_2025/`:
   - `estimate_2025.csv`: central estimate and range, before review
   - `estimate_by_donor_2025.csv`
   - `large_projects_2025.csv`
3. Review `large_projects_2025.csv`:
   - Write `drop` in `review_decision` for projects that are clearly not data/statistics support.
     One `drop` removes every 2025 row with the same donor and title.
   - Check `acronym_only` rows first.
   - In the 2024 rehearsal, the top 50 rows held over 90% of what PARIS21 later removed.
   - A rerun of step 2 will not overwrite a reviewed list; it writes `large_projects_2025_new.csv`
     instead.
4. Apply the review:
   ```
   ..\.venv\Scripts\python release.py 2025 --apply-review
   ```
   This rewrites `estimate_2025.csv` with before/after-review figures and lists the dropped rows
   in `review_dropped_2025.csv`.

**How the estimate is built:**
- Estimate = rows the rebuilt rule flags + Σ p × disbursement on all other rows, using a model
  trained on 2010 to the previous year.
- Range = central / (1 + e) for the smallest and largest error e in the 2018-2024 backtest
  (−2.1% to +6.6%). It assumes the review has been done.
- Amounts are USD millions in the new file's constant prices, with current prices alongside.
- `estimate_<T>.csv` also compares the estimate with PARIS21's own forecast for the year, where
  one is recorded in `config.PRESS_FORECASTS`. For 2025 that is USD 1.34bn, from the PRESS 2026
  report. The file reports whether the forecast falls below, within or above the range. Two caveats:
  - The forecast's price base is not yet recorded.
  - PRESS totals include IMF rows that CRS-based estimates miss (USD 0-30m a year in 2023-2024).

**Rehearsal and dry run:**
- `release.py 2024 --test` rehearses on 2024 with PRESS for comparison. It uses only review-list
  entries seen before 2024. Output goes to `release_2024_test/`.
- `--dry-run` runs a year with incomplete data to check the code path.

## Forecasts beyond the estimate year (2026, later 2027)

After `release.py 2025 --apply-review`, run:
```
..\.venv\Scripts\python forecast.py 2025
```
This writes `forecast_2025.csv` and `forecast_components_2025.csv` to `Output Data/release_2025/`.
They extend the reviewed 2025 range to every later year that has an ODA path in
`config.ODA_GROWTH`. Results are labelled *projected from the CRS-based estimate using OECD ODA
paths*, not PRESS figures.

**Methods:**
- **A. Straight cut:** total × (1 + DAC ODA growth). The default is the OECD's June 2026 policy
  brief: −6.9% for 2026, and a provisional −1.6% for 2027, derived from its 2028 projection.
  The April 2026 figure of −5.8% for 2026 is shown alongside.
- **B. Elasticity by component** (the model from `Input Data/press_oda_elasticity_handoff.zip`):
  - elasticity 0.6 / 1.0 / 1.4
  - 40% of the response in the same year, the rest the next year, with a no-carry-over variant
  - the US, other DAC members and other multilaterals follow ODA
  - the World Bank follows the OECD's figures for DAC contributions to it: +6.4% in 2025, −6.3% in 2026
  - EU Institutions, non-DAC donors and private foundations are held flat
  - elasticity 1 is not the straight cut: about 48% of PRESS 2024 funding sits with the
    World Bank, foundations, EU and non-DAC donors, which do not follow DAC aid budgets, so even
    with elasticity 1 and no lag 2025 falls 9.7% rather than 23.3%

`forecast_base_components_2025.csv` sets each component's change from PRESS 2024 against the
OECD's 2025 ODA change. This shows how far the 2025 CRS data confirm an elasticity around 1.

**April 2027 update:** in `config.ODA_GROWTH[2026]`, add an `actual` scenario with the preliminary
2026 ODA changes and set `use="actual"`. Add a 2027 entry, if the OECD publishes a 2027
projection, to extend the forecast a year. Then rerun `forecast.py 2025`.

**Check:** `forecast.py 2024 --press-base` projects from PRESS 2024 and reproduces the handoff's
2025-2026 paths to within USD 0.3m.
