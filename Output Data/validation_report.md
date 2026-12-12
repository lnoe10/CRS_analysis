# Validation report (draft: steps 1-3)

Sources: `CRS.parquet` (OECD CRS bulk, sha256 `d24840a5…`), `PRESS 2026 data Dec 2026.xlsx`
(sha256 `62de944b…`). Full trail in `provenance_log.jsonl`. Run on 2026-12-11.

## 1. Is PRESS a filter of CRS?

Mostly, yes. Of 43,009 PRESS rows (USD 13,610.6m, 2010-2024, constant prices), 42,175 rows and
**USD 13,511.7m (99.27%)** match exactly one CRS row. 41,857 rows match on all of CRS ID, year,
recipient, title and deflated disbursement.

Unmatched: USD 98.9m (0.73%), almost all from two sources:

- **IMF, USD 84.5m** (805 of 812 rows). The IMF does not appear as a donor anywhere in this CRS
  file; PRESS uses IDs like `imf2023107`. This is a non-CRS input to PRESS.
- **Japan, USD 14.4m**: one 2017 row, Statistical Institute for Asia and the Pacific
  (`2017045351`). CRS has the same project under `2017065351` at USD 0.76m, so PRESS uses a
  different figure (a manual correction or another source).

By year, the unmatched share is under 1% except 2017 (1.85%), 2022 (2.56%) and 2023 (2.51%),
driven by the IMF rows. This is below the brief's "more than a few percent" stop threshold,
but it means the model can reproduce at best ~97.5-100% of the published total, depending on the year.
See `match_rate_by_year.csv` and `match_rate_by_donor.csv`.

## 2. Partial amounts

None found. For matched rows with a non-zero CRS disbursement, 35,676 of 35,685 have PRESS
amount = CRS amount within 0.5%; the other 9 rows (USD 4.6m) sit between 0.75 and 1.5 of the CRS amount.
A binary label is enough; no share label is needed. PRESS deflated amounts equal the current
CRS edition's deflated amounts (2024 price base), including for 2010-2023.

## 3. Method breaks

- **Purpose code 16062** (statistical capacity building): PRESS includes 99-100% of CRS 16062
  dollars every year, so this works as a rule rather than something to learn. But 16062 is only
  20-43% of PRESS dollars; the rest is spread over 100-145 other purpose codes.
- **Candidate break, 2018**: PRESS rows jump from 2,120 to 3,827 (+80%) and donors from 60 to 75;
  purpose codes covered rise from 120 to 130. From 2019 the 16062 share falls to about 22% and
  stays there. Still to check: how much of this comes from CRS itself growing (more reporters,
  e.g. private foundations), and how much from PRESS changing its selection.
- Shares of other codes drift (e.g. 22040 ICT rises from under 1% to 7-12% after 2019).

See `method_checks_by_year.csv` and `press_purpose_share_by_year.csv`.

# Step 2-3: baseline model (corrected run, 2026-12-11)

Scope: CRS 2010-2024 only (2025 rows in `CRS.parquet` are incomplete and left aside). IMF rows
are missing from CRS by design (PARIS21 adds them by hand), so "matched" totals exclude them.

**Correction.** Earlier results in this report (precision ~0.65, raw dollar sums ~3x too high,
calibrated 2023 error +23%) came from a scoring bug: coded fields (channel, all policy markers,
sector) were turned into text differently at training (`"1"`) and at chunked scoring (`"1.0"`),
so 19 of 32 coded columns were ignored when scoring test years, by an amount that varied with
row order between runs. Fixed in `features.py` (`Featurizer._cats`); all metrics below are from
the corrected run. Superseded metrics are kept in `metrics/superseded_dtype_bug/`.

## Universe and labels

- 4,330,081 CRS rows 2010-2024. Excluded 28,272 rows of types PRESS never counts (aid types
  H02-H06, F01, B022, B05, and private sector instruments): 0 PRESS rows lost. Universe: 4,301,809 rows.
- Label: 1 if the row matched a PRESS row in step 1 (42,175 rows).
- Administrative costs (G01) stay in: PRESS counts USD 272m of them over the period.

## Features and model

- Text: title, short and long description (deduplicated, first 600 characters), hashed word
  1-2 grams with accents stripped, TF-IDF weighted.
- Structured, one-hot: purpose, sector, donor, agency, channel, flow, finance and aid type,
  recipient, region, income group, all policy markers, amount band.
- Project history: whether the same donor + CRS ID appeared in earlier years and what share of
  those rows PRESS counted (labels only up to the last training year).
- Logistic regression trained on all positives plus a weighted sample of negatives (30% of
  keyword-hit negatives, 1.5% of the rest). C = 10 chosen on 2022 (validation AP 0.930;
  C = 30 gave 0.928), threshold 0.65.
- Rule after scoring: purpose code 16062 gets p = 1.

## Project-level results (threshold 0.65, all rows of the test year)

| Setup | Train | Test | Precision | Recall | F1 |
|---|---|---|---|---|---|
| A_brief | 2010-2022 | 2023 | 0.945 | 0.866 | 0.904 |
| A_brief | 2010-2022 | 2024 | 0.921 | 0.759 | 0.832 |
| B_ahead24 (one year ahead, as on release day) | 2010-2023 | 2024 | 0.936 | 0.810 | 0.868 |
| A_nohist (no history features) | 2010-2022 | 2023 / 2024 | 0.943 / 0.919 | 0.868 / 0.748 | 0.904 / 0.825 |
| A_2018on | 2018-2022 | 2023 / 2024 | 0.945 / 0.927 | 0.835 / 0.740 | 0.887 / 0.823 |
| A_title (+ donor/title history) | 2010-2022 | 2023 / 2024 | 0.958 / 0.930 | 0.881 / 0.770 | 0.918 / 0.842 |

- Training only on 2018 onward is slightly worse, so the 2018 shift doesn't justify dropping earlier years.
- History by CRS ID adds little. History by donor + title (`A_title`) adds about 1 point of F1 in both
  years; it is kept as a setup but not yet the default.
- Retraining one year later (B_ahead24 vs A_brief for 2024) gains 3.6 points of F1.

## Dollar results (USD m, constant 2024 prices)

| Test year | PRESS matched | PRESS published | Sum of p x disb | Threshold 0.65 | Dollar-calibrated |
|---|---|---|---|---|---|
| 2023 (A_brief) | 1,176.5 | 1,206.9 | 1,275.5 (+8.4%) | 1,091.8 (-7.2%) | 1,230.3 (+4.6%) |
| 2024 (B_ahead24) | 1,464.5 | 1,464.5 | 1,492.4 (+1.9%) | 1,313.6 (-10.3%) | 1,402.1 (-4.3%) |

Errors are against PRESS matched (published includes IMF, which CRS lacks). "Dollar-calibrated"
re-maps probabilities with isotonic regression fitted on the previous year's out-of-sample
predictions, weighted by disbursement (2022 -> 2023, 2023 -> 2024), as on release day. With the
bug fixed, the plain sum of p x disbursement is already close; calibration changes it by a few
points either way, and two test years can't show that it helps. Donor top 10 (calibrated): 9 of 10
shared in both years, Spearman 0.96 (2023) and 0.98 (2024).

## What is behind the 2023 error

Net +8.4% (sum of p x disb) hides gross errors in both directions: USD 252m estimated on rows
PRESS did not count, and USD 153m of PRESS rows under-counted. 2024 is similar (216m added,
188m missed), so the net error is small partly because the two cancel.

- **Gates Foundation, +60m**: Gates' 2023 CRS rows have no titles, only upper-case short
  descriptions, and PRESS's decisions on Gates projects vary at the margin. Example: "Data2X:
  Addressing Gender Data Gaps" is in PRESS in 2019, 2020 and 2024 but not 2023. AI-for-ultrasound
  projects are in PRESS in 2019-2022 and 2024, but the large 2023 ones are not.
- **WHO +22m, Fondation Botnar +13m**: projects about evidence, norms or digital health that
  PRESS did not count in 2023.
- **Germany -23m**: a USD 34m "global programme digital transformation" (ICT purpose code) that
  PRESS counted, which the model scores low.
- **PRESS is consistent year to year for repeat projects** (same donor and title, previous three
  years, from labels alone): titles PRESS always counted stayed in (2023: USD 698m in, 12m dropped;
  2024: 848m in, 17m dropped). Titles it never counted stayed out with few exceptions (2023: 55
  rows, USD 40m entered; 2024: 57 rows, 19m). The noise is in new projects and in marginal
  judgments on data-adjacent work.
- The 16062 rule is not exact: e.g. Germany's "Learning from Experience - Data for
  evidence-informed Policymaking" (16062) is not in PRESS 2023.
- **CRS 2023 reporting quirks**: Canada's row count doubled in 2023 (64k vs 33k in 2022 and
  19k in 2024), with long descriptions, raising the share of keyword-hit rows to 11% (7-8% in other
  years). This added little to the dollar error (Canada rows are small).

## Known issues

- Some CRS text has broken accents (e.g. `Contrat de v�rsement`), probably a source encoding issue;
  French and Spanish text features are affected.
- Short descriptions that repeat the title in upper case are not deduplicated (case-sensitive check).
- 2022 was used both to tune C and the threshold (on a sample) and to calibrate 2023 dollars.
- Only two test years: not yet enough to set the estimate range (step 4).

# Long PRESS file 1973-2024 (checked 2026-12-11)

Input: `press_1973-2024_after_data_update.xlsx` (sha256 `8b8ea9a6…`), 58,065 rows, CRS columns
(amounts in USD millions) plus PARIS21 classification fields (`stat_keywords`, `stat_acronyms`,
`text_mining_description`, `probability_is_statistics`, `donor_type`, ...). Loaded by `08_load_press_long.py`.

- **2010-2024 matches the PRESS 2026 labels used here**: 42,117 of 42,175 labelled CRS rows appear
  with identical year, CRS ID, donor, recipient, purpose, amount and title. Yearly totals equal the
  CRS-matched PRESS totals (e.g. 2023 USD 1,176.5m). The file has no IMF rows. It includes the
  Japan SIAP 2017 row at USD 14.5m.
- `probability_is_statistics` is about 1 on every row (only positives are in the file), so it
  can't be used to separate negatives.
- Pre-2010: every row's CRS ID exists in CRS. PRESS rows per year: about 500-1,000 in 2000-2005,
  then 2,189-2,407 in 2006-2009. CRS text and disbursement coverage are comparable to 2010 from 2006
  (76-86% of rows with long descriptions) but not before (under 50%; under 5% before 1998).
- `stat_keywords`: 280 distinct lemmatised keywords (EN/FR/ES). 60% of 2010-2024 PRESS rows have a
  keyword or acronym match; of the 16,947 without, 9,400 are purpose 16062.

# PRESS methodology (from github.com/PARIS21-DATA/PRESS, read 2026-12-11)

Source: `docs/03_identifying_stat_projects.md` and notebooks `A_title_pattern_matching`,
`B_colab_predict_with_finetuned_model` and `D_create_press` in the PARIS21 repository (main branch,
last pushed 2026-12-10). Nothing from the repository was run.

1. **Rule (pre-identification):** purpose code 16062, OR a statistical keyword in the project
   *title* (normalised, spaCy-lemmatised, stopwords removed; 116 keyword groups in EN/FR/ES/DE), OR a
   statistical acronym in the normalised title (15 groups, e.g. DHS, CRVS, NSDS, PARIS21). Not counted:
   titles matching the blacklist (landmine, small arms, demining, explosive), purpose codes 15250 and
   93010, and Italian titles flagged only by "ai".
2. **Model:** XLM-RoBERTa-large fine-tuned on the rule positives plus "reliable negatives", using
   "short description: long description". Rows not caught by the rule enter PRESS if probability
   >= 0.999409 (set by manual inspection of the 0.99-1 range). The checkpoint is on PARIS21's
   Google Drive and is not published.
3. **Final filters:** remove 185 descriptions listed after manual review of top-funding projects
   (95th percentile and up) plus a few hard-coded cases; keep finance types 110, 421, 520 only;
   drop private sector instruments (flow 60, category 60).
4. **Applied retroactively to all years** ("to ensure comparability over time"), so the
   2006-2009 rows in the long file come from the same pipeline as 2010 onward.

Share of PRESS dollars by route (long file):

| Years | 16062 | Title keyword/acronym | Model only |
|---|---|---|---|
| 2006-2009 | 46% | 44% | 10% |
| 2010-2017 | 30% | 50% | 20% |
| 2018-2024 | 23% | 59% | 18% |

Implications:
- About 80% of PRESS dollars come from deterministic rules that can be rebuilt from the published
  keyword lists, blacklist and review list. Our model only needs to imitate the XLM step for the rest.
- Year-to-year "inconsistency" on borderline projects (e.g. Data2X in 2023) is the XLM model
  crossing a 0.9994 threshold on slightly different description text, not shifting human judgment.
- All 2010-2024 PRESS rows have finance type 110, 421 or 520 (25,330 other CRS rows, no
  positives), so that filter can be added to our exclusions.

# Rebuilt PRESS rule step (09-10, run 2026-12-11)

`09_press_rule.py` re-implements PARIS21's title matching (notebook A), the rule and manual
corrections (notebook C) and the final filters (notebook D) on all 4.33m CRS rows 2010-2024, using
their keyword workbook and review list (repo commit ca32fbf, copies in `Input Data/press_method/`).
It does not use PRESS labels. `10_validate_rule.py` then checks it against them.

**Differences from PARIS21's code:**
- **Language detection:**
  - Lingua replaces fastText (no fastText build for Python 3.14).
  - A non-English guess below 0.5 confidence falls back to English.
  - Agreement with PARIS21's stored title languages on PRESS titles is 94.8%.
- **Everything else follows their code:** spaCy small models, normalisation, substring matching,
  the German keyword handling, de-accented keyword variants, the acronym logic and the "ai"/"ia"
  corrections.

**Title level:** on the 11,263 distinct PRESS titles 2010-2024, our keyword/acronym hit agrees with
PARIS21's stored `stat_keywords`/`stat_acronyms` on 99.56%:
- 48 titles hit for PARIS21 but not for us. They are mostly abbreviated upper-case French titles,
  e.g. "STAT. TRAIT. EAU", "ENQUETE DE PERCEPTION", which Lingua cannot place as French.
- 1 title hits for us but not for PARIS21.
- These titles carry USD 36m of PRESS money over 15 years (0.3%).

**Row level (USD m, constant 2024 prices; PRESS = CRS-matched PRESS):**

| Year | PRESS | Rule finds, in PRESS | Rule finds, not in PRESS | PRESS, rule misses | Rule share of PRESS |
|---|---|---|---|---|---|
| 2010 | 675.1 | 605.4 | 0.5 | 69.7 | 89.7% |
| 2015 | 751.4 | 572.5 | 1.1 | 178.8 | 76.2% |
| 2017 | 767.8 | 500.7 | 1.7 | 267.1 | 65.2% |
| 2020 | 1,023.9 | 805.0 | 2.5 | 219.0 | 78.6% |
| 2022 | 1,082.8 | 921.0 | 2.1 | 161.7 | 85.1% |
| 2023 | 1,176.5 | 909.5 | 1.7 | 267.0 | 77.3% |
| 2024 | 1,464.5 | 1,260.7 | 0.9 | 203.8 | 86.1% |
| 2010-2024 | 13,511.4 | 10,922.6 | 24.6 | 2,588.8 | 80.8% |

All years are in `metrics/rule_validation_by_year.csv`.

**Every PRESS row the rule flags passes all its filters.** Of the 42,175 PRESS rows, 34,350 are
reproduced exactly. The other 7,825 (USD 2,589m) have no 16062, keyword or acronym. They came in
through PARIS21's XLM model, or in a few cases through the language difference above.

**Wrongly included rows: USD 24.6m over 15 years (93 rows, under 0.5% of PRESS in any year).**
The largest are:
- Belgium's "Digitalisation et utilisation des données (Health Data)"
- Netherlands' "Akvo: Data to Decision"
- a few 16062 rows that PRESS dropped, e.g. Germany 2023 "Learning from Experience"

Details are in `rule_false_inclusions.csv`.

**What the rule drops (2010-2024):**

| Step | Rows | USD m |
|---|---|---|
| Blacklist | 212 | 125.2 |
| "ai"/"ia" corrections | 78 | 40.7 |
| Finance type / flow filter | 31 | 23.3 |
| Review removal list | 362 | 534.1 |

The review list matters: without it the rule would overshoot by about USD 0.5bn over 15 years.

**Implications for the estimate:**
- About 81% of PRESS dollars (77-90% a year) can be reproduced almost exactly (+0.1-0.5%) with no
  model.
- The model only has to imitate the XLM step on rows the rule does not flag. That is USD 204-267m
  in 2023-2024, against model errors of USD 150-250m a year on the full universe today.
- For 2025, new projects that need manual review (the 95th-percentile funding check) will not be on
  PARIS21's removal list yet. Large rule hits in 2025 should be listed for review in
  `large_projects_2025.csv`.

# Rule + existing model, no retraining (11, run 2026-12-11)

`11_hybrid_check.py` counts the rows the rule flags in full. It uses the existing baseline model
(06) only on the rows the rule does not flag. Calibration pairs are the same as in 07, refitted on
non-rule rows only.

**Totals vs CRS-matched PRESS (USD m):**

| | 2023 | 2024 |
|---|---|---|
| PRESS | 1,176.5 | 1,464.5 |
| Rule rows | 911.2 | 1,261.6 |
| PRESS rows the rule misses (765 / 693 rows) | 267.0 | 203.8 |
| Rule + model, threshold 0.65 | 1,160.8 (−1.3%) | 1,458.1 (−0.4%) |
| Rule + model, calibrated | 1,150.1 (−2.2%) | 1,472.5 (+0.5%) |
| Rule + model, raw Σp·disb | 1,346.8 (+14.5%) | 1,615.3 (+10.3%) |
| Model only, calibrated (07) | +4.6% | −4.3% |
| Model only, threshold (07) | −7.2% | −10.3% |

**The model on non-rule rows only:**

| | 2023 | 2024 |
|---|---|---|
| Average precision | 0.765 | 0.58 |
| Precision at 0.65 | 0.73 | 0.65 |
| Recall at 0.65 | 0.71 | 0.50 |
| Wrongly added at 0.65 | USD 68m | USD 61m |
| Missed at 0.65 | USD 85m | USD 69m |
| Calibrated error on this slice | −10.5% | +3.5% |

**Reading:**
- Rule + model is within about 2% of PRESS in both years, compared with about ±5% for the model
  alone.
- Part of that comes from smaller errors on the rule rows. Part comes from wrongly added and missed
  dollars on non-rule rows (USD 60-85m each way) roughly cancelling out. With two test years, we
  cannot tell how reliably they will keep cancelling.
- Raw Σp·disb is not usable on its own. The model's probabilities were learnt with the easy rule
  rows mixed in, so on harder rows they are far too high (+63-74%). Calibration or a threshold is
  required.

# Model for rows the rule does not flag, and rolling backtest (12, run 2026-12-11)

**Set-up:**
- The estimate for year T is the USD the rule flags plus a model estimate on all other rows.
- Every number is one year ahead, as on release day: the model is trained on 2010..T-1 and scores
  year T.
- The threshold (max F1) and isotonic calibration are fitted on the previous fold's scores of year
  T-1.
- C = 10 comes from the 06 tuning on 2022, so the 2018-2021 folds share that one hyperparameter
  with later data. Nothing else is tuned on year T or later.

**Variant comparison, 2023 and 2024** (`metrics/leftover_compare.csv`):

| Variant | Avg precision 2023 / 2024 | Total error, raw Σp·disb | Total error, threshold | Total error, calibrated |
|---|---|---|---|---|
| base: trained on all rows (= 06) | 0.763 / 0.566 | +14.2% / +10.0% | −2.7% / −0.9% | −1.7% / +0.9% |
| all rows + "rule flags it" feature | 0.760 / 0.637 | +0.1% / +1.5% | −0.2% / +0.8% | −3.0% / +1.8% |
| nonrule: trained on non-rule rows only | 0.780 / 0.677 | −0.7% / +1.5% | −0.9% / +1.3% | −3.6% / +3.7% |
| nonrule, 2,000 characters of text | 0.766 / 0.679 | −0.7% / +1.6% | +0.8% / +2.8% | −3.3% / +3.7% |

Training on non-rule rows gives the best ranking, and its raw probabilities add up correctly.
Longer text adds little and doubles the fit time. "nonrule" was taken forward.

**Rolling backtest 2018-2024, error of the total vs CRS-matched PRESS**
(`metrics/leftover_backtest_*.csv`):

| Year | PRESS USD m | Rule USD m | Leftover USD m | nonrule raw | nonrule calibrated | nonrule threshold | base calibrated | base raw |
|---|---|---|---|---|---|---|---|---|
| 2018 | 981.5 | 824.1 | 162.4 | −1.8% | +2.3% | −4.2% | −1.7% | +4.5% |
| 2019 | 1,065.1 | 813.3 | 255.3 | −2.1% | +4.0% | −2.9% | +11.4% | +15.8% |
| 2020 | 1,023.9 | 807.4 | 219.0 | −0.4% | +3.7% | +23.7% | +2.6% | +15.1% |
| 2021 | 1,089.5 | 918.8 | 173.1 | +6.6% | +6.8% | +5.7% | +8.5% | +22.4% |
| 2022 | 1,082.8 | 923.2 | 161.7 | +4.7% | −0.5% | +0.7% | −1.5% | +17.4% |
| 2023 | 1,176.5 | 911.2 | 267.0 | −0.7% | −3.6% | −0.9% | −1.7% | +14.2% |
| 2024 | 1,464.5 | 1,261.6 | 203.8 | +1.5% | +3.7% | +1.3% | +0.9% | +10.0% |
| Mean abs. error | | | | **2.5%** | 3.5% | 5.6% | 4.0% | 14.2% |
| Largest abs. error | | | | **6.6%** | 6.8% | 23.7% | 11.4% | 22.4% |

**Reading:**
- Rule + nonrule model with the raw expected value (Σp·disb) is the most accurate and simplest
  estimator. Its errors run from −2.1% to +6.6%, mean +1.1%, so slightly high on average.
- It needs no calibration step. Calibration adds error, and the threshold is unstable: in 2020 the
  2019-fitted threshold fell to 0.05 and overshot by 24%.
- On the leftover slice alone the error is large (−14% to +40%). The total stays close because the
  slice is only 15-25% of PRESS.
- Project-level accuracy on that slice is modest, with gross wrongly added and missed amounts of
  USD 20-130m each way. The total is reliable; the individual leftover projects are not.
- Before 2021 the model ranks leftover rows much less well (average precision 0.38-0.40, against
  0.68-0.78 after). This is consistent with the 2018 method break and fewer comparable training years.
- Donor top 10: the estimate keeps 8-10 of PRESS's top-10 donors every year (Spearman 0.90-0.98).

**Caveat for 2025:**
- The backtest checks the rule with PARIS21's current review list. That list was compiled with
  every year in view, so the backtest's near-zero rule error is optimistic.
- In 2025, large new projects that PARIS21 would drop on review are not on the list yet. That risk
  must be added to the range: the review list removes about USD 36m a year on average, about 3% of
  the total.

# Release-day risk from unreviewed projects (13-14, run 2026-12-11)

**The problem:**
- PARIS21's review list removes rule hits that turned out not to be statistics. On release day,
  only entries for projects seen before can be known.
- `review.py` dates each list entry by the first year it matches a CRS rule candidate (2010
  onward). The list itself is undated, so this is an approximation.
- `13_review_risk.py` then counts what the rule would add in each year if entries first seen that
  year were unknown.

**Rows removed on review that are new in their year** (`metrics/review_risk_by_year.csv`):

| Year | New-in-year removals, USD m | % of PRESS | Backtest error | Release-day error |
|---|---|---|---|---|
| 2018 | 4.0 | 0.4 | −1.8% | −1.4% |
| 2019 | 1.7 | 0.2 | −2.1% | −1.9% |
| 2020 | 0.0 | 0.0 | −0.4% | −0.4% |
| 2021 | 4.5 | 0.4 | +6.6% | +7.0% |
| 2022 | 8.5 | 0.8 | +4.7% | +5.5% |
| 2023 | 20.6 | 1.8 | −0.7% | +1.0% |
| 2024 | 326.1 | 22.3 | +1.5% | **+23.6%** |

In 2011-2017 it was USD 0-33m a year.

**What drives 2024:** one project. IDA's "Cote d'Ivoire Investment for Growth DPF3/PBG/D4D", a
budget-support loan, is caught only by the acronym "D4D". It is 16 rows and USD 298.5m. Next come
26 Gates Foundation AI-in-health/science projects (USD 21.6m), caught by "AI".
- Of the USD 326m, USD 321m came in through an acronym hit alone.
- The risk is lumpy: usually under 2% of PRESS, but one large false hit can add 20%.

**The review list as a fix** (`14_large_projects.py 2024 --test`, 2024 treated as the release year):
- The list of the 200 rows with the largest expected USD covers 66% of the estimate.
- The release-day estimate is USD 1,809m (+23.5% vs PRESS). The top 25 rows contain 76.5% of
  the money PARIS21 later removed; the top 50 contain 91.5%.
- Every row in the top 50 that is not in PRESS is the Côte d'Ivoire loan, flagged
  `acronym_only`, with no earlier history.
- Dropping that one title brings the estimate to about USD 1,511m (+3.2%). Dropping everything
  PARIS21 removed gives USD 1,483m (+1.3%).

**For 2025:**
- The quick manual check on `large_projects_2025.csv` is essential, not optional. Reviewing
  about the top 50 rows, by title (one title can span many rows), with `acronym_only` rows looked
  at first, caught over 90% of this risk in 2024.
- After review, the backtest range applies: rule + nonrule model raw estimate, errors −2.1% to
  +6.6% in 2018-2024, plus up to about 2% from smaller unreviewed hits below the top 50.
- Without review, a single outlier can push the estimate 20% too high.

# Release-day run (release.py, built and rehearsed 2026-12-11)

`release.py` runs the whole estimate for a new CRS year in one command, about 5 minutes. A second
command applies the manual review (see README, "Release day").
- It slims the year from the new file, applies the rebuilt rule (09) and the 05 exclusions,
  trains the nonrule model on 2010 to the previous year (12), and scores the other rows.
- It writes the estimate, the donor breakdown and the large-projects list.
- The model uses a fixed seed (`random_state=0`), so reruns are identical.

**2024 rehearsal** (`release_2024_test/`): only review-list entries seen before 2024; model
trained on 2010-2023; one manual decision marking the Côte d'Ivoire D4D loan "drop".

| | USD m | vs PRESS (1,464.5) |
|---|---|---|
| Before review | 1,808.8 | +23.5% |
| After dropping 1 title (16 rows, USD 298.5m) | **1,510.3** | **+3.1%** |
| Range after review (backtest 2018-2023 errors) | 1,416.8 - 1,542.7 | PRESS inside |

**Checks:**
- The refactored rule gives the same `rule_pre` and route as 09 on all 370,248 rows of 2024.
- Model scores agree with the 12 backtest fold (correlation 0.9995). The small difference was the
  solver's random shuffling, now fixed with a seed.
- A rerun did not overwrite the reviewed `large_projects_2024.csv`. It wrote
  `large_projects_2024_new.csv` instead.

**2025 dry run** on the partial 2025 rows of `CRS.parquet` (12,448 rows, `release_2025_dryrun/`):
- It runs end to end, with the model trained on 2010-2024.
- The totals mean nothing, because the data are incomplete. The file's price base is 2024
  (constant/current = 0.958 for 2025).
- Fix found on the way: training on 2010-2024 ran out of DuckDB memory with two threads, and
  only 1.8 GB of RAM was free. Training fetches now use one thread (`features.fetch`, ~7 s), and
  the rule join reads only flagged rows.

**A grey zone to watch at review:**
- 100 of the 200 rows in the dry-run list are acronym-only hits, almost all Gates Foundation
  projects caught by "AI" (86) or "DHS" (11). Gates reports early, so it dominates partial-year
  data.
- "AI" rule hits rose to 148 rows in 2024. PARIS21 kept most of them but removed 26 Gates
  AI-in-health/science projects (USD 21.6m).
- Decisions on AI-for-health or AI-for-science projects are judgment calls. By contrast, DHS
  support ("Emergency Support to Stabilize the DHS Program") is clearly statistics.

**Benchmark for 2025:**
- PARIS21's own forecast in the PRESS 2026 report is USD 1.34bn for 2025. The figure was given
  by the user; the price base is not yet recorded.
- `release.py` reports the estimate's difference from it and whether it falls below, within or
  above the range. This shows how far the 2025 CRS data confirm or dispute the forecast.
- Like for like, PRESS includes IMF rows that our estimate cannot see. These were USD 30.4m in
  2023 and 0 in 2024 (published minus CRS-matched).

# Forecasts beyond the estimate year (forecast.py, built 2026-12-11)

**ODA paths, checked against OECD pages on 2026-12-11** (open item 1 of the elasticity handoff):

| Figure | Value | Source |
|---|---|---|
| DAC ODA 2025 | USD 174.3bn, −23.1% (largest drop on record) | OECD data explainer, 9 Apr 2026, updated 23 Jun 2026 |
| US ODA 2025 | −56.9% | same |
| Bilateral / multilateral ODA 2025 | −26.4% / −12.7% | same |
| UN core contributions 2025 | −27%; contributions to the World Bank and regional banks rose | same |
| DAC ODA 2024 | −6.1% | same |
| Projection 2026 | **−5.8%**, "not yet accounting for" the Middle East crisis | same |
| Net ODA 2025 / projection 2026 | −23.3% / **−6.9%** | OECD Policy Brief, ODA projections for 2026, 19 Jun 2026 |

So the handoff's unverified ODA inputs are confirmed.

**Default ODA path** (the user's choice, 2026-12-11): the June 2026 policy brief, read in full at
https://www.oecd.org/en/publications/2026/06/oda-projections-for-2026-and-the-near-term_10979bc6/full-report.html.
The brief measures net ODA on a cash basis in constant 2024 USD.

| Year | Figure | Value |
|---|---|---|
| 2025 | Net ODA | −23.3% |
| 2025 | Other DAC | −6.1%, derived from the total less the US |
| 2026 | Net ODA (US and other DAC) | −6.9% |
| 2026 | Multilateral ODA | −3.4% |
| 2026 | By institution | UN −4.8%, World Bank −6.3%, regional banks −5% |
| 2027 | Net ODA | −1.6% a year (provisional) |

- **Other multilaterals in 2026:** −4.9%, the mean of the UN and regional-bank figures.
- **2027:** derived from the OECD's projection that 2028 will be 9.9% below 2025. The OECD warns
  this flatter trend may understate the cuts.

The April 2026 figures (−23.1% / −5.8%) are kept as an alternative scenario.

**World Bank component:** the brief projects DAC contributions to the World Bank down 6.3% in
2026, after core support up 6.4% in 2025. At the user's request (2026-12-11) both figures replace
the handoff's flat assumption. The World Bank stays flat in 2027.

**Why elasticity 1 is not the straight cut** (decomposition with the World Bank flat in 2025, before
the +6.4% was applied; with it, 2025 is 1,323, −9.7%). The elasticity is applied component by component,
each component against its own ODA envelope. It is not applied to the DAC total. Projected from
PRESS 2024 (USD 1,464.5m) with elasticity 1 and no lag, 2025 is 1,297 (−11.4%), against 1,123
(−23.3%) for the straight cut. The USD 174m gap splits as follows:

| Source of the gap | USD m | Why |
|---|---|---|
| Components held flat in 2025 | 163.5 | World Bank 398, foundations 242, EU 59, non-DAC 2: 47.9% of PRESS 2024 |
| Mix within the components that follow ODA | 10.5 | Together they fall 21.9% vs the 23.3% total; the US is 13.8% of PRESS but about 30% of ODA, so its −56.9% weighs less, offset partly by multilaterals at −12.7% |

The headline λ = 0.4 lag cuts the 2025 fall further, to −6.3% (1,373), by moving 60% of each
year's response into the next year.

**Check of the implementation:** projected from CRS-matched PRESS 2024 (USD 1,464.5m),
`forecast.py` reproduces the handoff's paths:
- 2025: 1,406.5 / 1,372.9 / 1,342.8 for elasticity 0.6 / 1.0 / 1.4 (handoff 1,406.3 / 1,372.7 /
  1,342.6)
- 2026 with −6.9% for all: 1,334.9 / 1,271.7 / 1,221.4 (handoff 1,334.6 / 1,271.5 / 1,221.2)
- With the June default path (including the World Bank +6.4% in 2025 and −6.3% in 2026), the
  central (elasticity 1, λ = 0.4) projection from PRESS 2024 is 1,383 in 2025, 1,288 in 2026 and
  1,247 in 2027. The range for elasticity 0.6–1.4 in 2027 is 1,191–1,318. The straight cut gives 1,123 / 1,046
  / 1,029. (The reproduction check above used the handoff's own inputs, with the World Bank flat.)

**What the 2025 estimate will test:**

| Path to 2025 | USD m (2024 prices) | vs 2024 |
|---|---|---|
| Straight −23.3% cut (June default) | 1,123 | −23.3% |
| Elasticity by component, 0.6 / 1.0 / 1.4 (June default) | 1,357-1,412 | −4% to −7% |
| PARIS21's own forecast (PRESS 2026) | 1,340 | −8.5% |

These differ mainly in whether the World Bank (USD 398m) and private foundations (USD 242m)
follow DAC ODA. The CRS estimate, compared component by component in
`forecast_base_components_2025.csv`, will show which picture the data support. Note that the
headline elasticity model (λ = 0.4) carries 60% of the 2025 US cut into 2026. If the 2025 data
show US statistics funding has already fallen in full, the no-carry-over variant (λ = 1) is the
better guide.
