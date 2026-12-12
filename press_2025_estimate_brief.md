# Estimating 2025 financing for data and statistics from CRS, using the PRESS method

## Goal

Build a model, before the full 2025 CRS release later in December 2026, that learns which CRS projects PRESS counts as support to data and statistics, so that on release day I can run the 2025 CRS data through it and present an **estimate range** for 2025 financing for data and statistics.

The output must be presented as "estimated from CRS using the PRESS method", not as a PRESS figure, until PARIS21 publishes its own number.

## Context

- PRESS (PARIS21 Partner Report on Support to Statistics) identifies data and statistics projects within the OECD CRS. PRESS 2026 covers flows up to and including 2024 (USD 1.46 billion in 2024).
- I have PRESS project files for 2010 to 2024, which I understand to be a filter of CRS. **Confirm this in step 1** rather than assuming it.
- Full CRS project-level data for 2025 is released later in December 2026.

## Inputs

CRS parquet file of all projects from 1973 to 2014
PRESS 2026 database, which displays all ODA grant, loan, or other projects categorized as relevant to data and statistics
(to come) CRS 2025 full list of projects

## Data access on an 8 GB machine

- **Source of record:** the OECD's own CRS bulk download in folder. Can also be fetched with ONE's `oda-reader` package (`bulk_download_crs(save_to_path=...)`). The full file is a single parquet file of about 1.18 GB. Saved it to disk; never load it whole into pandas.
- **Query on disk with DuckDB** (or pyarrow with column and row-group filtering): select only the columns needed (IDs, year, donor, agency, recipient, purpose and sector codes, flow and finance type, markers, amounts, title, short and long description) and only 2010 onward, and write a slimmed parquet. Do the PRESS join in DuckDB as well.
- **Embeddings in batches:** compute text embeddings in chunks and write them to disk; for a first pass, embed only unique title plus description strings, which cuts the volume a lot.

## Provenance rules (non-negotiable)

- Every value in every output must be traceable to its source file, edition and year.
- Record source links, file names, download dates and any intermediary used.
- Keep a log of every filter, join and exclusion, with row counts and dollar totals before and after each step.
- Never overwrite raw input files. Work on copies; keep raw data read-only.

## Work plan

### 1. Join and label (do this first, and report before modelling)

- Work in Python using analytical packages.
- Join PRESS rows to CRS for 2010 to 2024 on CRS ID (fall back to donor code, project number, year and amount if needed).
- Report the match rate by year and by donor, in rows and in dollars.
- If more than a few percent of PRESS dollars don't match any CRS row, **stop and report**: PRESS is then not purely a CRS filter (it may include survey responses from non-CRS reporters or manual corrections), and the model can only reproduce the CRS-based part.
- Check whether PRESS ever counts only part of a project's amount. If so, store the share as a continuous label alongside the binary in/out label.
- Check whether the PRESS identification method changed during the series (sudden shifts in the share of a purpose code or donor). Flag any break years.

### 2. Features

- Text: project title, short description, long description. Use multilingual embeddings (descriptions are in English, French and Spanish), plus a simple TF-IDF baseline for comparison.
- Structured: purpose code (16062, statistical capacity building, is the obvious signal), sector, donor, agency, channel, flow type, finance type, gender and other policy markers, recipient.
- Exclude semi-aggregate and administrative rows, matching how PRESS treats them.

### 3. Model and validation

- Start with a strong, interpretable baseline (for example, logistic regression on TF-IDF plus structured features), then try a gradient-boosted model on embeddings plus structured features.
- **Temporal validation only**: train on 2010 to 2022, test on 2023 and on 2024. No random splits; multi-year projects leak between years.
- If step 1 found a method break, weight recent years more or train only on the years after it.
- Report for each test year:
  - precision, recall and F1 at the project level;
  - **dollar-weighted** error: predicted total vs. published PRESS total;
  - donor ranking vs. the published PRESS ranking (top 10).

### 4. From classification to a dollar estimate

- Annual estimate = sum over projects of (disbursement × predicted probability), or × predicted share where shares exist.
- Use disbursements in constant prices, matching the PRESS convention; record the price base.
- Derive the **range** from the 2023 and 2024 test errors (for example, apply the observed percentage errors, or bootstrap over projects), so the range reflects the model's real track record.

### 5. Large-project review

- Script that lists the largest 2025 projects (for example, top 50 by amount) with predicted probability, purpose code, donor and title, ready for a quick manual review.
- Large multilateral loans can move the total more than hundreds of small projects. Manual overrides must be logged with a reason and kept separate from the model output.

### 6. Release-day dry run

- Run the whole pipeline end to end on `CRS_2025_data.txt` (partial) to check the column mapping, cleaning and scoring work on 2025-format data.
- The output of the dry run is a test, not an estimate.

### 7. Release day

1. Load the full 2025 CRS.
2. Score it.
3. Review the large projects.
4. Produce the estimate with its range, plus a one-page note with the caveats below.

## Outputs

- A reproducible pipeline (scripts, not only notebooks) with a README.
- `validation_report.md`: match rates, method checks, 2023 and 2024 test results, donor ranking comparison.
- `estimate_2025.csv`: point estimate, range, price base, and breakdown by donor and by donor type.
- `large_projects_2025.csv`: the review list, with any overrides and reasons.
- A provenance log covering every input file, step and row count.

## Caveats to carry into any presentation

- The estimate reproduces only the CRS-based part of PRESS; non-CRS reporters and manual corrections are not captured.
- A few large projects dominate annual totals; one misclassified loan can move the figure substantially.
- Reporting practices, donors and description wording change over time, which degrades a model trained on earlier years.
- CRS data for a year is revised after first release.
- Label it "estimated from CRS using the PRESS method", never as a PRESS figure.

## Open questions to resolve with me

- Where are the PRESS files, and do they carry CRS IDs?
- Does PRESS include any non-CRS or manually adjusted flows?
- Should the estimate cover all recipients, or also be shown for IDA countries only?
- Which price base to use (constant 2024 USD to match PRESS 2026, or constant 2025 USD)?
