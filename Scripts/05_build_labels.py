"""Step 2a: label every CRS row 2010-2024 (in PRESS or not), apply exclusions, flag keywords.

Label y = 1 if the CRS row was matched to a PRESS row in step 03 (IMF rows are not in CRS and
are left out by design: PARIS21 adds them manually).

Exclusions (rows PRESS never counts in 2010-2024, checked in step 2 profiling):
  aid types H02-H06 (in-donor refugee costs and other in-donor expenditure), F01 (debt relief),
  B022, B05, and Private Sector Instruments (category 60).

Outputs: labels.parquet (raw_row, year, y, excluded, exclusion_reason, kw),
         history_keys.parquet (donor_code, crs_id, year, n, pos) and
         history_titles.parquet (donor_code, title_key, year, n, pos) for project-history features.
         title_key = lower-cased title (short description if no title), whitespace collapsed.
"""
import pandas as pd

from config import CRS_SLIM, JOINED, OUTPUT, duck
from provenance import log

STEP = "05_build_labels"
LABELS = OUTPUT / "labels.parquet"
HISTORY = OUTPUT / "history_keys.parquet"
HISTORY_TITLES = OUTPUT / "history_titles.parquet"
TITLE_KEY = "regexp_replace(lower(trim(coalesce(project_title, short_description))), '\\s+', ' ', 'g')"

EXCLUDE_AID_T = ["H02", "H03", "H04", "H05", "H06", "F01", "B022", "B05"]
EXCLUDE_CATEGORY = [60]

# Broad multilingual keyword net (EN/FR/ES); used only to stratify negative sampling, not as a rule.
KEYWORDS = (
    r"statist|estad[ií]st|census|recens|censo|survey|enqu[eê]te|encuesta|\bdata\b|donn[ée]es|datos|"
    r"database|base de|information system|syst[eè]me d.information|sistema de informa|monitor|suivi|"
    r"seguimiento|registr|geospatial|g[ée]ospatial|cartogra|mapping|indicator|indicateur|indicador|"
    r"hmis|dhis|crvs|civil registration|[ée]tat civil|evaluation|[ée]valuation|evaluaci[oó]n|gis\b"
)
TEXT = "lower(coalesce(project_title,'') || ' ' || coalesce(short_description,'') || ' ' || coalesce(long_description,''))"


def main():
    j = pd.read_parquet(JOINED, columns=["raw_row"])
    pos = j.dropna().astype("int64").drop_duplicates()
    con = duck()
    con.register("pos", pos)
    aid = ", ".join(f"'{a}'" for a in EXCLUDE_AID_T)
    cat = ", ".join(str(c) for c in EXCLUDE_CATEGORY)
    con.execute(f"""
        CREATE TEMP TABLE lab AS
        SELECT c.raw_row, c.year, c.donor_code, c.crs_id, {TITLE_KEY} AS title_key, c.usd_disbursement_defl AS disb,
               (p.raw_row IS NOT NULL) AS y,
               CASE WHEN c.aid_t IN ({aid}) THEN 'aid_t ' || c.aid_t
                    WHEN c.category IN ({cat}) THEN 'category ' || c.category::VARCHAR
               END AS exclusion_reason,
               regexp_matches({TEXT}, '{KEYWORDS}') AS kw
        FROM read_parquet('{CRS_SLIM.as_posix()}') c LEFT JOIN pos p USING (raw_row)""")
    con.execute("ALTER TABLE lab ADD COLUMN excluded BOOLEAN")
    con.execute("UPDATE lab SET excluded = exclusion_reason IS NOT NULL")

    s = con.execute("""SELECT exclusion_reason, count(*) n, sum(y::INT) pos, round(sum(disb), 1) usd_m
                       FROM lab GROUP BY 1 ORDER BY n DESC""").fetchdf()
    print(s.to_string(index=False))
    b = con.execute("SELECT count(*), sum(y::INT), sum(disb) FROM lab").fetchone()
    a = con.execute("SELECT count(*), sum(y::INT), sum(disb), sum(kw::INT), sum((kw AND y)::INT) FROM lab WHERE NOT excluded").fetchone()
    log(STEP, "exclusions", rule=f"aid_t in {EXCLUDE_AID_T} or category in {EXCLUDE_CATEGORY}",
        rows_before=b[0], rows_after=a[0], positives_before=b[1], positives_after=a[1],
        crs_usd_m_before=round(b[2], 1), crs_usd_m_after=round(a[2], 1))
    log(STEP, "keyword_flag", universe_rows=a[0], kw_rows=a[3], positives_with_kw=a[4],
        note="kw flag used only to stratify negative sampling")

    con.execute(f"""COPY (SELECT raw_row, year, y, excluded, exclusion_reason, kw FROM lab)
                    TO '{LABELS.as_posix()}' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT donor_code, crs_id, year, count(*) n, sum(y::INT) pos FROM lab
                          WHERE NOT excluded AND crs_id IS NOT NULL GROUP BY ALL)
                    TO '{HISTORY.as_posix()}' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT donor_code, title_key, year, count(*) n, sum(y::INT) pos FROM lab
                          WHERE NOT excluded AND length(title_key) >= 5 GROUP BY ALL)
                    TO '{HISTORY_TITLES.as_posix()}' (FORMAT parquet)""")
    log(STEP, "written", outputs=f"{LABELS.name}, {HISTORY.name}, {HISTORY_TITLES.name}")
    print(con.execute("""SELECT year, count(*) n, sum(y::INT) pos, sum(kw::INT) kw,
                                sum((kw AND NOT y)::INT) kw_neg FROM lab WHERE NOT excluded
                         GROUP BY 1 ORDER BY 1""").fetchdf().to_string(index=False))


if __name__ == "__main__":
    main()
