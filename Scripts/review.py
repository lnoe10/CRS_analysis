"""PARIS21 review removal list, "as known on release day".

09 applies PARIS21's current removal list (185 descriptions) to every year. On release day for
year T, only entries for projects already seen before T can be known. An entry's first year is
the earliest year in which it matches a rule candidate row (CRS 2010 onward; entries first
matched in 2010 may be older). The list itself is not dated, so this is an approximation.

rule_asof(cands, T) = 09's rule_final, but removing only list entries first seen before T.
"""
import re

import pandas as pd

from config import CRS_SLIM, INPUT, OUTPUT

RM_FILE = INPUT / "press_method" / "text_descriptions_to_remove_after_review.xlsx"


def entries():
    return pd.read_excel(RM_FILE)["text_mining_description"].dropna().astype(str).str.strip().drop_duplicates().tolist()


def candidates(con):
    """Rule candidate rows (09 rule_pre) with the inputs of 09's final filters and list matches."""
    c = con.execute(f"""
        SELECT r.raw_row, r.year, r.rule_route, r.rule_final, r.stat_keywords, r.stat_acronyms, l.y, l.excluded,
               c.donor_code, c.donor_name, c.agency_name, c.recipient_name, c.crs_id, c.project_title,
               c.short_description, c.long_description, c.purpose_code, c.purpose_name, c.finance_t,
               c.flow_code, c.category, coalesce(c.usd_disbursement_defl, 0) AS disb,
               c.usd_commitment_defl AS comm,
               regexp_replace(lower(trim(coalesce(c.project_title, c.short_description))), '\\s+', ' ', 'g') AS title_key,
               coalesce(c.short_description, 'nan') || ': ' || coalesce(nullif(c.long_description, ''), 'N/A') AS tmd
        FROM read_parquet('{(OUTPUT / 'press_rule.parquet').as_posix()}') r
        JOIN read_parquet('{(OUTPUT / 'labels.parquet').as_posix()}') l USING (raw_row)
        JOIN read_parquet('{CRS_SLIM.as_posix()}') c USING (raw_row)
        WHERE r.rule_pre""").fetchdf()
    nat_acc = (c.project_title.str.lower().str.contains("national accountability", na=False)
               & c.stat_keywords.map(lambda k: hasattr(k, "__iter__") and not isinstance(k, str) and "national account" in list(k)))
    c["other_ok"] = (c.finance_t.isin([110, 421, 520]) & (c.flow_code != 60) & (c.category != 60)
                     & ~c.tmd.str.startswith("CAMP EXPENSES") & ~nat_acc)
    ents = entries()
    hits = [[] for _ in range(len(c))]
    for i, e in enumerate(ents):
        for j in c.index[c.tmd.str.contains(re.escape(e), case=False, regex=True)]:
            hits[j].append(i)
    c["entries"] = hits
    c["on_list"] = c.entries.map(len) > 0
    # consistency with 09
    assert (c.rule_final == (c.other_ok & ~c.on_list)).all(), "review.candidates disagrees with 09 rule_final"
    first = {}
    for yr, es in zip(c.year, c.entries):
        for e in es:
            first[e] = min(first.get(e, 9999), yr)
    c["first_seen"] = c.entries.map(lambda es: min((first[e] for e in es), default=None))
    c.attrs["entry_first_year"] = {ents[i]: y for i, y in first.items()}
    return c


def entries_known_before(con, year):
    """List entries whose first match is before `year` (for a release-day rehearsal on a past year)."""
    first = candidates(con).attrs["entry_first_year"]
    return [e for e, y in first.items() if y < year]


def rule_asof(c, year):
    """Rule for `year` as it would run on release day: list entries first seen before `year` only."""
    known = c.first_seen.notna() & (c.first_seen < year)  # some matching entry already seen
    return c.other_ok & ~known
