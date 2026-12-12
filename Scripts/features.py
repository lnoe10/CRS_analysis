"""Feature building shared by training and scoring.

Rows are pulled from the slim CRS file with DuckDB, joined to labels.parquet, and turned into
  - text: title | short description | long description (deduplicated, first TEXT_CHARS chars),
    hashed word 1-2 grams (accents stripped, so EN/FR/ES share stems where spelling allows) + TF-IDF;
  - structured: one-hot purpose, sector, donor, agency, channel, flow, finance and aid type,
    recipient, region, income group, policy markers, amount band;
  - project history (optional), using labels only up to `label_cutoff`:
      by donor + CRS ID (all earlier years): seen before? share of earlier rows PRESS counted;
      by donor + title (previous 3 years; short description if no title): same two measures.
      Many donors issue a new CRS ID each year, so the title key catches repeat projects the
      CRS ID misses (e.g. projects PRESS has repeatedly declined). Off by default: in testing it
      improved 2022 but worsened 2023 and 2024 (see validation_report.md).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.preprocessing import OneHotEncoder

from config import CRS_SLIM, OUTPUT

LABELS = OUTPUT / "labels.parquet"
HISTORY = OUTPUT / "history_keys.parquet"
HISTORY_TITLES = OUTPUT / "history_titles.parquet"
TEXT_CHARS = 600

CAT_COLS = [
    "purpose_code", "sector_code", "donor_code", "agency", "channel_code", "parent_channel_code",
    "flow_code", "finance_t", "aid_t", "bi_multi", "category", "recipient_code", "region_name",
    "incomegroup_name", "gender", "environment", "dig", "trade", "rmnch", "drr", "nutrition",
    "disability", "ftc", "pba", "investment_project", "biodiversity", "climate_mitigation",
    "climate_adaptation", "desertification", "amount_band", "hist_state", "title_state",
]
HISTORY_COLS = ["hist_state", "title_state"]

def select_sql(text_chars=TEXT_CHARS):
    return f"""
    c.raw_row, c.year, l.y, c.donor_code, c.donor_name, c.crs_id, c.purpose_code,
    regexp_replace(lower(trim(coalesce(c.project_title, c.short_description))), '\\s+', ' ', 'g') AS title_key,
    c.usd_disbursement_defl AS disb, c.usd_commitment_defl AS comm,
    left(concat_ws(' | ', c.project_title,
                   nullif(c.short_description, c.project_title),
                   nullif(nullif(c.long_description, c.short_description), c.project_title)),
         {text_chars}) AS text,
    c.sector_code, c.donor_code::VARCHAR || '_' || c.agency_code::VARCHAR AS agency,
    c.channel_code, c.parent_channel_code, c.flow_code, c.finance_t, c.aid_t, c.bi_multi, c.category,
    c.recipient_code, c.region_name, c.incomegroup_name, c.gender, c.environment, c.dig, c.trade,
    c.rmnch, c.drr, c.nutrition, c.disability, c.ftc, c.pba, c.investment_project, c.biodiversity,
    c.climate_mitigation, c.climate_adaptation, c.desertification,
    CASE WHEN coalesce(c.usd_disbursement_defl, 0) <= 0 THEN 'none'
         ELSE least(greatest(floor(log10(c.usd_disbursement_defl * 1e6)), 3), 8)::INT::VARCHAR END AS amount_band
"""


SELECT = select_sql()
RULE = OUTPUT / "press_rule.parquet"


def rows_query(where, label_cutoff, sample=None, with_rule=False, text_chars=TEXT_CHARS,
               slim=CRS_SLIM, labels=LABELS, rule=RULE):
    """SQL for universe rows matching `where`, with history computed from labels <= label_cutoff.

    sample: optional (pos_rate, kw_neg_rate, other_neg_rate) for deterministic stratified
    sampling by hash(raw_row); adds a `w` column = 1 / sampling rate.
    with_rule: join the rebuilt PRESS rule (09); adds `rule` (bool), and `where` may use r.rule_final.
    slim / labels / rule: input files (defaults: the 2010-2024 pipeline; release.py passes a new year's).
    History always comes from the 2010-2024 labels (history_keys / history_titles).
    """
    # join only the flagged rows (~35k), not the whole rule file: same result, far less memory
    rj = (f"LEFT JOIN (SELECT raw_row, rule_final FROM read_parquet('{rule.as_posix()}') WHERE rule_final) r "
          "USING (raw_row)") if with_rule else ""
    rc = ", coalesce(r.rule_final, false) AS rule" if with_rule else ""
    if sample:
        pr, kr, orate = sample
        rate = f"CASE WHEN l.y THEN {pr} WHEN l.kw THEN {kr} ELSE {orate} END"
        samp = f"AND (hash(c.raw_row) % 100000) < {rate} * 100000"
    else:
        rate, samp = "1.0", ""
    return f"""
    WITH h AS (SELECT * FROM read_parquet('{HISTORY.as_posix()}')),
    ht AS (SELECT * FROM read_parquet('{HISTORY_TITLES.as_posix()}')),
    base AS (
        SELECT {select_sql(text_chars)}, 1.0 / ({rate}) AS w {rc}
        FROM read_parquet('{slim.as_posix()}') c
        JOIN read_parquet('{labels.as_posix()}') l USING (raw_row) {rj}
        WHERE NOT l.excluded AND ({where}) {samp}
    ),
    hist AS (
        SELECT b.raw_row, sum(h.n)::DOUBLE AS prev_n,
               sum(CASE WHEN h.year <= {label_cutoff} THEN h.pos END)::DOUBLE AS prev_pos,
               sum(CASE WHEN h.year <= {label_cutoff} THEN h.n END)::DOUBLE AS prev_n_labelled
        FROM base b JOIN h ON h.donor_code = b.donor_code AND h.crs_id = b.crs_id AND h.year < b.year
        GROUP BY b.raw_row
    ),
    thist AS (
        SELECT b.raw_row, sum(ht.n)::DOUBLE AS tprev_n,
               sum(CASE WHEN ht.year <= {label_cutoff} THEN ht.pos END)::DOUBLE AS tprev_pos,
               sum(CASE WHEN ht.year <= {label_cutoff} THEN ht.n END)::DOUBLE AS tprev_n_labelled
        FROM base b JOIN ht ON ht.donor_code = b.donor_code AND ht.title_key = b.title_key
             AND ht.year < b.year AND ht.year >= b.year - 3
        GROUP BY b.raw_row
    )
    SELECT base.*, coalesce(hist.prev_n, 0) AS prev_n,
           coalesce(hist.prev_pos, 0) AS prev_pos, coalesce(hist.prev_n_labelled, 0) AS prev_n_labelled,
           coalesce(thist.tprev_n, 0) AS tprev_n, coalesce(thist.tprev_pos, 0) AS tprev_pos,
           coalesce(thist.tprev_n_labelled, 0) AS tprev_n_labelled
    FROM base LEFT JOIN hist USING (raw_row) LEFT JOIN thist USING (raw_row)
    """


def add_history_state(df):
    rate = np.where(df.prev_n_labelled > 0, df.prev_pos / df.prev_n_labelled.clip(lower=1), np.nan)
    df["prev_pos_rate"] = rate
    df["hist_state"] = np.select(
        [df.prev_n == 0, df.prev_n_labelled == 0, rate == 0, rate == 1],
        ["new", "seen_unlabelled", "seen_never_press", "seen_always_press"], "seen_mixed")
    trate = np.where(df.tprev_n_labelled > 0, df.tprev_pos / df.tprev_n_labelled.clip(lower=1), np.nan)
    df["title_pos_rate"] = trate
    df["title_state"] = np.select(
        [df.tprev_n == 0, df.tprev_n_labelled == 0, trate == 0, trate == 1],
        ["new", "seen_unlabelled", "seen_never_press", "seen_always_press"], "seen_mixed")
    return df


class Featurizer:
    def __init__(self, use_history=True, use_title_history=False, n_features=2**20, use_rule=False):
        self.use_history = use_history
        self.use_rule = use_rule
        self.use_title_history = use_history and use_title_history
        self.hv = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), strip_accents="unicode",
                                    lowercase=True, alternate_sign=False, norm=None, dtype=np.float32)
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        drop = set(HISTORY_COLS) if not use_history else ({"title_state"} if not self.use_title_history else set())
        cats = [c for c in CAT_COLS if c not in drop]
        self.cat_cols = cats
        self.ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, dtype=np.float32)

    def _cats(self, df):
        """Category values as strings, identical whether rows come from fetchdf (nullable ints)
        or from Arrow chunks (floats when a chunk has nulls): numbers -> Int64 -> "16062"."""
        out = {}
        for c in self.cat_cols:
            s = df[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                s = pd.to_numeric(s, errors="coerce").round().astype("Int64")
            out[c] = s.astype("string").fillna("NA")
        return pd.DataFrame(out, index=df.index)

    def _num(self, df):
        cols = [df.text.isna() | (df.text.fillna("").str.len() < 20)]
        if self.use_history:
            cols.append(df.prev_pos_rate.fillna(0))
        if self.use_title_history:
            cols.append(df.title_pos_rate.fillna(0))
        if self.use_rule:
            cols.append(df["rule"].astype(bool))
        return sp.csr_matrix(np.column_stack(cols).astype(np.float32))

    def fit_transform(self, df):
        xt = self.tfidf.fit_transform(self.hv.transform(df.text.fillna("")))
        xc = self.ohe.fit_transform(self._cats(df))
        return sp.hstack([xt, xc, self._num(df)], format="csr", dtype=np.float32)

    def transform(self, df):
        xt = self.tfidf.transform(self.hv.transform(df.text.fillna("")))
        xc = self.ohe.transform(self._cats(df))
        return sp.hstack([xt, xc, self._num(df)], format="csr", dtype=np.float32)


def fetch(con, sql):
    """Whole result as pandas. Runs on one DuckDB thread: with two, training on 2010-2024 ran out
    of memory under the 1.5 GB cap (2026-12-11); one thread takes ~7 s."""
    from config import DUCKDB_THREADS
    con.execute("SET threads=1")
    try:
        return add_history_state(con.execute(sql).fetchdf())
    finally:
        con.execute(f"SET threads={DUCKDB_THREADS}")


def iter_chunks(con, sql, chunk=40000):
    reader = con.sql(sql).to_arrow_reader(chunk)
    for batch in reader:
        yield add_history_state(batch.to_pandas())
