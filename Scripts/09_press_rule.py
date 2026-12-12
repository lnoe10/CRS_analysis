"""Step 2c: rebuild the PRESS rule step (pre-identification) on CRS rows.

Re-implements the logic of PARIS21's `A_title_pattern_matching` and the final filters of
`D_create_press` (github.com/PARIS21-DATA/PRESS, commit recorded in Input Data/press_method/SOURCE.md):

  title -> normalise (lower case, punctuation/symbols -> space except apostrophes, hyphens split)
        -> detect language
        -> lemmatise with spaCy small models (en/fr/es/de), stopwords removed; other languages unchanged
  keyword hit  : any statistics keyword (detected language's list + English list) is a SUBSTRING
                 of the lemmatised title; keywords are processed the same way, plus de-accented forms
  acronym hit  : any acronym of the title's language (English if not en/fr/es/de) appears as a
                 whole word in the normalised title (PARIS21's code never adds English acronyms
                 for non-English titles; replicated)
  blacklist    : as keywords, with the stat blacklist
  rule         : (purpose 16062 | keyword | acronym) & no blacklist & purpose not 15250/93010,
                 except Italian titles whose acronym hit is "ai"
  final filter : finance_t in (110, 421, 520), flow_code != 60, category != 60, not on the
                 review removal list (substring of "short: long" description, case-insensitive),
                 not starting with "CAMP EXPENSES", not "national accountability" + "national account".

Known difference: PARIS21 detects title language with fastText lid.176; fastText could not be
installed here (no Python 3.14 build), so Lingua is used. Agreement with PARIS21's stored
fastText labels on PRESS titles is measured and logged.

Outputs (Output Data/): rule_titles.parquet (one row per unique title), press_rule.parquet
(one row per CRS row: raw_row, year, rule flags, final rule).
"""
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import spacy
from lingua import Language, LanguageDetectorBuilder

from config import CRS_SLIM, INPUT, OUTPUT, duck
from provenance import log, log_input

STEP = "09_press_rule"
KW_FILE = INPUT / "press_method" / "keyword_statistics_gender.xlsx"
RM_FILE = INPUT / "press_method" / "text_descriptions_to_remove_after_review.xlsx"
TITLES = OUTPUT / "rule_titles.parquet"
RULE = OUTPUT / "press_rule.parquet"
LANGS = ["en", "fr", "es", "de"]
SPACY = {"en": "en_core_web_sm", "fr": "fr_core_news_sm", "es": "es_core_news_sm", "de": "de_core_news_sm"}
LINGUA_LANGS = [
    Language.ENGLISH, Language.FRENCH, Language.SPANISH, Language.GERMAN, Language.PORTUGUESE,
    Language.ITALIAN, Language.CATALAN, Language.ROMANIAN, Language.DUTCH, Language.SWEDISH,
    Language.BOKMAL, Language.POLISH, Language.SLOVAK, Language.DANISH, Language.FINNISH,
    Language.HUNGARIAN, Language.CZECH, Language.SLOVENE, Language.CROATIAN, Language.LATVIAN,
    Language.LITHUANIAN, Language.ESTONIAN, Language.TURKISH, Language.INDONESIAN, Language.JAPANESE,
    Language.THAI, Language.RUSSIAN, Language.ARABIC, Language.CHINESE, Language.KOREAN,
]


# ---------------------------------------------------------------- text helpers (PRESS logic)
def normalize_str(text):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = str(text).replace("-", " ")
    text = "".join(ch if (unicodedata.category(ch)[0] not in ("P", "S") or ch == "'") else " " for ch in text)
    return re.sub(r"\s+", " ", text).lower().strip()


def remove_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def load_spacy():
    models = {k: spacy.load(v, disable=["parser", "ner", "senter"]) for k, v in SPACY.items()}
    models["es"].Defaults.stop_words.remove("cuenta")  # as PARIS21: keep "cuenta nacional"
    models["en"].Defaults.stop_words.remove("mine")    # as PARIS21: keep "land mine"
    return models


def lemmas(doc):
    return " ".join(t.lemma_ if t.lemma_ and t.lemma_ != "--" else t.text
                    for t in doc if t.is_alpha and not t.is_stop)


def process_keywords(df, nlp):
    df = df.drop(columns=["id"], errors="ignore").copy()
    for lang in LANGS:
        if lang == "de":
            f = lambda x: normalize_str(lemmas(nlp["de"](x.replace("-", " "))))
        else:
            f = lambda x, l=lang: lemmas(nlp[l](normalize_str(x)))
        df[lang] = df[lang].map(lambda x: f(x) if isinstance(x, str) else x)
    for lang in LANGS:
        de = df[lang].map(lambda x: remove_accents(x) if isinstance(x, str) else x)
        new = de[~de.isin(df[lang])]
        add = pd.DataFrame({c: [None] * len(new) for c in df.columns})
        add[lang] = new.values
        df = pd.concat([df, add], ignore_index=True)
    return {lang: [k for k in df[lang].dropna().unique() if isinstance(k, str) and k.strip()] for lang in LANGS}


def make_matcher(words):
    """Return f(text) -> sorted list of words that are substrings of text (or None)."""
    words = sorted(set(words), key=len, reverse=True)
    if not words:
        return lambda t: None
    pre = re.compile("|".join(re.escape(w) for w in words))
    def f(text):
        if not isinstance(text, str) or not pre.search(text):
            return None
        return sorted(w for w in words if w in text)
    return f


# ---------------------------------------------------------------- steps
LANG_MIN_CONF = 0.5  # below this, a non-English guess falls back to English (raises agreement with
                     # PARIS21's fastText labels on PRESS titles from 92.6% to 94.8%)


def detect_language(norm_titles, chunk=50_000):
    det = LanguageDetectorBuilder.from_languages(*LINGUA_LANGS).build()
    out = []
    for i in range(0, len(norm_titles), chunk):
        for conf in det.compute_language_confidence_values_in_parallel(norm_titles[i:i + chunk]):
            top = conf[0] if conf else None
            if top is None or top.value == 0:
                out.append(None)
            else:
                code = top.language.iso_code_639_1.name.lower()
                out.append(code if code == "en" or top.value >= LANG_MIN_CONF else "en")
    del det
    return out


def title_table(titles, nlp, kw, acr, black):
    t0 = time.time()
    d = pd.DataFrame({"project_title": titles})
    d["normalized_title"] = d.project_title.map(normalize_str)
    ok = d.normalized_title.fillna("").str.len() > 0
    d["language"] = None
    d.loc[ok, "language"] = detect_language(d.loc[ok, "normalized_title"].tolist())
    t1 = time.time()
    d["lemmatized_title"] = d.normalized_title  # unsupported languages stay unlemmatised
    for lang in LANGS:
        idx = d.index[d.language == lang]
        docs = nlp[lang].pipe(d.loc[idx, "normalized_title"].tolist(), batch_size=1000)
        d.loc[idx, "lemmatized_title"] = [lemmas(doc) for doc in docs]
    d["lemmatized_title"] = d.lemmatized_title.str.lower()
    t2 = time.time()

    kw_m = {l: make_matcher(kw[l] + (kw["en"] if l != "en" else [])) for l in LANGS}
    bl_m = {l: make_matcher(black[l] + (black["en"] if l != "en" else [])) for l in LANGS}
    ac_m = {l: [" " + a + " " for a in acr[l]] for l in LANGS}
    key = d.language.where(d.language.isin(LANGS), "en")
    d["stat_keywords"] = [kw_m[k](t) for k, t in zip(key, d.lemmatized_title)]
    d["stat_blacklist"] = [bl_m[k](t) for k, t in zip(key, d.lemmatized_title)]
    d["stat_acronyms"] = [
        (sorted(a for a in ac_m[k] if a in " " + t + " ") or None) if isinstance(t, str) else None
        for k, t in zip(key, d.normalized_title)]
    log(STEP, "titles_processed", unique_titles=len(d), secs_language=round(t1 - t0),
        secs_lemmatise=round(t2 - t1), secs_match=round(time.time() - t2),
        keyword_hits=int(d.stat_keywords.notna().sum()), acronym_hits=int(d.stat_acronyms.notna().sum()),
        blacklist_hits=int(d.stat_blacklist.notna().sum()))
    return d


def language_check(nlp_free_titles):
    """Agreement of Lingua with PARIS21's stored fastText title_language on PRESS titles."""
    L = pd.read_parquet(OUTPUT / "press_long_clean.parquet", columns=["project_title", "title_language"])
    L = L.dropna().drop_duplicates("project_title")
    L["norm"] = L.project_title.map(normalize_str)
    L = L[L.norm.str.len() > 0]
    L["lingua"] = detect_language(L.norm.tolist())
    bucket = lambda s: s.where(s.isin(LANGS), "other")
    agree = (bucket(L.lingua.fillna("other")) == bucket(L.title_language)).mean()
    log(STEP, "language_check", titles=len(L), agreement_en_fr_es_de_other=round(100 * agree, 2),
        note="Lingua vs PARIS21 fastText labels on PRESS titles")
    return pd.crosstab(bucket(L.title_language), bucket(L.lingua.fillna("other")))


def load_resources(step=STEP):
    """spaCy models and PARIS21's processed keyword, blacklist and acronym lists."""
    for f in (KW_FILE, RM_FILE):
        log_input(step, f, source="github.com/PARIS21-DATA/PRESS (see Input Data/press_method/SOURCE.md)")
    nlp = load_spacy()
    x = pd.ExcelFile(KW_FILE)
    kw = process_keywords(pd.read_excel(x, "statistics"), nlp)
    black = process_keywords(pd.read_excel(x, "stat blacklist"), nlp)
    acr_df = pd.read_excel(x, "statistics acronyms").drop(columns=["id"], errors="ignore")
    acr = {l: [a.lower() for a in acr_df[l].dropna().unique() if isinstance(a, str) and a.strip()] for l in LANGS}
    log(step, "keywords", **{f"kw_{l}": len(kw[l]) for l in LANGS}, **{f"acr_{l}": len(acr[l]) for l in LANGS},
        blacklist_en=len(black["en"]))
    return nlp, kw, acr, black


def review_entries():
    return pd.read_excel(RM_FILE)["text_mining_description"].dropna().astype(str).str.strip().tolist()


def _as_list(v):
    return list(v) if hasattr(v, "__iter__") and not isinstance(v, str) else None


def titles_for(con, slim, res, cache=None):
    """Title table for all titles in `slim`; titles already in `cache` (a rule_titles table) are reused."""
    titles = con.execute(f"SELECT DISTINCT project_title FROM read_parquet('{slim.as_posix()}') "
                         "WHERE project_title IS NOT NULL").fetchdf().project_title
    parts = []
    if cache is not None:
        parts.append(cache[cache.project_title.isin(titles)])
        titles = titles[~titles.isin(cache.project_title)]
    if len(titles):
        parts.append(title_table(titles.tolist(), *res))
    d = pd.concat(parts, ignore_index=True)
    for c in ["stat_keywords", "stat_acronyms", "stat_blacklist"]:
        d[c] = d[c].map(_as_list)  # parquet round trip turns lists into arrays
    return d


def build_rule(con, slim, d, out, entries=None, step=STEP):
    """Apply the rule to every row of `slim` using title table `d`; write `out`.

    entries: review-list descriptions to remove (default: PARIS21's full list).
    """
    rows = con.execute(f"""SELECT raw_row, year, project_title, purpose_code, finance_t, flow_code, category,
            usd_disbursement_defl AS disb
        FROM read_parquet('{slim.as_posix()}')""").fetchdf()
    r = rows.merge(d[["project_title", "language", "stat_keywords", "stat_acronyms", "stat_blacklist"]],
                   on="project_title", how="left")
    kw_hit, ac_hit, bl_hit = r.stat_keywords.notna(), r.stat_acronyms.notna(), r.stat_blacklist.notna()
    p = r.purpose_code
    r["rule_route"] = np.select([p == 16062, kw_hit, ac_hit], ["16062", "title keyword", "title acronym"], "none")
    rule = ((p == 16062) | kw_hit | ac_hit) & ~bl_hit & ~p.isin([15250, 93010])
    # PARIS21 manual corrections (C_merge_predictions): Italian titles hit only through " ai ";
    # any " ai " / " ia " acronym hit up to 2017 ("all AI was exclusively used for other purposes")
    has = lambda a, x: isinstance(a, list) and x in a
    it_ai = (r.language == "it") & r.stat_acronyms.map(lambda a: has(a, " ai "))
    old_ai = (r.year <= 2017) & r.stat_acronyms.map(lambda a: has(a, " ai ") or has(a, " ia "))
    # PRESS sets probability 0 for these rows outright, even when purpose is 16062 or a keyword hits
    r["rule_pre"] = rule & ~it_ai & ~old_ai
    log(step, "rule_drop_ai_corrections", rows=int((rule & (it_ai | old_ai)).sum()),
        usd_m=round(r.loc[rule & (it_ai | old_ai), "disb"].sum(), 1))

    # "short: long" description, fetched only for rule candidates (memory)
    con.register("cand", r.loc[r.rule_pre, ["raw_row"]])
    tmd = con.execute(f"""SELECT raw_row,
            coalesce(short_description, 'nan') || ': ' || coalesce(nullif(long_description, ''), 'N/A') AS tmd
        FROM read_parquet('{slim.as_posix()}') SEMI JOIN cand USING (raw_row)""").fetchdf()
    con.unregister("cand")
    r = r.merge(tmd, on="raw_row", how="left")
    r["tmd"] = r.tmd.fillna("")
    rm = review_entries() if entries is None else list(entries)
    if rm:
        pat = re.compile("|".join(map(re.escape, rm)), re.I)
        on_list = r.rule_pre & r.tmd.map(lambda s: bool(s) and bool(pat.search(s)))
    else:
        on_list = pd.Series(False, index=r.index)
    nat_acc = (r.project_title.str.lower().str.contains("national accountability", na=False)
               & r.stat_keywords.map(lambda k: isinstance(k, list) and "national account" in k))
    fin_ok = r.finance_t.isin([110, 421, 520]) & (r.flow_code != 60) & (r.category != 60)
    r["rule_final"] = (r.rule_pre & fin_ok & ~on_list & ~r.tmd.str.startswith("CAMP EXPENSES") & ~nat_acc)
    p, kw_hit, ac_hit, bl_hit = r.purpose_code, r.stat_keywords.notna(), r.stat_acronyms.notna(), r.stat_blacklist.notna()
    for name, m in [("blacklist", ((p == 16062) | kw_hit | ac_hit) & bl_hit),
                    ("finance/flow filter", r.rule_pre & ~fin_ok), ("review list", on_list)]:
        log(step, f"rule_drop_{name.replace(' ', '_').replace('/', '_')}", rows=int(m.sum()),
            usd_m=round(r.loc[m, "disb"].sum(), 1), review_entries_used=len(rm))
    out_df = r[["raw_row", "year", "language", "rule_route", "rule_pre", "rule_final", "stat_keywords",
                "stat_acronyms", "stat_blacklist"]]
    out_df.to_parquet(out, index=False)
    log(step, "rule_written", rows=len(out_df), rule_final_rows=int(out_df.rule_final.sum()),
        rule_final_usd_m=round(r.loc[r.rule_final, "disb"].sum(), 1), output=out.name)
    return out_df


def main():
    res = load_resources()
    print(language_check(None))
    con = duck()
    d = titles_for(con, CRS_SLIM, res)
    d.to_parquet(TITLES, index=False)
    build_rule(con, CRS_SLIM, d, RULE)


if __name__ == "__main__":
    main()
