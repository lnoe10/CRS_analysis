"""Step 1a: write a slimmed CRS parquet (needed columns, 2010 onward) without loading the full file.

Reads Input Data/CRS.parquet on disk with DuckDB (memory-capped) and writes
Output Data/crs_slim_2010_2024.parquet. `raw_row` is the row's position in the raw file,
so every slim row can be traced back to its source record.
"""
from config import CRS_RAW, CRS_SLIM, YEAR_MIN, YEAR_MAX, duck
from provenance import log, log_input

KEEP = [
    "year", "donor_code", "de_donorcode", "donor_name", "agency_code", "agency_name",
    "crs_id", "project_number", "initial_report",
    "recipient_code", "de_recipientcode", "recipient_name", "region_name", "incomegroup_name",
    "flow_code", "flow_name", "bi_multi", "category", "finance_t", "aid_t",
    "usd_commitment", "usd_disbursement", "usd_received",
    "usd_commitment_defl", "usd_disbursement_defl", "usd_received_defl", "usd_grant_equiv",
    "project_title", "short_description", "long_description", "keywords",
    "purpose_code", "purpose_name", "sector_code", "sector_name",
    "channel_code", "channel_name", "channel_reported_name", "parent_channel_code",
    "geography", "sd_gfocus",
    "gender", "environment", "dig", "trade", "rmnch", "drr", "nutrition", "disability",
    "ftc", "pba", "investment_project", "blended_finance_type", "biodiversity",
    "climate_mitigation", "climate_adaptation", "desertification",
    "commitment_date", "expected_start_date", "completion_date",
]

STEP = "01_slim_crs"


def main():
    log_input(STEP, CRS_RAW, source="OECD CRS bulk download (parquet), saved by user to Input Data")
    con = duck()
    src = f"read_parquet('{CRS_RAW.as_posix()}', file_row_number=true)"

    tot = con.execute(
        f"SELECT count(*), sum(usd_disbursement_defl)/1e3, min(year), max(year) FROM {src}"
    ).fetchone()
    log(STEP, "raw_totals", rows=tot[0], usd_disb_defl_busd=round(tot[1], 1), units="CRS amounts are USD millions",
        year_min=tot[2], year_max=tot[3])

    cols = ", ".join(KEEP)
    con.execute(
        f"""
        COPY (
            SELECT file_row_number AS raw_row, {cols}
            FROM {src}
            WHERE year BETWEEN {YEAR_MIN} AND {YEAR_MAX}
        ) TO '{CRS_SLIM.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 200000)
        """
    )
    after = con.execute(
        f"SELECT count(*), sum(usd_disbursement_defl)/1e3 FROM read_parquet('{CRS_SLIM.as_posix()}')"
    ).fetchone()
    log(STEP, "filter_years", filter=f"year BETWEEN {YEAR_MIN} AND {YEAR_MAX}", columns_kept=len(KEEP),
        rows_before=tot[0], rows_after=after[0],
        usd_disb_defl_busd_before=round(tot[1], 1), usd_disb_defl_busd_after=round(after[1], 1),
        output=CRS_SLIM.name)

    by_year = con.execute(
        f"""SELECT year, count(*) n, round(sum(usd_disbursement_defl)/1e3, 1) disb_defl_busd
            FROM read_parquet('{CRS_SLIM.as_posix()}') GROUP BY year ORDER BY year"""
    ).fetchdf()
    print(by_year.to_string(index=False))


if __name__ == "__main__":
    main()
