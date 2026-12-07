"""Build the assistant's tables in data/ from the outputs of the msf-mdo-niger project.

    python build_agent_data.py                         # project in ../MDO - Niger, or MDO_NIGER_PROJECT
    python build_agent_data.py --project PATH --out data
    python build_agent_data.py --purge                 # delete the real tables, for example when the agreement ends

Building from real data needs a valid data-sharing agreement in agreement.local.json (see mdo_agent/agreement.py).

This is the only step that reads the project's files. The tools read only the folder written here. This step reshapes
the tables, keeps the total population as the one denominator and marks district reports that were not received. It
changes deaths in one way only, under the provisional small-count rule in limits.json (mdo_agent/masking.py): deaths
from 1 to 4 in a district and a week are masked first, and every total of deaths (region, nation, year, case fatality)
is then summed from the masked district weeks, as a range where it includes masked weeks. Other tables that would give
the same deaths at a coarser level are left without them (DHIS2 deaths by region, death totals of the validation checks,
deaths and crude case fatality of t14_cfr_models). Every table it writes must hold only the columns allowed in
mdo_agent/columns.py: otherwise nothing is written.

build_info.json records the build date, a fingerprint of the project's outputs read (SHA-256 of their names and
contents, mdo_agent/provenance.py) and the commit of this repository that built the tables: each answer shows them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mdo_agent import agreement, columns, masking, provenance
from mdo_agent.catalog import MODEL_TABLES

REPO = Path(__file__).resolve().parent
LIMITS = json.loads((REPO / "limits.json").read_text(encoding="utf-8"))
DEATHS = ["deaths"]
MATERNAL = ["deaths_notified", "deaths_investigated"]
# Columns of the model tables that give deaths over a whole region or the country: a total that is not built from the
# masked district weeks could give a masked count back, so they are not copied.
WITHHELD_MODEL_COLUMNS = {"t14_cfr_models": ["Deaths", "Crude CFR"]}
PROCESSED = ["mdo_long", "mdo_annual", "mdo_regional", "mdo_district", "mdo_weekly", "mdo_weekly_region", "mdo_summary", "mdo_years",
             "completeness_weekly", "completeness_2024_cumulative", "maternal_deaths", "dhis2_vs_workbook_2024", "district_regions",
             "validation_checks"]
APP = ["meningitis_district_week", "dhis2_cases_region_week", "dhis2_completeness_region_week"]


def read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the project's pipeline first (rebuild_data.bat in msf-mdo-niger).")
    return pd.read_csv(path, low_memory=False)


def mask_small_deaths(df: pd.DataFrame, cols: list[str], below: int) -> pd.DataFrame:
    """Deaths from 1 to below - 1 become empty, and a column <col>_masked says 'fewer than <below>'. Zero stays zero."""
    return masking.mask_small(df, cols, below)


def attach(base: pd.DataFrame, totals: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """Rows of the project's tables (cases, population) with their deaths replaced by totals of the masked district
    weeks. A row with no district week behind it gets no deaths: no data, not a copy of the unmasked figure."""
    out = base.drop(columns=[c for c in cols if c in base.columns]).merge(totals, how="left", on=keys)
    for col in cols:
        masking.finish(out, col)
    return out


def maternal_tables(source: pd.DataFrame, below: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Maternal deaths by year and by week, national, by region and by district. The district weeks are masked first,
    and every total is summed from them (mdo_agent/masking.py). min_count: a period with nothing recorded stays empty."""
    fine = source.groupby(["year", "week", "region", "district"])[MATERNAL].sum(min_count=1).reset_index()
    fine = masking.bounds(mask_small_deaths(fine, MATERNAL, below), MATERNAL, below)

    def levels(keys: list[str], district: pd.DataFrame | None = None) -> pd.DataFrame:
        if district is None:
            district = masking.total(fine, keys + ["region", "district"], MATERNAL)
        parts = [masking.total(fine, keys, MATERNAL).assign(level="national", region="", place="Niger"),
                 masking.total(fine, keys + ["region"], MATERNAL).assign(level="region", place=lambda d: d.region),
                 district.rename(columns={"district": "place"}).assign(level="district")]
        return pd.concat(parts, ignore_index=True)

    year = levels(["year"])[columns.ALLOWED["maternal_deaths_year"]]
    week = levels(["year", "week"], district=fine)[columns.ALLOWED["maternal_deaths_week"]]
    return year, week


def annual_table(source: dict[str, pd.DataFrame], bounded: pd.DataFrame) -> pd.DataFrame:
    """One long table of yearly figures, national, by region and by district. Cases and population come from the
    project's tables; deaths and case fatality are totals of the masked district weeks."""
    years = source["mdo_years"].set_index("year")
    keys = ["disease", "year"]
    nat = attach(source["mdo_annual"].drop(columns="partial_year"), masking.total(bounded, keys, DEATHS), keys, DEATHS)
    reg = attach(source["mdo_regional"], masking.total(bounded, keys + ["region"], DEATHS), keys + ["region"], DEATHS)
    dis = attach(source["mdo_district"], masking.total(bounded, keys + ["region", "district"], DEATHS), keys + ["region", "district"], DEATHS)
    out = pd.concat([nat.assign(level="national", region="", place="Niger"), reg.assign(level="region", place=lambda d: d.region),
                     dis.assign(level="district", place=lambda d: d.district).drop(columns="district")], ignore_index=True)
    masking.rate(out, "deaths", out.cases, "cfr_pct")
    out["through_week"] = out.year.map(years.last_week)
    out["partial_year"] = out.year.map(~years.complete)
    return out[columns.ALLOWED["annual"]]


def summary_table(source: dict[str, pd.DataFrame], bounded: pd.DataFrame) -> pd.DataFrame:
    """The disease list, with total deaths over all years summed from the masked district weeks."""
    out = attach(source["mdo_summary"].rename(columns={"total_deaths": "deaths"}), masking.total(bounded, ["disease"], DEATHS), ["disease"], DEATHS)
    masking.rate(out, "deaths", out.total_cases, "cfr_pct")
    out = out.rename(columns={c: f"total_{c}" for c in ["deaths", *masking.range_columns("deaths")]})
    return out[columns.ALLOWED["disease_summary"]]


def weekly_tables(source: dict[str, pd.DataFrame], below: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """District weeks with their report status and their small death counts masked; national and regional weeks with
    the number of reports not received and deaths summed from the masked district weeks. Also the district weeks with
    the bounds of each cell (mdo_agent/masking.py), for the other totals."""
    grid = source["completeness_weekly"]
    missing = grid[grid.status == "N"]
    nat_miss = missing.groupby(["year", "week"]).size().rename("reports_not_received").reset_index()
    reg_miss = missing.groupby(["year", "week", "region"]).size().rename("reports_not_received").reset_index()
    have_grid = set(grid.year)

    last = source["mdo_years"].set_index("year").last_week
    long = source["mdo_long"]
    long = long[long.week <= long.year.map(last)][["year", "week", "region", "district", "disease", "cases", "deaths"]]
    status = grid[["year", "week", "district", "status"]].rename(columns={"status": "report"})
    long = long.merge(status, how="left", on=["year", "week", "district"])
    long["report"] = long.report.map({"T": "on time", "L": "late", "N": "not received"})
    # A report not received is unknown, not zero.
    gone = long.report == "not received"
    long.loc[gone, ["cases", "deaths"]] = float("nan")
    district_week = mask_small_deaths(long, DEATHS, below)
    bounded = masking.bounds(district_week, DEATHS, below)

    keys = ["disease", "year", "week"]
    nat = attach(source["mdo_weekly"], masking.total(bounded, keys, DEATHS), keys, DEATHS).assign(level="national", place="Niger")
    nat = nat.merge(nat_miss, how="left", on=["year", "week"])
    reg = attach(source["mdo_weekly_region"], masking.total(bounded, keys + ["region"], DEATHS), keys + ["region"], DEATHS)
    reg = (reg.assign(level="region", place=lambda d: d.region).drop(columns="region")
           .merge(reg_miss.rename(columns={"region": "place"}), how="left", on=["year", "week", "place"]))
    weekly = pd.concat([nat, reg], ignore_index=True)
    weekly["reports_not_received"] = weekly.reports_not_received.where(~weekly.year.isin(have_grid), weekly.reports_not_received.fillna(0))
    return weekly[columns.ALLOWED["weekly"]], district_week, bounded


def malaria_testing(source: dict[str, pd.DataFrame]) -> pd.DataFrame:
    long = source["mdo_long"]
    t = long[(long.disease == "Paludisme confirmé") & long.tested.notna()]
    parts = [t.groupby("year")[["tested", "cases"]].sum().reset_index().assign(level="national", place="Niger"),
             t.groupby(["year", "region"])[["tested", "cases"]].sum().reset_index().rename(columns={"region": "place"}).assign(level="region"),
             t[t.year >= 2017].groupby(["year", "district"])[["tested", "cases"]].sum().reset_index().rename(columns={"district": "place"}).assign(level="district")]
    out = pd.concat(parts, ignore_index=True).rename(columns={"cases": "positive"})
    out["positivity_pct"] = (100 * out.positive / out.tested).where(out.tested > 0).round(1)
    return out[["year", "level", "place", "tested", "positive", "positivity_pct"]]


def validation_checks(v: pd.DataFrame) -> pd.DataFrame:
    """The checks against the source files, without the figures of death totals (a national yearly total of deaths
    not built from the masked district weeks). Their status stays."""
    deaths = v["item"].astype(str).str.contains(r"death|d[ée]c[èe]s", case=False, regex=True)
    out = v.copy()
    for col in ("reference", "parsed", "diff"):
        out[col] = out[col].where(~deaths)
    return out


def check_columns(tables: dict[str, pd.DataFrame], models: Path) -> None:
    """Refuse the build, before anything is written, if a table has a column off its list."""
    problems = []
    for name, table in tables.items():
        try:
            columns.check(name, table.columns)
        except columns.ColumnError as e:
            problems.append(str(e))
    for name in MODEL_TABLES:
        path = models / f"{name}.csv"
        if path.exists():
            try:
                kept = [c for c in pd.read_csv(path, nrows=0).columns if c not in WITHHELD_MODEL_COLUMNS.get(name, [])]
                columns.check(f"models/{name}", kept)
            except columns.ColumnError as e:
                problems.append(str(e))
    if problems:
        raise SystemExit("Build refused, nothing written:\n" + "\n".join(problems))


def build(project: Path, out: Path, synthetic: bool = False) -> dict:
    if not synthetic:
        try:
            agreement.check_agreement()
        except agreement.AgreementError as e:
            raise SystemExit(str(e)) from None
    processed, app, models = project / "data" / "processed", project / "app" / "data", project / "analysis" / "output" / "tables"
    source = {n: read(processed, n) for n in PROCESSED} | {n: read(app, n) for n in APP}
    below = int(LIMITS["mask_deaths_below"])

    weekly, district_week, bounded = weekly_tables(source, below)
    maternal_year, maternal_week = maternal_tables(source["maternal_deaths"], below)
    tables = {
        "annual": annual_table(source, bounded),
        "weekly": weekly,
        "disease_summary": summary_table(source, bounded),
        "years": source["mdo_years"],
        "places": source["district_regions"],
        "reporting_grid": source["completeness_weekly"],
        "reporting_2024": source["completeness_2024_cumulative"],
        "maternal_deaths_year": maternal_year,
        "maternal_deaths_week": maternal_week,
        "malaria_testing": malaria_testing(source),
        "dhis2_vs_workbook": source["dhis2_vs_workbook_2024"],
        "dhis2_region_week": source["dhis2_cases_region_week"].drop(columns="deaths", errors="ignore"),
        "dhis2_completeness": source["dhis2_completeness_region_week"],
        "meningitis_week": source["meningitis_district_week"],
        "validation_checks": validation_checks(source["validation_checks"]),
    }
    check_columns(tables | {"district_week": district_week}, models)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("maternal_deaths.csv",):  # replaced by the masked tables: never leave the old one behind
        (out / stale).unlink(missing_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    district_week.to_csv(out / "district_week.csv.gz", index=False, encoding="utf-8", compression={"method": "gzip", "mtime": 0})

    geo = processed / "regions.geojson"
    if geo.exists():
        shutil.copyfile(geo, out / "regions.geojson")
    logo = project / "app" / "www" / "logo_msf.png"
    if logo.exists():
        shutil.copyfile(logo, out / "logo.png")

    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    found = []
    for name in MODEL_TABLES:
        if (models / f"{name}.csv").exists():
            if name in WITHHELD_MODEL_COLUMNS:
                t = pd.read_csv(models / f"{name}.csv", dtype=str, keep_default_na=False)
                t.drop(columns=WITHHELD_MODEL_COLUMNS[name], errors="ignore").to_csv(model_dir / f"{name}.csv", index=False, encoding="utf-8")
            else:
                shutil.copyfile(models / f"{name}.csv", model_dir / f"{name}.csv")
            found.append(name)

    # The project's outputs this build read: their fingerprint identifies the data version (no value is recorded).
    read_files = [processed / f"{n}.csv" for n in PROCESSED] + [app / f"{n}.csv" for n in APP] + [models / f"{n}.csv" for n in found]
    read_files += [geo] if geo.exists() else []
    years = source["mdo_years"]
    info = {
        "synthetic": synthetic,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "first_year": int(years.year.min()), "last_year": int(years.year.max()),
        "last_week_of_last_year": int(years.last_week.iloc[-1]),
        "diseases": int(source["mdo_summary"].disease.nunique()),
        "regions": int(source["district_regions"].region.nunique()),
        "districts": int(years.districts.max()),
        "district_weeks": int(len(district_week)),
        "model_tables": found,
        "mask_deaths_below": below,
        "mask_rule_version": int(LIMITS["mask_rule_version"]),
        "source_fingerprint": provenance.fingerprint(read_files, project),
        "source_files": len(read_files),
        "assistant_commit": provenance.assistant_commit(),
        "assistant_version": provenance.assistant_version(),
    }
    (out / "build_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=os.environ.get("MDO_NIGER_PROJECT", str(REPO.parent / "MDO - Niger")))
    p.add_argument("--out", default=str(REPO / "data"))
    p.add_argument("--purge", action="store_true", help="delete the real tables in --out (when the agreement ends) and stop")
    a = p.parse_args()
    if a.purge:
        out = Path(a.out)
        raise SystemExit(f"{out} holds synthetic tables: nothing to purge." if agreement.is_synthetic(out)
                         else f"Deleted {agreement.purge(out)} entries of real tables in {out}.")
    info = build(Path(a.project), Path(a.out))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
