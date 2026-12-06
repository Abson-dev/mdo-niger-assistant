"""What may leave the build, on the invented system: the provisional small-count rule for deaths, and the allowed columns."""
import json
import re
import tempfile
from pathlib import Path

import make_demo_data
import pandas as pd
import pytest

from build_agent_data import build, mask_small_deaths
from mdo_agent import columns, tools

BELOW = tools.LIMITS["mask_deaths_below"]
MARK = f"fewer than {BELOW}"
MATERNAL = ["deaths_notified", "deaths_investigated"]


@pytest.fixture(scope="module")
def built():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_demo_data.make_project(root / "project")
        build(root / "project", root / "out", synthetic=True)
        yield root


def source(root: Path, name: str, folder: str = "data/processed") -> pd.DataFrame:
    return pd.read_csv(root / "project" / folder / f"{name}.csv")


# ---- The rule ---------------------------------------------------------------------------------------------------

def test_the_threshold_is_set_in_limits_and_documented_as_provisional():
    limits = json.loads((Path(tools.AGENT_DIR) / "limits.json").read_text(encoding="utf-8"))
    assert limits["mask_deaths_below"] == 5
    rule = limits["mask_deaths_rule"].lower()
    assert "provisional" in rule and "data owners" in rule


def test_deaths_from_1_to_4_are_replaced_and_marked():
    out = mask_small_deaths(pd.DataFrame({"deaths": [0, 1, 4, 5, 12, None]}), ["deaths"], 5)
    assert out.deaths.tolist()[0] == 0 and out.deaths.tolist()[3:5] == [5, 12]
    assert out.deaths.iloc[[1, 2, 5]].isna().all()
    assert out.deaths_masked.fillna("").tolist() == ["", "fewer than 5", "fewer than 5", "", "", ""]


# ---- What the build writes ----------------------------------------------------------------------------------------

def test_district_week_deaths_from_1_to_4_never_reach_the_data_folder(built):
    d = pd.read_csv(built / "out" / "district_week.csv.gz")
    assert not d.deaths.between(1, BELOW - 1).any()
    masked = d.deaths_masked.notna()
    assert masked.any() and (d.deaths_masked[masked] == MARK).all() and d.deaths[masked].isna().all()
    src = source(built, "mdo_long")[["year", "week", "district", "disease", "cases", "deaths"]]
    m = d.merge(src, on=["year", "week", "district", "disease"], suffixes=("", "_source"))
    got = m[m.report != "not received"]
    # Exactly the small counts are masked, and the cases stay visible.
    assert (got.deaths_source.between(1, BELOW - 1) == got.deaths_masked.notna()).all()
    assert (got.cases == got.cases_source).all()


def test_maternal_deaths_by_district_and_week_are_masked(built):
    w = pd.read_csv(built / "out" / "maternal_deaths_week.csv")
    district = w[w.level == "district"]
    for col in MATERNAL:
        assert not district[col].between(1, BELOW - 1).any()
    assert district.deaths_notified_masked.eq(MARK).any()
    assert "live_births" not in w.columns and not (built / "out" / "maternal_deaths.csv").exists()


def test_regional_and_national_totals_do_not_change(built):
    src = source(built, "maternal_deaths")
    w = pd.read_csv(built / "out" / "maternal_deaths_week.csv")
    nat = w[w.level == "national"].set_index(["year", "week"]).deaths_notified
    assert nat.equals(src.groupby(["year", "week"]).deaths_notified.sum().astype(nat.dtype).reindex(nat.index))
    y = pd.read_csv(built / "out" / "maternal_deaths_year.csv")
    reg = y[y.level == "region"].set_index(["year", "place"]).deaths_notified.sort_index()
    assert reg.tolist() == src.groupby(["year", "region"]).deaths_notified.sum().sort_index().tolist()
    # Yearly district totals are not weekly cells: they are complete.
    dis = y[y.level == "district"].set_index(["year", "place"]).deaths_notified.sort_index()
    assert dis.tolist() == src.groupby(["year", "district"]).deaths_notified.sum().sort_index().tolist()
    weekly = pd.read_csv(built / "out" / "weekly.csv")
    regions = weekly[weekly.level == "region"].groupby(["disease", "year", "week", "place"]).deaths.sum()
    theirs = source(built, "mdo_weekly_region").groupby(["disease", "year", "week", "region"]).deaths.sum()
    assert regions.tolist() == theirs.tolist()


def test_the_build_records_the_rule(built):
    assert json.loads((built / "out" / "build_info.json").read_text(encoding="utf-8"))["mask_deaths_below"] == BELOW


def test_tables_built_before_the_rule_are_refused():
    with pytest.raises(FileNotFoundError, match="rebuild"):
        tools.check_build_info({"synthetic": True})
    with pytest.raises(FileNotFoundError, match="rebuild"):
        tools.check_build_info({"mask_deaths_below": BELOW + 1})
    tools.check_build_info({"mask_deaths_below": BELOW})


# ---- What the tools show ------------------------------------------------------------------------------------------

def a_masked_cell() -> pd.Series:
    d = pd.read_csv(tools.DATA / "district_week.csv.gz")
    return d[d.deaths_masked.notna() & (d.year >= 2017)].iloc[0]


def test_the_weekly_curve_shows_masked_deaths_with_their_caution(rows):
    cell = a_masked_cell()
    t, out = rows(tools.get_weekly_curve, disease=cell.disease, years=str(cell.year), level="district", places=cell.district)
    assert "deaths_masked" in t.columns and t.deaths_masked.eq(MARK).any()
    assert not t.deaths.between(1, BELOW - 1).any() and MARK in out and "provisional" in out


def test_district_sums_over_weeks_never_rebuild_a_masked_death(rows):
    cell = a_masked_cell()
    t, out = rows(tools.get_disease_trend, disease=cell.disease, level="district", places=cell.district, years=str(cell.year), through_week=43)
    assert pd.isna(t.deaths.iloc[0]) and pd.isna(t.cfr_pct.iloc[0]) and "left empty" in out
    r, _ = rows(tools.get_disease_trend, disease=cell.disease, level="region", places=cell.region, years=str(cell.year), through_week=43)
    assert r.deaths.notna().all()


def test_maternal_deaths_by_district_and_week_come_masked(rows):
    t, out = rows(tools.get_maternal_deaths, years="2019", level="district", places="Zinder Nord", by="week")
    assert t.deaths_notified_masked.eq(MARK).any() and not t.deaths_notified.between(1, BELOW - 1).any() and MARK in out


def test_maternal_totals_are_whole_at_every_level(rows):
    nat, _ = rows(tools.get_maternal_deaths, years="2019")
    weeks, _ = rows(tools.get_maternal_deaths, years="2019", by="week")
    regions, _ = rows(tools.get_maternal_deaths, years="2019", level="region")
    districts, _ = rows(tools.get_maternal_deaths, years="2019", level="district")
    total = nat.deaths_notified.iloc[0]
    assert weeks.deaths_notified.sum() == regions.deaths_notified.sum() == districts.deaths_notified.sum() == total > 0


# ---- Allowed columns ---------------------------------------------------------------------------------------------

def test_every_built_table_has_only_allowed_columns(built):
    out = built / "out"
    files = sorted(p for p in out.rglob("*") if p.name.endswith((".csv", ".csv.gz")))
    assert len(files) >= 17
    for path in files:
        name = columns.table_name(path, out)
        assert name in columns.ALLOWED, name
        assert columns.unexpected(name, pd.read_csv(path, nrows=0).columns) == [], name


def test_every_table_the_tools_read_has_a_list():
    code = Path(tools.__file__).read_text(encoding="utf-8")
    # Every file name the tools name, except the notes, which are part of the repository and not of data/.
    read = {columns.table_name(Path(n)) for n in re.findall(r'"([\w/]+\.csv(?:\.gz)?)"', code) if n != "data_notes.csv"}
    assert {"annual", "district_week", "maternal_deaths_week", "maternal_deaths_year", "meningitis_week"} <= read <= set(columns.ALLOWED)
    assert {f"models/{n}" for n in tools.MODEL_TABLES} <= set(columns.ALLOWED)


@pytest.mark.parametrize(("path", "column"), [("app/data/meningitis_district_week.csv", "patient_name"),
                                              ("data/processed/district_regions.csv", "village"),
                                              ("analysis/output/tables/t03_year_irr_long.csv", "district")])
def test_the_build_refuses_a_column_off_the_list(tmp_path, path, column):
    make_demo_data.make_project(tmp_path / "project")
    f = tmp_path / "project" / path
    pd.read_csv(f).assign(**{column: "x"}).to_csv(f, index=False)
    with pytest.raises(SystemExit, match=column):
        build(tmp_path / "project", tmp_path / "out", synthetic=True)
    assert not list(tmp_path.joinpath("out").rglob("*.csv*")), "nothing is written when a table is refused"


def test_disease_columns_are_allowed_only_in_tables_pivoted_by_disease():
    assert columns.unexpected("models/t15_cfr_by_region", ["Region", "Meningitis", "Rougeole"]) == []
    assert columns.unexpected("models/t15_cfr_by_region", ["Region", "district"]) == ["district"]
    assert columns.unexpected("annual", ["disease", "Meningitis"]) == ["Meningitis"]
    with pytest.raises(columns.ColumnError, match="no list"):
        columns.check("unknown_table", ["a"])


def test_loading_refuses_a_column_off_the_list(tmp_path):
    path = tmp_path / "meningitis_week.csv"
    pd.DataFrame({"year": [2020], "patient_name": ["x"]}).to_csv(path, index=False)
    with pytest.raises(columns.ColumnError, match="patient_name"):
        tools._read(path)
