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


def expected_totals(fine: pd.DataFrame, keys: list[str], col: str = "deaths") -> pd.DataFrame:
    """What a total must be under the rule, computed here from the masked district weeks alone: the visible sum, the
    number k of masked cells, and the range visible + k to visible + k * (BELOW - 1)."""
    f = fine.assign(_k=fine[f"{col}_masked"].notna().astype(int))
    g = f.groupby(keys).agg(visible=(col, lambda s: s.sum(min_count=1)), k=("_k", "sum")).reset_index()
    g["visible"] = g.visible.where(g.visible.notna() | (g.k == 0), 0)  # only masked cells: their visible sum is 0
    return g.assign(low=g.visible + g.k, high=g.visible + g.k * (BELOW - 1))


def check_totals(table: pd.DataFrame, expected: pd.DataFrame, keys: list[str], col: str = "deaths") -> int:
    """Every stored total equals the rule's range, and is exact only where it includes no masked cell. Returns the
    number of totals checked."""
    m = table.merge(expected, on=keys, validate="one_to_one")
    assert len(m) == len(table) > 0
    def same(a: pd.Series, b: pd.Series) -> bool:  # no data stays no data
        return bool(((a == b) | (a.isna() & b.isna())).all())

    assert (m[f"{col}_masked_cells"] == m.k).all()
    assert same(m[f"{col}_low"], m.low) and same(m[f"{col}_high"], m.high)
    assert m.loc[m.k > 0, col].isna().all(), "a total that includes a masked cell must not be exact"
    assert same(m.loc[m.k == 0, col], m.loc[m.k == 0, "visible"])
    return len(m)


def test_every_stored_total_of_deaths_is_built_from_the_masked_district_weeks(built):
    out = built / "out"
    fine = pd.read_csv(out / "district_week.csv.gz")
    weekly, annual = pd.read_csv(out / "weekly.csv"), pd.read_csv(out / "annual.csv")
    keys = ["disease", "year", "week"]
    check_totals(weekly[weekly.level == "national"], expected_totals(fine, keys), keys)
    reg = weekly[weekly.level == "region"].rename(columns={"place": "region"})
    check_totals(reg, expected_totals(fine, keys + ["region"]), keys + ["region"])
    keys = ["disease", "year"]
    check_totals(annual[annual.level == "national"], expected_totals(fine, keys), keys)
    check_totals(annual[annual.level == "region"], expected_totals(fine, keys + ["region"]), keys + ["region"])
    dis = annual[annual.level == "district"].rename(columns={"place": "district"})
    check_totals(dis, expected_totals(fine, keys + ["region", "district"]), keys + ["region", "district"])
    summary = pd.read_csv(out / "disease_summary.csv").rename(columns=lambda c: c.replace("total_deaths", "deaths"))
    check_totals(summary, expected_totals(fine, ["disease"]), ["disease"])
    # Case fatality follows the range of deaths.
    ranged = annual[annual.deaths_masked_cells > 0]
    assert ranged.cfr_pct.isna().all() and (ranged.cfr_pct_low < ranged.cfr_pct_high).all()


def test_maternal_totals_are_built_from_the_masked_district_weeks(built):
    out = built / "out"
    week, year = pd.read_csv(out / "maternal_deaths_week.csv"), pd.read_csv(out / "maternal_deaths_year.csv")
    fine = week[week.level == "district"].rename(columns={"place": "district"})
    for col in MATERNAL:
        for table, keys in ((week, ["year", "week"]), (year, ["year"])):
            check_totals(table[table.level == "national"], expected_totals(fine, keys, col), keys, col)
            check_totals(table[table.level == "region"].assign(region=lambda d: d.place), expected_totals(fine, keys + ["region"], col), keys + ["region"], col)
        dis = year[year.level == "district"].rename(columns={"place": "district"})
        check_totals(dis, expected_totals(fine, ["year", "region", "district"], col), ["year", "region", "district"], col)


def test_exact_totals_are_unchanged_where_nothing_is_masked(built):
    """Where a total includes no masked cell, it is the project's own figure (reports not received are unknown)."""
    weekly = pd.read_csv(built / "out" / "weekly.csv")
    reg = weekly[(weekly.level == "region") & (weekly.deaths_masked_cells == 0)].rename(columns={"place": "region"})
    src = source(built, "mdo_long")
    grid = source(built, "completeness_weekly")[["year", "week", "district", "status"]]
    src = src.merge(grid, how="left", on=["year", "week", "district"])
    theirs = src[src.status != "N"].groupby(["disease", "year", "week", "region"]).deaths.sum().rename("theirs").reset_index()
    m = reg.merge(theirs, on=["disease", "year", "week", "region"])
    assert len(m) > 1000 and (m.deaths == m.theirs).all()


def test_no_other_table_gives_deaths_at_a_coarser_level(built):
    out = built / "out"
    assert "deaths" not in pd.read_csv(out / "dhis2_region_week.csv").columns
    cols = pd.read_csv(out / "models" / "t14_cfr_models.csv").columns
    assert "Deaths" not in cols and "Crude CFR" not in cols and "Cases" in cols
    assert "Deaths" in source(built, "t14_cfr_models", "analysis/output/tables").columns  # it was there to remove
    v = pd.read_csv(out / "validation_checks.csv")
    deaths = v.item.str.contains("death", case=False)
    if deaths.any():
        assert v.loc[deaths, ["reference", "parsed", "diff"]].isna().all().all()
    for table in ("meningitis_week", "malaria_testing", "reporting_2024", "dhis2_vs_workbook", "years", "places"):
        assert not [c for c in pd.read_csv(out / f"{table}.csv", nrows=0).columns if "death" in c.lower()], table


def test_validation_checks_lose_the_figures_of_death_totals_only():
    from build_agent_data import validation_checks

    v = pd.DataFrame({"check": ["synthese", "synthese"], "year": [2019, 2019], "item": ["Rougeole cases", "Rougeole deaths"],
                      "reference": [10, 3], "parsed": [10, 3], "diff": [0, 0], "status": ["match", "match"]})
    out = validation_checks(v)
    assert out.reference.tolist()[0] == 10 and out.loc[1, ["reference", "parsed", "diff"]].isna().all() and out.status.tolist() == ["match", "match"]


def test_the_build_records_the_rule(built):
    info = json.loads((built / "out" / "build_info.json").read_text(encoding="utf-8"))
    assert info["mask_deaths_below"] == BELOW and info["mask_rule_version"] == tools.RULE_VERSION == 2


def test_tables_built_before_the_rule_are_refused():
    with pytest.raises(FileNotFoundError, match="rebuild"):
        tools.check_build_info({"synthetic": True})
    with pytest.raises(FileNotFoundError, match="rebuild"):
        tools.check_build_info({"mask_deaths_below": BELOW + 1, "mask_rule_version": tools.RULE_VERSION})
    # Built under the first version of the rule, which kept unmasked totals beside the masked cells.
    with pytest.raises(FileNotFoundError, match="rebuild"):
        tools.check_build_info({"mask_deaths_below": BELOW})
    with pytest.raises(FileNotFoundError, match="rebuild"):
        tools.check_build_info({"mask_deaths_below": BELOW, "mask_rule_version": 1})
    tools.check_build_info({"mask_deaths_below": BELOW, "mask_rule_version": tools.RULE_VERSION})


# ---- What the tools show ------------------------------------------------------------------------------------------

def a_masked_cell() -> pd.Series:
    d = pd.read_csv(tools.DATA / "district_week.csv.gz")
    return d[d.deaths_masked.notna() & (d.year >= 2017)].iloc[0]


def test_the_weekly_curve_shows_masked_deaths_with_their_caution(rows):
    cell = a_masked_cell()
    t, out = rows(tools.get_weekly_curve, disease=cell.disease, years=str(cell.year), level="district", places=cell.district)
    assert "deaths_masked" in t.columns and t.deaths_masked.eq(MARK).any()
    assert not t.deaths.between(1, BELOW - 1).any() and MARK in out and "provisional" in out


def test_maternal_deaths_by_district_and_week_come_masked(rows):
    t, out = rows(tools.get_maternal_deaths, years="2019", level="district", places="Zinder Nord", by="week")
    assert t.deaths_notified_masked.eq(MARK).any() and not t.deaths_notified.between(1, BELOW - 1).any() and MARK in out


# ---- No pair of tool results gives a masked cell back --------------------------------------------------------------
# A masked cell is what is left of a total once its other parts are taken away. Whatever two tool results are combined
# (a place against its parts, a year against its weeks, two overlapping periods), the cell must keep the whole range of
# the mask, 1 to BELOW - 1: the combination must tell nothing about it.

def bounds_of(row: pd.Series, col: str = "deaths") -> tuple[float, float]:
    """A figure of a tool's row: exact (low = high), or its range."""
    if pd.notna(row.get(col)):
        return float(row[col]), float(row[col])
    assert pd.notna(row.get(f"{col}_low")), f"{col} is neither exact nor a range"
    return float(row[f"{col}_low"]), float(row[f"{col}_high"])


def part(row: pd.Series, col: str = "deaths") -> tuple[float, float]:
    """A district week as a tool shows it: masked (1 to BELOW - 1), unknown (adds nothing to a total) or exact."""
    if pd.notna(row.get(f"{col}_masked")):
        return 1.0, BELOW - 1.0
    return (0.0, 0.0) if pd.isna(row[col]) else (float(row[col]), float(row[col]))


def assert_hidden(total: tuple[float, float], parts: list[tuple[float, float]]) -> None:
    low = total[0] - sum(p[1] for p in parts)
    high = total[1] - sum(p[0] for p in parts)
    assert high - low > 0 and low <= 1 and high >= BELOW - 1, f"a masked cell is narrowed to {low:g}..{high:g}"


def lone_masked_cells(n: int = 8) -> list[pd.Series]:
    """Masked district weeks that are the only masked district of their region that week: the cells a total minus the
    other districts would give back exactly if the total were exact."""
    d = pd.read_csv(tools.DATA / "district_week.csv.gz")
    d = d[d.year >= 2017]
    alone = d.assign(m=d.deaths_masked.notna()).groupby(["disease", "year", "week", "region"]).m.transform("sum") == 1
    cells = d[d.deaths_masked.notna() & alone]
    assert len(cells) >= n
    return [r for _, r in cells.sample(n, random_state=1).iterrows()]


CELLS = lone_masked_cells()


def districts_of(region: str) -> list[str]:
    p = pd.read_csv(tools.DATA / "places.csv")
    return sorted(p[p.region == region].district)


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: f"{c.year}-w{c.week}")
def test_a_place_total_against_its_parts(rows, cell):
    y, w = str(cell.year), str(cell.week)
    reg, _ = rows(tools.get_weekly_curve, disease=cell.disease, years=y, level="region", places=cell.region, weeks=w)
    dis, _ = rows(tools.get_weekly_curve, disease=cell.disease, years=y, level="district", places=",".join(districts_of(cell.region)), weeks=w)
    others = [part(r) for _, r in dis[dis.place != cell.district].iterrows()]
    assert_hidden(bounds_of(reg.iloc[0]), others)
    # The nation against the other regions and the other districts of the region.
    nat, _ = rows(tools.get_weekly_curve, disease=cell.disease, years=y, weeks=w)
    regs, _ = rows(tools.get_weekly_curve, disease=cell.disease, years=y, level="region", weeks=w)
    assert_hidden(bounds_of(nat.iloc[0]), [bounds_of(r) for _, r in regs[regs.place != cell.region].iterrows()] + others)


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: f"{c.year}-w{c.week}")
def test_a_year_against_its_weeks(rows, cell):
    y = str(cell.year)
    year, _ = rows(tools.get_disease_trend, disease=cell.disease, level="district", places=cell.district, years=y)
    weeks, _ = rows(tools.get_weekly_curve, disease=cell.disease, years=y, level="district", places=cell.district)
    others = [part(r) for _, r in weeks[weeks.week != cell.week].iterrows()]
    assert_hidden(bounds_of(year.iloc[0]), others)
    # The region's year against the other districts' years and the district's other weeks (rank_places gives both).
    regs, _ = rows(tools.rank_places, disease=cell.disease, year=int(y), level="region", measure="cases")
    dists, _ = rows(tools.rank_places, disease=cell.disease, year=int(y), level="district", measure="cases")
    other_districts = dists[(dists.region == cell.region) & (dists.place != cell.district)]
    assert_hidden(bounds_of(regs[regs.place == cell.region].iloc[0]), [bounds_of(r) for _, r in other_districts.iterrows()] + others)


@pytest.mark.parametrize("cell", [c for c in CELLS if c.week > 1], ids=lambda c: f"{c.year}-w{c.week}")
def test_two_overlapping_periods(rows, cell):
    kw = {"disease": cell.disease, "years": str(cell.year)}
    a, _ = rows(tools.get_disease_trend, level="district", places=cell.district, through_week=int(cell.week), **kw)
    b, _ = rows(tools.get_disease_trend, level="district", places=cell.district, through_week=int(cell.week) - 1, **kw)
    assert_hidden(bounds_of(a.iloc[0]), [bounds_of(b.iloc[0])])
    # The same at region level, with the other districts of the region that week.
    ra, _ = rows(tools.get_disease_trend, level="region", places=cell.region, through_week=int(cell.week), **kw)
    rb, _ = rows(tools.get_disease_trend, level="region", places=cell.region, through_week=int(cell.week) - 1, **kw)
    dis, _ = rows(tools.get_weekly_curve, level="district", places=",".join(districts_of(cell.region)), weeks=str(cell.week), **kw)
    assert_hidden(bounds_of(ra.iloc[0]), [bounds_of(rb.iloc[0])] + [part(r) for _, r in dis[dis.place != cell.district].iterrows()])
    # compare_years cuts both years at the same week: the same total as get_disease_trend, never an exact one.
    other = int(cell.year) - 1 if cell.year > 2017 else int(cell.year) + 1
    t, _ = rows(tools.compare_years, disease=cell.disease, year_a=min(other, int(cell.year)), year_b=max(other, int(cell.year)), level="district",
                places=cell.district)
    col = f"deaths_{cell.year}"
    assert pd.isna(t[col].iloc[0]) and t[f"deaths_low_{cell.year}"].iloc[0] < t[f"deaths_high_{cell.year}"].iloc[0]


def test_maternal_totals_against_their_parts(rows):
    w = pd.read_csv(tools.DATA / "maternal_deaths_week.csv")
    d = w[(w.level == "district") & (w.year >= 2017)]
    alone = d.assign(m=d.deaths_notified_masked.notna()).groupby(["year", "week", "region"]).m.transform("sum") == 1
    for _, cell in d[d.deaths_notified_masked.notna() & alone].sample(5, random_state=1).iterrows():
        kw = {"years": str(cell.year), "by": "week"}
        reg, _ = rows(tools.get_maternal_deaths, level="region", places=cell.region, **kw)
        dis, _ = rows(tools.get_maternal_deaths, level="district", places=",".join(districts_of(cell.region)), **kw)
        here = dis[dis.week == cell.week]
        others = [part(r, "deaths_notified") for _, r in here[here.place != cell.place].iterrows()]
        assert_hidden(bounds_of(reg[reg.week == cell.week].iloc[0], "deaths_notified"), others)
        year, _ = rows(tools.get_maternal_deaths, level="district", places=cell.place, years=str(cell.year))
        weeks = dis[(dis.place == cell.place) & (dis.week != cell.week)]
        assert_hidden(bounds_of(year.iloc[0], "deaths_notified"), [part(r, "deaths_notified") for _, r in weeks.iterrows()])


def test_rankings_use_the_lowest_possible_value_and_say_so(rows):
    t, out = rows(tools.rank_places, disease="Méningite", year=2022, measure="deaths")
    assert t.deaths_low.is_monotonic_decreasing and t["rank"].tolist() == list(range(1, len(t) + 1))
    assert t.deaths.isna().any() and "rank_uncertain" in t.columns and "lowest possible value" in out
    assert "includes masked weeks" in out.split("# national")[1].splitlines()[0]
    c, _ = rows(tools.rank_places, disease="Méningite", year=2022, measure="cfr_pct", level="district")
    assert c.cfr_pct_low.dropna().is_monotonic_decreasing


def test_ranges_come_with_their_caution_and_exact_totals_without(rows):
    t, out = rows(tools.get_disease_trend, disease="Méningite", years="2022")
    assert pd.isna(t.deaths.iloc[0]) and t.deaths_low.iloc[0] < t.deaths_high.iloc[0] and "_low to <column>_high" in out
    assert pd.isna(t.cfr_pct.iloc[0]) and t.cfr_pct_low.iloc[0] < t.cfr_pct_high.iloc[0]
    # Confirmed malaria has no deaths before 2021 in the invented system: every total is exact, with no range columns.
    e, out = rows(tools.get_disease_trend, disease="Paludisme confirmé", years="2019")
    assert e.deaths.iloc[0] == 0 and "deaths_low" not in e.columns and "_low to <column>_high" not in out


def test_a_chart_never_draws_a_range_as_a_value(rows):
    t, _ = rows(tools.get_disease_trend, disease="Méningite", level="region", years="2022")
    rid = list(tools.RESULTS)[-1]
    for y in ("deaths", "deaths_low", "deaths_high", "cfr_pct"):
        assert "is a range" in tools.publish_result.call({"result_id": rid, "chart": "bar", "x": "place", "y": y})
    assert tools.publish_result.call({"result_id": rid, "chart": "bar", "x": "place", "y": "cases"}).startswith("Published")
    assert tools.publish_result.call({"result_id": rid, "chart": "table"}).startswith("Published")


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
