import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xtgeo
import yaml

from ccs_scripts.aggregate import grid3d_aggregate_map, grid3d_co2_mass_map
from ccs_scripts.aggregate._config import (
    AggregationMethod,
    CO2MassSettings,
    ComputeSettings,
    Input,
    MapSettings,
    Output,
    Property,
    RootConfig,
    Zonation,
)
from ccs_scripts.aggregate._parser import parse_yaml
from ccs_scripts.co2_plume_area import co2_plume_area
from ccs_scripts.utils.fmu_export import (
    CO2_MASS_GRID_NAME,
    TABLE_INDEX_CONTAINMENT,
    _tag_for,
    export_table,
)
from ccs_scripts.utils.utils import ExportFormat, add_tagname_argument
from tests.test_co2_mass_maps import adapt_reek_grid_for_co2_mass_map_test

# Schema-valid GlobalConfiguration (masterdata.smda, model, access.asset) -
# fmu-dataio auto-discovers this by path convention
# (fmuconfig/output/global_variables.yml, two levels above the runpath).
_GLOBAL_VARIABLES = """
model:
  name: CCS-Sandbox
  revision: "0.0.1"

masterdata:
  smda:
    coordinate_system:
      identifier: ST_WGS84_UTM37N_P32637
      uuid: b6b5997a-84bf-44fc-a6e3-73d8d93e8f4f
    country:
      - identifier: Norway
        uuid: 63f46c9f-f83c-4632-bf0f-23b5b4e18a19
    discovery:
      - short_identifier: CcsSandboxDiscovery
        uuid: 33cd952b-a07d-4ebd-9bad-01cf2da4f1bb
    field:
      - identifier: CcsSandboxField
        uuid: ce3de93f-5282-44f7-bd20-4a09982e92e6
    stratigraphic_column:
      identifier: CCS_SANDBOX_2026
      uuid: ce3de93f-5282-44f7-bd20-4a09982e92e6

access:
  asset:
    name: CCS-Sandbox
  classification: internal
"""

# Stand-in for the file fmu-dataio's own WF_CREATE_CASE_METADATA ERT workflow
# writes at PRE_SIMULATION. Without this file, ExportData exports data fine but
# silently produces no `fmu:` metadata block (no error) - see HANDOFF.md.
_FMU_CASE_METADATA = """
class: case
masterdata:
  smda:
    coordinate_system:
      identifier: ST_WGS84_UTM37N_P32637
      uuid: b6b5997a-84bf-44fc-a6e3-73d8d93e8f4f
    country:
      - identifier: Norway
        uuid: 63f46c9f-f83c-4632-bf0f-23b5b4e18a19
    discovery:
      - short_identifier: CcsSandboxDiscovery
        uuid: 33cd952b-a07d-4ebd-9bad-01cf2da4f1bb
    field:
      - identifier: CcsSandboxField
        uuid: ce3de93f-5282-44f7-bd20-4a09982e92e6
    stratigraphic_column:
      identifier: CCS_SANDBOX_2026
      uuid: ce3de93f-5282-44f7-bd20-4a09982e92e6
tracklog:
  - datetime: "2026-08-20T00:00:00Z"
    event: created
    user:
      id: pytest
source: fmu
version: "0.24.0"
fmu:
  case:
    name: ccs-scripts-fmu-export-test
    user:
      id: pytest
    uuid: d01f2fd2-3dbe-4b2a-a7ae-f12d6fd2cbab
  model:
    name: CCS-Sandbox
    revision: "0.0.1"
access:
  asset:
    name: CCS-Sandbox
  classification: internal
"""


@pytest.fixture
def fmu_case_runpath(tmp_path):
    """
    Build a minimal but real FMU case directory tree, shaped exactly like what
    ERT produces: <case>/realization-0/iter-0 as the runpath, with
    fmuconfig/output/global_variables.yml and share/metadata/fmu_case.yml at
    the case root. Ported from the hand-built ERT case validated in
    ~/Documents/ccs-fmu-test/.
    """
    case_dir = tmp_path / "case"
    runpath = case_dir / "realization-0" / "iter-0"
    runpath.mkdir(parents=True)

    global_config_dir = case_dir / "fmuconfig" / "output"
    global_config_dir.mkdir(parents=True)
    (global_config_dir / "global_variables.yml").write_text(_GLOBAL_VARIABLES)

    case_metadata_dir = case_dir / "share" / "metadata"
    case_metadata_dir.mkdir(parents=True)
    (case_metadata_dir / "fmu_case.yml").write_text(_FMU_CASE_METADATA)

    return runpath


def test_real_aggregate_map_exports_with_fmu_metadata(fmu_case_runpath, monkeypatch):
    """
    A real ccs-scripts aggregate map (REEK SWAT, not a synthetic dummy surface)
    exported through fmu-dataio (default mapfolder), run from inside a genuine
    ERT-shaped runpath, must produce a .gri file plus valid FMU metadata with a
    populated `fmu:` block (realization/case identity) - not just a metadata
    file with masterdata/access and nothing else, which is what you get
    without the case metadata / ERT env vars set up correctly.
    """
    repo_root = Path(__file__).resolve().parents[1]
    grid_file = str(repo_root / "tests" / "data" / "reek_3d_maps" / "REEK.EGRID")
    unrst_file = str(repo_root / "tests" / "data" / "reek_3d_maps" / "REEK.UNRST")

    # Mimics the env vars ERT itself sets for a forward model step
    # (fmu.dataio._runcontext.FMUEnvironment.from_env).
    monkeypatch.setenv("_ERT_RUNPATH", str(fmu_case_runpath))
    monkeypatch.setenv("_ERT_REALIZATION_NUMBER", "0")
    monkeypatch.setenv("_ERT_ITERATION_NUMBER", "0")
    monkeypatch.chdir(fmu_case_runpath)

    output = Output()
    assert output.mapfolder == ExportFormat.FMU_DATAIO
    plot_dir = fmu_case_runpath / "plots"
    plot_dir.mkdir()
    output.plotfolder = str(plot_dir)
    input_ = Input(
        grid=grid_file,
        properties=[Property(source=unrst_file, name="SWAT", lower_threshold=1e-12)],
        dates=["20030101"],
    )

    grid3d_aggregate_map.generate_maps(
        input_,
        Zonation(),
        ComputeSettings(zone=False),
        MapSettings(),
        output,
    )

    maps_dir = fmu_case_runpath / "share" / "results" / "maps"
    exported = list(maps_dir.glob("*.gri"))
    assert (
        len(exported) == 1
    ), f"expected exactly one exported surface, found {exported}"

    metadata_files = list(maps_dir.glob(".*.gri.yml"))
    assert (
        len(metadata_files) == 1
    ), f"expected exactly one metadata file, found {metadata_files}"
    metadata = yaml.safe_load(metadata_files[0].read_text())

    assert metadata["data"]["content"] == "property"
    assert metadata["data"]["name"] == "all"
    assert metadata["data"]["tagname"] == "max_swat"
    assert metadata["fmu"]["realization"]["id"] == 0
    assert metadata["fmu"]["realization"]["name"] == "realization-0"
    assert metadata["fmu"]["iteration"]["id"] == 0
    assert metadata["fmu"]["case"]["name"] == "ccs-scripts-fmu-export-test"

    # The plot folder is used also with fmu-dataio, with plain (non-fmu) names
    assert [p.name for p in plot_dir.iterdir()] == ["all--max_swat--20030101.png"]


def test_co2_mass_3d_grids_export_with_fmu_metadata(
    fmu_case_runpath, monkeypatch, tmp_path
):
    """
    With gridfolder "fmu-dataio" the CO2 mass 3D grids are exported as ROFF files
    with FMU metadata: the grid once, and one property per phase and date, each
    linked to the grid (which is how the properties of a grid are found).
    """
    reek_model = Path(__file__).resolve().parent / "data" / "reek" / "eclipse" / "model"
    patched_unrst_file = tmp_path / "2_R001_REEK-0-mass-maps.UNRST"
    adapt_reek_grid_for_co2_mass_map_test(patched_unrst_file)

    monkeypatch.setenv("_ERT_RUNPATH", str(fmu_case_runpath))
    monkeypatch.setenv("_ERT_REALIZATION_NUMBER", "0")
    monkeypatch.setenv("_ERT_ITERATION_NUMBER", "0")
    monkeypatch.chdir(fmu_case_runpath)

    config = RootConfig(
        input=Input(grid=str(reek_model / "2_R001_REEK-0.EGRID")),
        output=Output(gridfolder=ExportFormat.FMU_DATAIO),
        computesettings=ComputeSettings(
            aggregation=AggregationMethod.DISTRIBUTE,
            zone=False,
        ),
        co2_mass_settings=CO2MassSettings(
            unrst_source=str(patched_unrst_file),
            init_source=str(reek_model / "2_R001_REEK-0.INIT"),
        ),
    )
    grid3d_co2_mass_map.generate_co2_mass_maps(config)

    grids_dir = fmu_case_runpath / "share" / "results" / "grids"

    def _metadata(path: Path) -> dict:
        return yaml.safe_load((path.parent / f".{path.name}.yml").read_text())

    grid_file = grids_dir / f"{CO2_MASS_GRID_NAME}.roff"
    grid_metadata = _metadata(grid_file)
    assert grid_metadata["class"] == "cpgrid"
    assert grid_metadata["data"]["name"] == CO2_MASS_GRID_NAME

    # 4 dates, 3 properties per date:
    property_files = list(grids_dir.glob(f"{CO2_MASS_GRID_NAME}--*.roff"))
    assert len(property_files) == 4 * 3

    def _property_file(name: str) -> Path:
        return grids_dir / f"{CO2_MASS_GRID_NAME}--{name}--20010801.roff"

    metadata = _metadata(_property_file("co2_mass_total"))
    assert metadata["class"] == "cpgrid_property"
    assert metadata["data"]["name"] == "co2_mass_total"
    assert metadata["data"]["unit"] == "tons"
    assert metadata["data"]["time"]["t0"]["value"].startswith("2001-08-01")
    assert metadata["data"]["geometry"] == {
        "name": CO2_MASS_GRID_NAME,
        "relative_path": grid_metadata["file"]["relative_path"],
    }
    assert metadata["fmu"]["realization"]["id"] == 0

    grid = xtgeo.grid_from_file(grid_file)
    total, dissolved, gas = (
        xtgeo.gridproperty_from_file(_property_file(name), fformat="roff").values
        for name in (
            "co2_mass_total",
            "co2_mass_dissolved_water_phase",
            "co2_mass_gas_phase",
        )
    )
    assert total.shape == grid.dimensions
    assert np.ma.count_masked(total) == grid.ntotal - grid.nactive
    assert total.sum() > 0
    np.testing.assert_allclose(total, dissolved + gas, rtol=1e-5, atol=1e-6)


def test_containment_table_exports_with_explicit_table_index(
    fmu_case_runpath, monkeypatch
):
    """
    Tables are exported with content co2_migration, which has no standard table
    index in fmu-dataio, so the agreed index columns must be in the metadata.
    """
    monkeypatch.setenv("_ERT_RUNPATH", str(fmu_case_runpath))
    monkeypatch.setenv("_ERT_REALIZATION_NUMBER", "0")
    monkeypatch.setenv("_ERT_ITERATION_NUMBER", "0")
    monkeypatch.chdir(fmu_case_runpath)

    table = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-01"],
            "amount": [0.0, 1.0],
            "phase": ["total", "gas"],
            "containment": ["total", "contained"],
            "zone": ["all", "all"],
            "region": ["all", "all"],
            "plume_group": ["all", "all"],
        }
    )
    path = Path(
        export_table(table, name="plume_mass", table_index=TABLE_INDEX_CONTAINMENT)
    )

    metadata = yaml.safe_load((path.parent / f".{path.name}.yml").read_text())
    assert metadata["data"]["content"] == "co2_migration"
    assert metadata["data"]["table_index"] == TABLE_INDEX_CONTAINMENT
    assert list(pd.read_csv(path).columns) == list(table.columns)


def test_plume_area_fmu_dataio_name_ignores_output_csv(fmu_case_runpath, monkeypatch):
    """
    With fmu-dataio the table name is fixed, so a custom --output_csv
    neither renames the export nor writes the csv file.
    """
    monkeypatch.setenv("_ERT_RUNPATH", str(fmu_case_runpath))
    monkeypatch.setenv("_ERT_REALIZATION_NUMBER", "0")
    monkeypatch.setenv("_ERT_ITERATION_NUMBER", "0")
    monkeypatch.chdir(fmu_case_runpath)

    input_path = Path(__file__).resolve().parent / "testdata_co2_plume" / "surfaces"
    custom_csv = fmu_case_runpath / "custom_name.csv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "co2_plume_area",
            str(input_path),
            "--output_csv",
            str(custom_csv),
            "--export_format",
            "fmu-dataio",
        ],
    )
    assert co2_plume_area.main() == 0

    tables_dir = fmu_case_runpath / "share" / "results" / "tables"
    metadata_files = list(tables_dir.glob(".*.yml"))
    assert len(metadata_files) == 1
    metadata = yaml.safe_load(metadata_files[0].read_text())
    assert metadata["data"]["name"] == "plume_area"
    assert not custom_csv.exists()


def test_plume_area_fmu_dataio_with_tagname(fmu_case_runpath, monkeypatch):
    """--tagname goes into the metadata and the file name of the export."""
    monkeypatch.setenv("_ERT_RUNPATH", str(fmu_case_runpath))
    monkeypatch.setenv("_ERT_REALIZATION_NUMBER", "0")
    monkeypatch.setenv("_ERT_ITERATION_NUMBER", "0")
    monkeypatch.chdir(fmu_case_runpath)

    input_path = Path(__file__).resolve().parent / "testdata_co2_plume" / "surfaces"
    monkeypatch.setattr(
        "sys.argv",
        [
            "co2_plume_area",
            str(input_path),
            "--export_format",
            "fmu-dataio",
            "--tagname",
            "Run_B",
        ],
    )
    assert co2_plume_area.main() == 0

    tables_dir = fmu_case_runpath / "share" / "results" / "tables"
    exported = tables_dir / "plume_area--run_b.csv"
    assert exported.exists()
    metadata = yaml.safe_load((tables_dir / f".{exported.name}.yml").read_text())
    assert metadata["data"]["name"] == "plume_area"
    assert metadata["data"]["tagname"] == "Run_B"


@pytest.mark.parametrize("tagname", ["a--b", "a/b", "a b", "a.b"])
def test_invalid_tagname_is_rejected(tagname):
    parser = argparse.ArgumentParser()
    add_tagname_argument(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--tagname", tagname])


@pytest.mark.parametrize(
    "property_key, expected_unit",
    [
        ("co2_mass_total", "tons"),
        ("max_co2_mass_gas_phase", "tons"),
        ("MigrationTime_co2_mass_total", "years"),
        ("migrationtime_sgas", "years"),
        ("min_MigrationTime_SGAS", "years"),
        ("SGAS", ""),
        ("AMFG", ""),
    ],
)
def test_surface_unit_for_property(property_key, expected_unit):
    assert _tag_for(property_key).unit == expected_unit


@pytest.mark.parametrize(
    "output_section, expected_mapfolder",
    [
        ("", "fmu-dataio"),
        ("output:\n  replace_masked_with_zero: no\n", "fmu-dataio"),
        ("output:\n  mapfolder: fmu-dataio\n", "fmu-dataio"),
        ("output:\n  mapfolder: some/folder\n", "some/folder"),
    ],
)
def test_aggregate_mapfolder_default(tmp_path, output_section, expected_mapfolder):
    """As in grid3d-maps: mapfolder 'fmu-dataio' (default) selects fmu-dataio."""
    cfg = tmp_path / "config.yml"
    cfg.write_text(
        "input:\n  grid: dummy.EGRID\n  properties:\n"
        "    - source: dummy.UNRST\n      name: SWAT\n" + output_section
    )
    config = parse_yaml(str(cfg), None, None, None, None, {}, "aggregate")
    assert config.output.mapfolder == expected_mapfolder


def test_aggregate_mapfolder_cli_override(tmp_path):
    cfg = tmp_path / "config.yml"
    cfg.write_text(
        "input:\n  grid: dummy.EGRID\n  properties:\n"
        "    - source: dummy.UNRST\n      name: SWAT\n"
    )
    config = parse_yaml(str(cfg), "maps", None, None, None, {}, "aggregate")
    assert config.output.mapfolder == "maps"
