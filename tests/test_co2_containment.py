from pathlib import Path

import numpy as np
import pandas
import pytest
import shapely.geometry

from ccs_scripts.co2_containment.co2_calculation import (
    Co2Data,
    Co2DataAtTimeStep,
    _calculate_co2_data_from_source_data,
)
from ccs_scripts.co2_containment.co2_containment import main
from ccs_scripts.co2_containment.containment_calculation import calculate_containment
from ccs_scripts.co2_containment.input import CalculationType, GasSplitInfo
from ccs_scripts.co2_containment.output import export_results
from ccs_scripts.co2_containment.source_data import SourceData
from ccs_scripts.utils.case_type import Scenario
from ccs_scripts.utils.utils import ExportFormat

REGION_PROPERTY = "FIPREG"


def _simple_cube_grid():
    """
    Create simple cube grid
    """
    dims = (13, 17, 19)
    m_x, m_y, m_z = np.meshgrid(
        np.linspace(-1, 1, dims[0]),
        np.linspace(-1, 1, dims[1]),
        np.linspace(-1, 1, dims[2]),
        indexing="ij",
    )
    dates = [f"{d}0101" for d in range(2030, 2050)]
    dists = np.sqrt(m_x**2 + m_y**2 + m_z**2)
    gas_saturations = {}
    for count, date in enumerate(dates):
        gas_saturations[date] = np.maximum(
            np.exp(-3 * (dists.flatten() / ((count + 1) / len(dates))) ** 2) - 0.05, 0.0
        )
    size = np.prod(dims)
    return SourceData(
        m_x.flatten(),
        m_y.flatten(),
        active_cells=np.ones(dims, dtype=bool),
        PORV={date: np.ones(size) * 0.3 for date in dates},
        VOL={date: np.ones(size) * (8 / size) for date in dates},
        DATES=dates,
        DWAT={date: np.ones(size) * 1000.0 for date in dates},
        SWAT={date: 1 - value for date, value in gas_saturations.items()},
        SGAS=gas_saturations,
        DGAS={date: np.ones(size) * 100.0 for date in dates},
        AMFG={
            date: np.ones(size) * 0.02 * value
            for date, value in gas_saturations.items()
        },
        YMFG={date: np.ones(size) * 0.99 for date in dates},
    )


def _simple_cube_grid_eclipse():
    """
    Create simple cube grid, eclipse properties
    """
    dims = (13, 17, 19)
    m_x, m_y, m_z = np.meshgrid(
        np.linspace(-1, 1, dims[0]),
        np.linspace(-1, 1, dims[1]),
        np.linspace(-1, 1, dims[2]),
        indexing="ij",
    )
    dates = [f"{d}0101" for d in range(2030, 2050)]
    dists = np.sqrt(m_x**2 + m_y**2 + m_z**2)
    gas_saturations = {}
    for count, date in enumerate(dates):
        gas_saturations[date] = np.maximum(
            np.exp(-3 * (dists.flatten() / ((count + 1) / len(dates))) ** 2) - 0.05, 0.0
        )
    size = np.prod(dims)
    return SourceData(
        m_x.flatten(),
        m_y.flatten(),
        active_cells=np.ones(dims, dtype=bool),
        RPORV={date: np.ones(size) * 0.3 for date in dates},
        VOL={date: np.ones(size) * (8 / size) for date in dates},
        DATES=dates,
        BWAT={date: np.ones(size) * 1000.0 for date in dates},
        SWAT={date: 1 - value for date, value in gas_saturations.items()},
        SGAS=gas_saturations,
        BGAS={date: np.ones(size) * 100.0 for date in dates},
        xmfs={
            2: {
                date: np.ones(size) * 0.02 * value
                for date, value in gas_saturations.items()
            }
        },
        ymfs={2: {date: np.ones(size) * 0.99 for date in dates}},
    )


def _simple_poly():
    """
    Create simple polygon
    """
    return shapely.geometry.Polygon(
        np.array(
            [
                [-0.45, -0.38],
                [0.41, -0.39],
                [0.33, 0.76],
                [-0.27, 0.75],
                [-0.45, -0.38],
            ]
        )
    )


def _co2_data_with_all_gas_splits() -> Co2Data:
    zero = np.zeros(1)
    gas = np.full(1, 5.0)

    timestep = Co2DataAtTimeStep(
        date="20300101",
        dis_water_phase=np.ones(1),
        gas_phase=gas,
        dis_oil_phase=zero,
        volume_coverage=zero,
        trapped_gas_phase=zero,
        free_gas_phase=gas,
        moving_gas=gas,
        stationary_gas=zero,
        moving_free_gas=gas,
        stationary_free_gas=zero,
    )
    return Co2Data(
        x_coord=zero,
        y_coord=zero,
        active_cells=np.ones((1, 1, 1), dtype=bool),
        data_list=[timestep],
        units="tons",
        scenario=Scenario.AQUIFER,
    )


@pytest.mark.parametrize(
    ("gas_split_info", "gas_phases", "zero_phases"),
    [
        (GasSplitInfo(), {"gas"}, set()),
        (
            GasSplitInfo(find_stationary_gas=True),
            {"moving_gas", "stationary_gas"},
            {"stationary_gas"},
        ),
        (
            GasSplitInfo(residual_trapping=True),
            {"trapped_gas", "free_gas"},
            {"trapped_gas"},
        ),
        (
            GasSplitInfo(residual_trapping=True, find_stationary_gas=True),
            {"trapped_gas", "moving_free_gas", "stationary_free_gas"},
            {"trapped_gas", "stationary_free_gas"},
        ),
    ],
    ids=[
        "gas",
        "moving-stationary-gas",
        "free-trapped-gas",
        "moving-stationary-free-trapped-gas",
    ],
)
def test_exported_mass_csv_has_disjoint_phases(
    tmp_path: Path,
    gas_split_info: GasSplitInfo,
    gas_phases: set[str],
    zero_phases: set[str],
):
    containment_data = calculate_containment(
        co2_data=_co2_data_with_all_gas_splits(),
        cont_polygon=shapely.geometry.box(-1, -1, 1, 1),
        nogo_polygon=None,
        calc_type=CalculationType.MASS,
        int_to_zone=None,
        int_to_region=None,
        gas_split_info=gas_split_info,
    )
    export_results(
        containment_data,
        "mass",
        str(tmp_path),
        None,
        None,
        gas_split_info,
        readable_output=False,
        export_format=ExportFormat.FILES,
        tagname="",
    )

    result = pandas.read_csv(tmp_path / "plume_mass.csv")

    assert set(result["phase"]) == {
        "total",
        "dissolved_water",
        *gas_phases,
    }

    # Every applicable phase is emitted for all four containment categories.
    assert result.groupby("phase").size().eq(4).all()

    # Applicable zero-valued phases are retained in the CSV.
    for phase in zero_phases:
        assert np.allclose(result.loc[result["phase"] == phase, "amount"], 0.0)


def test_readable_output_written_with_fmu_dataio(tmp_path: Path, monkeypatch):
    """The main table goes through fmu-dataio, the readable file to out_dir."""
    exported_names = []
    monkeypatch.setattr(
        "ccs_scripts.co2_containment.output.export_table",
        lambda table, name, **kwargs: exported_names.append(name) or "",
    )
    containment_data = calculate_containment(
        co2_data=_co2_data_with_all_gas_splits(),
        cont_polygon=shapely.geometry.box(-1, -1, 1, 1),
        nogo_polygon=None,
        calc_type=CalculationType.MASS,
        int_to_zone=None,
        int_to_region=None,
        gas_split_info=GasSplitInfo(),
    )
    export_results(
        containment_data,
        "mass",
        str(tmp_path),
        None,
        None,
        GasSplitInfo(),
        readable_output=True,
        export_format=ExportFormat.FMU_DATAIO,
        tagname="",
    )

    assert exported_names == ["plume_mass"]
    assert [p.name for p in tmp_path.iterdir()] == ["plume_mass_summary_format.csv"]


def test_simple_cube_grid():
    """
    Test simple cube grid. Testing result for last date.
    """
    simple_cube_grid = _simple_cube_grid()

    co2_data = _calculate_co2_data_from_source_data(
        simple_cube_grid,
        CalculationType.MASS,
    )
    assert len(co2_data.data_list) == len(simple_cube_grid.DATES)
    assert co2_data.units == "tons"
    assert co2_data.data_list[-1].date == "20490101"
    assert co2_data.data_list[-1].gas_phase.sum() == pytest.approx(9.585032869548137)
    assert co2_data.data_list[-1].dis_water_phase.sum() == pytest.approx(
        2.834956447728449
    )

    simple_cube_grid_eclipse = _simple_cube_grid_eclipse()

    co2_data_eclipse = _calculate_co2_data_from_source_data(
        simple_cube_grid_eclipse,
        CalculationType.MASS,
    )
    assert len(co2_data_eclipse.data_list) == len(simple_cube_grid_eclipse.DATES)
    assert co2_data_eclipse.units == "tons"
    assert co2_data_eclipse.data_list[-1].date == "20490101"
    assert co2_data_eclipse.data_list[-1].gas_phase.sum() == pytest.approx(
        419.24933771403536
    )
    assert co2_data_eclipse.data_list[-1].dis_water_phase.sum() == pytest.approx(
        51.46854223011175
    )


def test_zoned_simple_cube_grid():
    """
    Create simple cube grid, zoned. Testing result for last date.
    """
    simple_cube_grid = _simple_cube_grid()

    # pylint: disable-next=no-member
    random_state = np.random.RandomState(123)
    zone = random_state.choice([1, 2, 3], size=simple_cube_grid.PORV["20300101"].shape)
    simple_cube_grid.zone = zone
    co2_data = _calculate_co2_data_from_source_data(
        simple_cube_grid,
        CalculationType.MASS,
    )
    assert isinstance(co2_data, Co2Data)
    assert co2_data.data_list[-1].date == "20490101"
    assert co2_data.data_list[-1].gas_phase.sum() == pytest.approx(9.585032869548137)
    assert co2_data.data_list[-1].dis_water_phase.sum() == pytest.approx(
        2.834956447728449
    )


def _get_synthetic_case_paths(case: str, output_dir: Path):
    file_name = ""
    if case == "eclipse":
        file_name = "E_FLT_01-0"
    elif case == "cirrus":
        file_name = "C_FLT_01-0"
    main_path = (
        Path(__file__).parents[1]
        / "tests"
        / "synthetic_model"
        / "realization-0"
        / "iter-0"
    )
    case_path = str(main_path / case / "model" / file_name)
    root_dir = "realization-0/iter-0"
    containment_polygon = str(
        main_path / "share" / "results" / "polygons" / "containment--boundary.csv"
    )
    nogo_polygon = str(
        main_path / "share" / "results" / "polygons" / "nogo--boundary.csv"
    )
    zone_file_path = str(main_path / "rms" / "zone" / "zonation_ecl_map.yml")
    return (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        str(output_dir),
        zone_file_path,
    )


def _sort_dataframe(df: pandas.DataFrame):
    if "zone" in df and "region" in df:
        df = df.sort_values(["date", "zone", "region"])
    elif "zone" in df:
        df = df.sort_values(["date", "zone"])
    elif "region" in df:
        df = df.sort_values(["date", "region"])
    else:
        df = df.sort_values("date")
    return df


def test_synthetic_case_eclipse_mass(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("eclipse", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "mass",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_mass.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0] / "answers" / "containment" / "plume_mass_eclipse.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_eclipse_actual_volume(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("eclipse", tmp_path)

    args = [
        "sys.argv",
        case_path,
        "actual_volume",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_actual_volume.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_actual_volume_eclipse.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_eclipse_cell_volume(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("eclipse", tmp_path)

    args = [
        "sys.argv",
        case_path,
        "cell_volume",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_cell_volume.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_cell_volume_eclipse.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_eclipse_mass_no_zones(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        dummy,
    ) = _get_synthetic_case_paths("eclipse", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "mass",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_mass.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_mass_eclipse_no_zones.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_eclipse_mass_no_regions(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("eclipse", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "mass",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_mass.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_mass_eclipse_no_regions.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_eclipse_mass_no_zones_no_regions(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        dummy,
    ) = _get_synthetic_case_paths("eclipse", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "mass",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_mass.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_mass_eclipse_no_zones_no_regions.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_cirrus_mass(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("cirrus", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "mass",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_mass.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0] / "answers" / "containment" / "plume_mass_cirrus.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_cirrus_actual_volume(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("cirrus", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "actual_volume",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_actual_volume.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_actual_volume_cirrus.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(
        df, df_answer, rtol=0.1
    )  # NBNB-AS: Temp change tolerance, because of difference for numpy 2


def test_synthetic_case_cirrus_cell_volume(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("cirrus", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "cell_volume",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_cell_volume.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_cell_volume_cirrus.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_cirrus_mass_residual_trapping(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("cirrus", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "mass",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
        "--residual_trapping",
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_mass.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_mass_cirrus_residual_trapping.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(df, df_answer)


def test_synthetic_case_cirrus_actual_volume_residual_trapping(mocker, tmp_path):
    (
        case_path,
        root_dir,
        containment_polygon,
        nogo_polygon,
        output_dir,
        zone_file_path,
    ) = _get_synthetic_case_paths("cirrus", tmp_path)
    args = [
        "sys.argv",
        case_path,
        "actual_volume",
        "--root_dir",
        root_dir,
        "--out_dir",
        output_dir,
        "--containment_polygon",
        containment_polygon,
        "--nogo_polygon",
        nogo_polygon,
        "--zonefile",
        zone_file_path,
        "--region_property",
        REGION_PROPERTY,
        "--residual_trapping",
    ]
    mocker.patch(
        "sys.argv",
        args,
    )
    main()

    output_path = str(tmp_path / "plume_actual_volume.csv")
    df = pandas.read_csv(output_path)

    answer_file = str(
        Path(__file__).parents[0]
        / "answers"
        / "containment"
        / "plume_actual_volume_cirrus_residual_trapping.csv"
    )
    df_answer = pandas.read_csv(answer_file)

    df = _sort_dataframe(df)
    df_answer = _sort_dataframe(df_answer)
    pandas.testing.assert_frame_equal(
        df, df_answer, rtol=0.1
    )  # NBNB-AS: Temp change tolerance, because of difference for numpy 2
