from pathlib import Path

import numpy as np
import resfo

from ccs_scripts.aggregate import grid3d_co2_mass_map


def adapt_reek_grid_for_co2_mass_map_test(new_unrst_file: Path):
    """
    Adds the necessary properties to reek grid to make it usable for
    test_co2_mass_map_reek_grid, and writes the result to new_unrst_file
    """
    reek_unrstfile = (
        Path(__file__).absolute().parent
        / "data"
        / "reek"
        / "eclipse"
        / "model"
        / "2_R001_REEK-0.UNRST"
    )
    records = resfo.read(reek_unrstfile)
    sgas_values = [
        np.asarray(values) for keyword, values in records if keyword.strip() == "SGAS"
    ]

    patched_records = []
    report_index = 0

    for keyword, values in records:
        patched_records.append((keyword, values))

        if keyword.strip() == "SEQNUM":
            sgas = sgas_values[report_index]
            patched_records.extend(
                [
                    ("AMFG    ", sgas * np.float32(0.02)),
                    ("YMFG    ", np.full_like(sgas, 0.99)),
                    ("DGAS    ", np.full_like(sgas, 100)),
                    ("DWAT    ", np.full_like(sgas, 1000)),
                ]
            )
            report_index += 1

    # The auxilliary properties needs to be written to the correct seqnum section
    # of the file, so we re-write the entire unrst file, and inject the properties
    # at the correct place.
    resfo.write(str(new_unrst_file), patched_records)


def test_co2_mass_map_reek_grid(tmp_path):
    """
    Test CO2 mass maps generation, with eclipse Reek data
    """
    patched_unrst_file = tmp_path / "2_R001_REEK-0-mass-maps.UNRST"
    adapt_reek_grid_for_co2_mass_map_test(patched_unrst_file)
    base_config = (
        Path(__file__).absolute().parent / "yaml" / "config_co2_mass_map_reek.yml"
    )
    config = tmp_path / "config_co2_mass_map_reek.yml"
    config.write_text(
        base_config.read_text().replace(
            "$eclroot-mass-maps.UNRST", str(patched_unrst_file)
        )
    )
    result = tmp_path / "mass_map"
    result.mkdir()
    grid3d_co2_mass_map.main(
        [
            "--config_co2_mass_map",
            str(config),
            "--mapfolder",
            str(result),
            "--gridfolder",
            str(result / "3d"),
        ]
    )
    assert (result / "all--co2_mass_gas_phase--20010801.gri").exists()
    assert (result / "all--co2_mass_dissolved_water_phase--20010801.gri").exists()
    assert (result / "all--co2_mass_total--20010801.gri").exists()


def test_co2_mass_map_residual_trapping_cirrus(tmp_path):
    """
    Test CO2 mass maps, with synthetic_case cirrus data
    """
    result = tmp_path
    grid3d_co2_mass_map.main(
        [
            "--config_co2_mass_map",
            str(
                Path(__file__).absolute().parent
                / "yaml"
                / "config_co2_mass_map_cirrus.yml"
            ),
            "--mapfolder",
            str(result),
            "--gridfolder",
            str(result / "3d"),
        ]
    )
    assert (result / "all--co2_mass_free_gas_phase--23000101.gri").exists()
    assert (result / "all--co2_mass_trapped_gas_phase--23000101.gri").exists()
    assert not (result / "all--co2_mass_total--23000101.gri").exists()
