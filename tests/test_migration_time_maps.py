from pathlib import Path

import pytest
import xtgeo

from ccs_scripts.aggregate import grid3d_migration_time


def test_migration_time1(tmp_path):
    result = tmp_path
    grid3d_migration_time.main(
        [
            "--config_migtime",
            "tests/yaml/config_migration_time1.yml",
            "--mapfolder",
            str(result),
        ]
    )

    swat = xtgeo.surface_from_file(result / "all--migrationtime_swat.gri")
    assert swat.values.max() == pytest.approx(3.08767, abs=0.001)


def test_migration_time2(tmp_path):
    result = tmp_path
    grid3d_migration_time.main(
        [
            "--config_migtime",
            "tests/yaml/config_migration_time2.yml",
            "--mapfolder",
            str(result),
        ]
    )
    assert (result / "lower_zone--migrationtime_swat.gri").is_file()
    assert not (result / "all--migrationtime_swat.gri").is_file()


def test_migration_time_first_injection_year(tmp_path):
    default_result = tmp_path / "default"
    shifted_result = tmp_path / "first_injection_year"
    shifted_config = tmp_path / "config_migration_time_first_injection_year.yml"
    default_result.mkdir()
    shifted_result.mkdir()
    base_config = Path("tests/yaml/config_migration_time1.yml")
    shifted_config.write_text(
        base_config.read_text(encoding="utf-8")
        + "\n"
        + "migration_time_settings:\n"
        + "  first_injection_year: 2001\n",
        encoding="utf-8",
    )
    grid3d_migration_time.main(
        [
            "--config_migtime",
            str(base_config),
            "--mapfolder",
            str(default_result),
        ]
    )
    grid3d_migration_time.main(
        [
            "--config_migtime",
            str(shifted_config),
            "--mapfolder",
            str(shifted_result),
        ]
    )
    default_swat = xtgeo.surface_from_file(
        default_result / "all--migrationtime_swat.gri"
    )
    shifted_swat = xtgeo.surface_from_file(
        shifted_result / "all--migrationtime_swat.gri"
    )
    assert default_swat.values.max() == pytest.approx(3.08767, abs=0.001)
    assert shifted_swat.values.max() == pytest.approx(2.0, abs=0.001)
    assert shifted_swat.values.max() < default_swat.values.max()
