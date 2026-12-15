#!/usr/bin/env python
import logging
import sys
from typing import List, Optional, Tuple

import numpy as np
import xtgeo
from xtgeo.common import XTGeoDialog

from ccs_scripts.aggregate import (
    _config,
    _migration_time,
    _parser,
    grid3d_aggregate_map,
)
from ccs_scripts.aggregate._co2_proxies import add_co2_proxy_properties
from ccs_scripts.aggregate._config import DEFAULT_LOWER_THRESHOLD, RootConfig
from ccs_scripts.aggregate._utils import log_input_configuration
from ccs_scripts.aggregate.grid3d_aggregate_map import _distribute_config_property
from ccs_scripts.utils.timer import Timer
from ccs_scripts.utils.utils import format_error, format_warning
from ccs_scripts.utils.xtgeo_logging import setup_xtgeo_logging

setup_xtgeo_logging()

_XTG = XTGeoDialog()

MIGRATION_TIME_PROPERTIES = [
    "AMFG",
    "AMFW",
    "AMFS",
    "YMFG",
    "YMFW",
    "YMFS",
    "XMF1",
    "AMF2",
    "XMF2",
    "XMFS",
    "ZMFS",  # NBNB: Not clear what it is
    "YMF1",
    "YMF2",
    "SGAS",
    "SWAT",
    "SOIL",
]


def _check_config(config_: RootConfig) -> None:
    config_.input.properties = _distribute_config_property(config_.input.properties)
    if config_.computesettings.indicator_map:
        warning_str = (
            "\nWARNING: Indicator maps cannot be calculated for migration time maps. "
            "Changing 'indicator_map' to 'no'."
        )
        logging.warning(format_warning(warning_str))
        config_.computesettings.indicator_map = False
    config_.computesettings.aggregation = _config.AggregationMethod.MIN
    config_.output.aggregation_tag = False
    config_.output.replace_masked_with_zero = False
    config_.computesettings.aggregate_map = True


def _check_threshold(
    lower_threshold: float,
    properties: List[xtgeo.GridProperty],
) -> float:
    min_value_props = min([p.values.min() for p in properties])
    max_value_props = max([p.values.max() for p in properties])
    if lower_threshold < 0:
        if min_value_props >= 0:
            warning_str = "\nWARNING: Specified lower threshold is negative, "
            warning_str += "but no property values are negative."
            warning_str += "\n         => Changing the lower threshold value:"
            warning_str += f"\n            - Specified value: {lower_threshold:>8}"
            lower_threshold = DEFAULT_LOWER_THRESHOLD
            warning_str += f"\n            - Changed to     : {lower_threshold:>8}"
            logging.warning(format_warning(warning_str))
    else:
        if lower_threshold > max_value_props:
            warning_str = "\nWARNING: Specified lower threshold is "
            warning_str += "higher than the maximum property value in the grid."
            warning_str += f"\n         - Specified value       : {lower_threshold:>8}"
            warning_str += (
                f"\n         - Maximum property value: {max_value_props:>8.4f}"
            )
            logging.warning(format_warning(warning_str))
    return lower_threshold


def _log_t_prop(t_prop: xtgeo.GridProperty, prop_name: Optional[str]):
    col1 = 20
    col2 = 8

    n_finite = np.sum(np.isfinite(t_prop.values))
    prop_name = prop_name if prop_name is not None else ""
    logging.info(f"\nSummary of time migration 3D grid property {prop_name}:")
    logging.info(f"{'  - Minimum':<{col1}} : {t_prop.values.min():>{col2}.1f}")
    logging.info(f"{'  - Mean':<{col1}} : {t_prop.values.mean():>{col2}.1f}")
    logging.info(f"{'  - Maximum':<{col1}} : {t_prop.values.max():>{col2}.1f}")
    logging.info(
        f"{'  - # cells with CO2':<{col1}} : "
        f"{n_finite:>{col2}} ({100.0 * n_finite / t_prop.values.size:.1f}%)"
    )


def calculate_migration_time_property(
    properties_files: str,
    property_name: Optional[str],
    lower_threshold: float,
    grid_file: Optional[str],
    dates: List[str],
    first_injection_year: Optional[int],
) -> Tuple[xtgeo.GridProperty, Optional[xtgeo.Grid]]:
    """
    Calculates a 3D migration time property from the provided grid and grid property
    files
    """
    timer = Timer()
    logging.info("\nStart calculating time migration property in 3D grid")
    prop_spec = [_config.Property(source=properties_files, name=property_name)]
    timer.start("read_xtgeo_grid_migration_time")
    grid = None if grid_file is None else xtgeo.grid_from_file(grid_file)
    timer.stop("read_xtgeo_grid_migration_time")
    timer.start("extract_properties_migration_time")
    properties = _parser.extract_properties(
        prop_spec, grid, dates, mask_low_values=False
    )
    timer.stop("extract_properties_migration_time")
    lower_threshold = _check_threshold(lower_threshold, properties)
    grid3d_aggregate_map._log_properties_info(properties)

    timer.start("generate_migration_time_property")
    t_prop = _migration_time.generate_migration_time_property(
        properties, lower_threshold, first_injection_year
    )
    timer.stop("generate_migration_time_property")
    _log_t_prop(t_prop, property_name)

    return t_prop, grid


def migration_time_property_to_map_in_memory(
    config_: RootConfig,
    prop: xtgeo.GridProperty,
    grid: Optional[xtgeo.Grid] = None,
):
    """
    Aggregates a migration time property to a 2D map without writing to disk.
    Passes the property directly in-memory to the aggregation step.
    """
    logging.info("\nStart aggregating time migration property in-memory to 2D map")
    prop.date = None
    config_.input.properties = [_config.Property("in_memory", None, 0)]
    grid3d_aggregate_map.generate_maps(
        config_.input,
        config_.zonation,
        config_.computesettings,
        config_.mapsettings,
        config_.output,
        preloaded_properties=[prop],
        preloaded_grid=grid,
    )


def _init_timer():
    timer = Timer()
    timer.reset_timings()
    timer.code_parts = {
        "read_xtgeo_grid_migration_time": "Read input grid using xtgeo",
        "extract_properties_migration_time": "Extract input properties",
        "generate_migration_time_property": "Generate migration time property",
        "read_xtgeo_grid": "Aggregate: Read grid using xtgeo",
        "extract_properties": "Aggregate: Extract properties from files",
        "aggregate_maps": "Aggregate: Aggregate 3D grid to 2D maps",
        "ndarray_to_regsurfs": "Aggregate: Convert results to xtgeo.RegularSurface",
        "write_surfaces": "Aggregate: Write maps to files",
        "logging": "Various logging",
    }


def generate_from_config(config_: _config.RootConfig):
    _check_config(config_)
    log_input_configuration(config_, map_type="migration_time")
    config_.input.properties = add_co2_proxy_properties(
        config_.input.properties, "migration_time", MIGRATION_TIME_PROPERTIES
    )

    # NBNB-AS: Handle somewhere else?:
    assert config_.input.properties is not None, "Properties must be defined"

    p_spec = []
    if any(x.name in MIGRATION_TIME_PROPERTIES for x in config_.input.properties):
        removed_props = [
            x.name
            for x in config_.input.properties
            if x.name not in MIGRATION_TIME_PROPERTIES
        ]
        p_spec.extend(
            [x for x in config_.input.properties if x.name in MIGRATION_TIME_PROPERTIES]
        )
        if len(removed_props) > 0:
            warning_str = (
                "\nWARNING: Migration time maps are "
                "not supported for these properties: "
                + ", ".join(str(x) for x in removed_props)
            )
            logging.warning(format_warning(warning_str))
    elif any(x.name is None for x in config_.input.properties):
        # For co2 mass properties
        p_spec.extend([x for x in config_.input.properties])
    else:
        error_text = (
            "Migration time maps are not supported for "
            "any of the properties provided: "
        )
        ep = [x.name if x.name is not None else "-" for x in config_.input.properties]
        error_text += f"{', '.join(ep)}"
        raise ValueError(format_error(error_text))

    config_.input.properties = p_spec

    assert (
        config_.migration_time_settings is not None
    ), "Migration time settings must be defined"
    for prop in config_.input.properties:
        assert (
            prop.lower_threshold is not None
        ), "Lower threshold must be defined for migration time maps"
        t_prop, grid = calculate_migration_time_property(
            prop.source,
            prop.name,
            prop.lower_threshold,
            config_.input.grid,
            config_.input.dates,
            config_.migration_time_settings.first_injection_year,
        )
        migration_time_property_to_map_in_memory(config_, t_prop, grid)


def main(arguments=None):
    """
    Calculates a migration time property and aggregates it to a 2D map
    """
    if arguments is None:
        arguments = sys.argv[1:]
    _init_timer()
    timer = Timer()
    timer.start("total")

    config_ = _parser.process_arguments(arguments, map_type="migration_time")
    generate_from_config(config_)

    timer.stop("total")
    timer.report()


if __name__ == "__main__":
    main()
