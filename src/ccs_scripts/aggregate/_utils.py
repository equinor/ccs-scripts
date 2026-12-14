import logging
import os

from ccs_scripts.aggregate._config import MapSettings, RootConfig
from ccs_scripts.utils.utils import log_input_banner


def log_input_configuration(config_: RootConfig, map_type: str = "aggregate") -> None:
    col1 = 37
    map_name = ""
    if map_type == "aggregate":
        map_name = "Aggregate maps"
    elif map_type == "migration_time":
        map_name = "Migration time maps"
    elif map_type == "co2_mass":
        map_name = "CO2 mass maps"
    log_input_banner(
        script=__file__,
        calculation=map_name,
        is_dev_version=True,
        col_width=col1,
    )

    if map_type == "co2_mass":
        logging.info(f"\n{'Unit':<{col1}} : tons")

    logging.info("\nInput configuration:")
    logging.info(f"{'  Grid file':<{col1}} : {config_.input.grid}")
    if not os.path.isabs(config_.input.grid):
        logging.info(
            f"{'    => Absolute path':<{col1}} : "
            f"{os.path.abspath(config_.input.grid)}"
        )
    if map_type != "co2_mass":
        logging.info("  Properties:")
        if config_.input.properties is None:
            logging.info("    No properties specified")
        else:
            for p in config_.input.properties:
                logging.info(f"{'    - Name':<{col1}} : {p.name}")
                logging.info(
                    f"{'      Source':<{col1}} : "
                    f"{p.source if p.source is not None else '-'}"
                )
                logging.info(
                    f"{'      Lower threshold':<{col1}} : "
                    f"{p.lower_threshold if p.lower_threshold is not None else '-'}"
                )
    if len(config_.input.dates) > 0:
        logging.info(f"{'  Dates':<{col1}} : {', '.join(config_.input.dates)}")
    else:
        logging.info(f"{'  Dates':<{col1}} : - (not specified => using all dates)")

    op = config_.output
    logging.info("\nOutput configuration:")
    logging.info(f"{'  Map folder':<{col1}} : {op.mapfolder}")
    if not os.path.isabs(op.mapfolder):
        logging.info(
            f"{'    => Absolute path':<{col1}} : " f"{os.path.abspath(op.mapfolder)}"
        )
    if op.plotfolder is not None:
        logging.info(f"{'  Plot folder':<{col1}} : {op.plotfolder}")
        if not os.path.isabs(op.plotfolder):
            logging.info(
                f"{'    => Absolute path':<{col1}} : "
                f"{os.path.abspath(op.plotfolder)}"
            )
    else:
        logging.info(f"{'  Plot folder':<{col1}} : - (plot export not selected)")

    if map_type == "co2_mass":
        if op.gridfolder is not None:
            logging.info(f"{'  Grid folder':<{col1}} : {op.gridfolder}")
            if not os.path.isabs(op.gridfolder):
                logging.info(
                    f"{'    => Absolute path':<{col1}} : "
                    f"{os.path.abspath(op.gridfolder)}"
                )
        else:
            logging.info(
                f"{'  Grid folder':<{col1}} : - "
                f"(not specified, so temp exported 3D grid files will be deleted)"
            )
    else:
        logging.info(f"{'  Grid folder':<{col1}} : - (only relevant for co2 mass maps)")
    logging.info(
        f"{'  Use lower case in file names':<{col1}} : {_bool_str(op.lowercase)}"
    )
    logging.info(
        f"{'  Module/method for 2D plots':<{col1}} : "
        f"{'plotly library' if op.use_plotly else 'quickplot from xtgeoviz'}"
    )
    logging.info(
        f"{'  Add tag to file name for aggr. maps':<{col1}} : "
        f"{_bool_str(op.aggregation_tag)}"
    )
    logging.info(
        f"{'  Replace masked values with zeros':<{col1}} : "
        f"{_bool_str(op.replace_masked_with_zero)}"
    )

    logging.info("\nComputation configuration:")
    logging.info(
        f"{'  Aggregation method':<{col1}} : {config_.computesettings.aggregation.name}"
    )
    logging.info(
        f"{'  Weight by dz':<{col1}} : "
        f"{_bool_str(config_.computesettings.weight_by_dz)}"
    )
    logging.info(
        f"{'  Make maps for full grid (all zones)':<{col1}} : "
        f"{_bool_str(config_.computesettings.all)}"
    )
    logging.info(
        f"{'  Make maps per zone':<{col1}} : "
        f"{_bool_str(config_.computesettings.zone)}"
    )
    logging.info(
        f"{'  Calculate aggregate maps':<{col1}} : "
        f"{_bool_str(config_.computesettings.aggregate_map)}"
    )
    logging.info(
        f"{'  Calculate indicator maps':<{col1}} : "
        f"{_bool_str(config_.computesettings.indicator_map)}"
    )

    zon = config_.zonation
    logging.info("\nZonation configuration:")
    if not config_.computesettings.zone:
        logging.info(
            "(Note that these are not used since zone "
            "in computesettings is set to 'no')"
        )
    logging.info("  Z-property:")
    if zon.zproperty is None:
        logging.info("    No z-property specified")
    else:
        logging.info(f"{'    Source':<{col1}} : {zon.zproperty.source}")
        if not os.path.isabs(zon.zproperty.source):
            logging.info(
                f"{'      => Absolute path':<{col1}} : "
                f"{os.path.abspath(zon.zproperty.source)}"
            )
        logging.info(
            f"{'    Name':<{col1}} : "
            f"{zon.zproperty.name if zon.zproperty.name is not None else '-'}"
        )
        logging.info("    Zones:")
        zones = zon.zproperty.zones
        if len(zones) == 0:
            logging.info("      No zones specified")
        else:
            for z in zones:
                for i, (k, v) in enumerate(z.items()):
                    if i == 0:
                        logging.info(f"{f'      - {k}':<{col1}} : {v}")
                    else:
                        logging.info(f"{f'        {k}':<{col1}} : {v}")
    logging.info("  Z-ranges:")
    if len(zon.zranges) == 0:
        logging.info("    No z-ranges specified")
    else:
        for zr in zon.zranges:
            for i, (key, v2) in enumerate(zr.items()):
                if i == 0:
                    logging.info(f"{f'    - {key}':<{col1}} : {v2}")
                else:
                    logging.info(f"{f'      {key}':<{col1}} : {v2}")

    logging.info("\nMap configuration:")
    ms = config_.mapsettings
    if ms.templatefile is not None:
        logging.info("  Using template file (Option 1)")
    elif ms.xori is not None:
        logging.info("  Will use Option 2 since no template file has been specified")
    else:
        logging.info(
            "  Neither template file nor Origo x (etc) is specified,"
            " so will use pixel-to-cell-size ratio (Option 3)"
        )
    logging.info("  Option 1:")
    logging.info(
        f"{'    Template file':<{col1}} : "
        f"{ms.templatefile if ms.templatefile is not None else '- (not specified)'}"
    )
    if ms.templatefile is not None and not os.path.isabs(ms.templatefile):
        logging.info(
            f"{'      => Absolute path':<{col1}} : "
            f"{os.path.abspath(ms.templatefile)}"
        )
    logging.info("  Option 2:")
    logging.info(f"{'    Origo x':<{col1}} : {ms.xori if ms.xori is not None else '-'}")
    logging.info(f"{'    Origo y':<{col1}} : {ms.yori if ms.yori is not None else '-'}")
    logging.info(
        f"{'    Increment x':<{col1}} : {ms.xinc if ms.xinc is not None else '-'}"
    )
    logging.info(
        f"{'    Increment y':<{col1}} : {ms.yinc if ms.yinc is not None else '-'}"
    )
    logging.info(
        f"{'    Number of columns (x)':<{col1}} : "
        f"{ms.ncol if ms.ncol is not None else '-'}"
    )
    logging.info(
        f"{'    Number of rows (y)':<{col1}} : "
        f"{ms.nrow if ms.nrow is not None else '-'}"
    )
    if ms.xinc is not None and ms.ncol is not None:
        logging.info(f"{'    => Size x-direction':<{col1}} : {ms.xinc * ms.ncol}")
    if ms.yinc is not None and ms.nrow is not None:
        logging.info(f"{'    => Size y-direction':<{col1}} : {ms.yinc * ms.nrow}")
    logging.info("  Option 3:")
    logging.info(f"{'    Pixel-to-cell-size ratio':<{col1}} : {ms.pixel_to_cell_ratio}")

    if map_type == "aggregate":
        logging.info(
            "\nLGR maps (in the map folder, named lgr-<LGR name>-all--<property>...):"
        )
        if not config_.lgr_maps:
            logging.info(f"{'  - LGRs':<{col1}} : none ('lgr_settings: no')")
        else:
            inherited = MapSettings(pixel_to_cell_ratio=ms.pixel_to_cell_ratio)
            logging.info(f"{'  - LGRs':<{col1}} : all LGRs in the grid")
            logging.info(
                f"{'    Map settings':<{col1}} : {_map_settings_str(inherited)}"
            )
            for lgr in config_.lgr_settings:
                if lgr.mapsettings is None:
                    continue
                logging.info(f"{'  - LGR':<{col1}} : {lgr.name}")
                logging.info(
                    f"{'    Map settings':<{col1}} : "
                    f"{_map_settings_str(lgr.mapsettings)}"
                )

    cms = config_.co2_mass_settings
    if map_type == "co2_mass" and cms is not None:
        logging.info("\nCO2 mass configuration:")
        logging.info(f"{'  UNRST source':<{col1}} : {cms.unrst_source}")
        if not os.path.isabs(cms.unrst_source):
            logging.info(
                f"{'    => Absolute path':<{col1}} : "
                f"{os.path.abspath(cms.unrst_source)}"
            )
        logging.info(f"{'  INIT source':<{col1}} : {cms.init_source}")
        if not os.path.isabs(cms.init_source):
            logging.info(
                f"{'    => Absolute path':<{col1}} : "
                f"{os.path.abspath(cms.init_source)}"
            )
        txt = "(not specified => calculating all maps)"
        logging.info(
            f"{'  Maps to calculate':<{col1}} : "
            f"{cms.maps if cms.maps is not None else f'- {txt}'}"
        )
        logging.info(
            f"{'  Include residual trapping':<{col1}} : "
            f"{_bool_str(cms.residual_trapping)}"
        )
        logging.info(
            f"{'  Calculate migration time map':<{col1}} : "
            f"{_bool_str(cms.calculate_migration_time_map)}"
        )
        if cms.calculate_migration_time_map:
            threshold_text = (
                cms.migration_time_threshold
                if cms.migration_time_threshold is not None
                else "- (will be calculated automatically)"
            )
            logging.info(
                f"{'  Migration time threshold (tons)':<{col1}} : " f"{threshold_text}"
            )


def _bool_str(value: bool):
    return "yes" if value else "no"


def _map_settings_str(ms: MapSettings) -> str:
    if ms.templatefile is not None:
        return f"template file {ms.templatefile}"
    if ms.xori is not None:
        return "origo, increments and size as specified"
    return f"pixel-to-cell-size ratio {ms.pixel_to_cell_ratio}"
