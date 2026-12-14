import argparse
import datetime
import logging
import os
import pathlib
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import xtgeo
import yaml

from ccs_scripts.aggregate._config import (
    DEFAULT_LOWER_THRESHOLD,
    DEFAULT_LOWER_THRESHOLD_DISSOLVED,
    AggregationMethod,
    CO2MassSettings,
    ComputeSettings,
    Input,
    LgrMapSettings,
    MapSettings,
    MigrationTimeSettings,
    Output,
    Property,
    RootConfig,
    Zonation,
    ZProperty,
)
from ccs_scripts.utils.utils import (
    format_error,
    format_warning,
    replace_default_ert_dummies,
    setup_log_configuration,
    str_to_bool,
)
from ccs_scripts.utils.xtgeo_logging import (
    setup_xtgeo_logging,
    suppress_xtgeo_warning_by_message,
)

# Temp suppress these warnings. Can remove if input data or xtgeo behaviour changes
warnings.filterwarnings("ignore", "EGrid file given with numres < 1", UserWarning)
warnings.filterwarnings("ignore", "Unknown simulator code -1", UserWarning)

setup_xtgeo_logging()


def parse_arguments(arguments, map_type: str):
    """
    Uses argparse to parse arguments as expected from command line invocation
    """
    if map_type == "aggregate":
        config_arg_name = "--config_aggregate"
        ert_command = "<CONFIG_AGGREGATE>"
    elif map_type == "migration_time":
        config_arg_name = "--config_migtime"
        ert_command = "<CONFIG_MIGTIME>"
    else:  # map_type == "co2_mass"
        config_arg_name = "--config_co2_mass_map"
        ert_command = "<CONFIG_CO2_MASS_MAP>"

    parser = argparse.ArgumentParser(__file__)
    parser.add_argument(
        "-c",
        config_arg_name,
        type=str,
        required=True,
        help="Config file on YAML format (required)",
        metavar=ert_command,
    )
    parser.add_argument(
        "--mapfolder",
        help="Path to output map folder (overrides yaml file)",
        default=None,
        metavar="<MAPFOLDER>",
    )
    parser.add_argument(
        "--plotfolder",
        help="Path to output plot folder (overrides yaml file)",
        default=None,
        metavar="<PLOTFOLDER>",
    )
    parser.add_argument(
        "--eclroot",
        help="Eclipse root name (includes case name)",
        default=None,
        metavar="<ECLROOT>",
    )
    parser.add_argument(
        "--folderroot",
        help="Folder root name ($-alias available in config file)",
        default=None,
        metavar="<FOLDERROOT>",
    )
    parser.add_argument(
        "--no_logging",
        help="Skip print of detailed information during execution of script",
        type=str_to_bool,
        nargs="?",
        const=True,
        metavar="<NO_LOGGING>",
    )
    parser.add_argument(
        "--debug",
        help="Enable print of debugging data during execution of script. "
        "Normally not necessary for most users.",
        type=str_to_bool,
        nargs="?",
        const=True,
        metavar="<DEBUG>",
    )
    if map_type == "co2_mass":
        parser.add_argument(
            "--gridfolder",
            help="Path to output 3d grid folder (only for co2 mass maps,"
            " overrides yaml file)",
            default=None,
            metavar="<GRIDFOLDER>",
        )
        parser.add_argument(
            "--cirrus_info_file",
            help="Path to Cirrus info file. Relevant for COMP3/4",
            default=None,
            metavar="<CIRRUS_INFO_FILE>",
        )
    return parser.parse_args(arguments)


def process_arguments(arguments, map_type: str) -> RootConfig:
    """
    Interprets and parses the provided arguments to an internal representation of input
    in the `RootConfig` class
    """
    parsed_args = parse_arguments(arguments, map_type)
    none_list = ["eclroot", "mapfolder", "plotfolder", "folderroot"]
    if map_type == "co2_mass":
        none_list += ["gridfolder", "cirrus_info_file"]
    replace_default_ert_dummies(
        parsed_args,
        false_list=["no_logging", "debug"],
        none_list=none_list,
    )
    replacements = {}
    if parsed_args.eclroot is not None:
        replacements["eclroot"] = parsed_args.eclroot
    if parsed_args.folderroot is not None:
        replacements["folderroot"] = parsed_args.folderroot

    setup_log_configuration(parsed_args)

    if map_type == "aggregate":
        config_file = getattr(parsed_args, "config_aggregate")
        cirrus_info_file = None
        gridfolder = None
    elif map_type == "migration_time":
        config_file = getattr(parsed_args, "config_migtime")
        cirrus_info_file = None
        gridfolder = None
    else:  # map_type == "co2_mass"
        config_file = getattr(parsed_args, "config_co2_mass_map")
        cirrus_info_file = parsed_args.cirrus_info_file
        gridfolder = parsed_args.gridfolder

    config = parse_yaml(
        config_file,
        parsed_args.mapfolder,
        parsed_args.plotfolder,
        gridfolder,
        cirrus_info_file,
        replacements,
        map_type,
    )
    _check_directories(config.output.mapfolder)
    _check_thresholds(config)
    return config


def parse_yaml(
    yaml_file: Union[str],
    map_folder: Optional[str],
    plot_folder: Optional[str],
    grid_folder: Optional[str],
    cirrus_info_file: Optional[str],
    replacements: Dict[str, str],
    map_type: str,
) -> RootConfig:
    """
    Parses a yaml file to a corresponding `RootConfig` object. See `load_yaml` for
    details.
    """
    config = load_yaml(yaml_file, map_folder, plot_folder, grid_folder, replacements)
    if (
        "co2_mass_settings" in config
        and "cirrus_info_file" not in config["co2_mass_settings"]
    ):
        config["co2_mass_settings"]["cirrus_info_file"] = cirrus_info_file
    co2_mass_settings = (
        None
        if "co2_mass_settings" not in config
        else CO2MassSettings(**config.get("co2_mass_settings", {}))
    )
    migration_time_settings = (
        MigrationTimeSettings()
        if "migration_time_settings" not in config
        else MigrationTimeSettings(**config.get("migration_time_settings", {}))
    )
    if map_type == "migration_time":
        for p in config["input"]["properties"]:
            if "lower_threshold" not in p and "name" in p:
                if isinstance(p["name"], str):
                    if p["name"] in [
                        "AMFG",
                        "XMF2",
                        "AMFS",
                    ]:
                        p["lower_threshold"] = str(DEFAULT_LOWER_THRESHOLD_DISSOLVED)
                elif isinstance(p["name"], list):
                    p["lower_threshold"] = [str(DEFAULT_LOWER_THRESHOLD)] * len(
                        p["name"]
                    )
                    for i in range(len(p["name"])):
                        if p["name"][i] in [
                            "AMFG",
                            "XMF2",
                            "AMFS",
                        ]:
                            p["lower_threshold"][i] = str(
                                DEFAULT_LOWER_THRESHOLD_DISSOLVED
                            )
                        else:
                            p["lower_threshold"][i] = str(DEFAULT_LOWER_THRESHOLD)
    lgr_settings, lgr_maps = _parse_lgr_settings(config.get("lgr_settings"), map_type)
    return RootConfig(
        input=Input(**config["input"]),
        output=Output(**config["output"]),
        zonation=Zonation(**config.get("zonation", {})),
        computesettings=ComputeSettings(**config.get("computesettings", {})),
        mapsettings=MapSettings(**config.get("mapsettings", {})),
        co2_mass_settings=co2_mass_settings,
        migration_time_settings=migration_time_settings,
        lgr_settings=lgr_settings,
        lgr_maps=lgr_maps,
    )


def _parse_lgr_settings(
    lgr_config: Any, map_type: str
) -> Tuple[List[LgrMapSettings], bool]:
    """
    Parse the 'lgr_settings' section. grid3d_aggregate_map makes maps of all LGRs in
    the grid, unless the section is 'no'. A list of LGRs gives map settings for
    those LGRs. Returns the map settings per LGR and whether to make LGR maps.
    """
    if map_type != "aggregate":
        if lgr_config not in (None, False):
            logging.warning(
                format_warning(
                    "WARNING: 'lgr_settings' is only supported by "
                    "grid3d_aggregate_map and is ignored. Remove it from the config "
                    "file to avoid this warning."
                )
            )
        return [], False
    if lgr_config is None or lgr_config is True:
        return [], True
    if lgr_config is False:
        return [], False
    if not isinstance(lgr_config, list) or not all(
        isinstance(lgr, dict) and "name" in lgr for lgr in lgr_config
    ):
        error_text = (
            "'lgr_settings' must be yes/no (maps of all LGRs in the grid, yes by "
            "default) or a list of LGRs with their map settings, each with a 'name' "
            "and 'mapsettings', e.g.:\n"
            "lgr_settings: no\n"
            "or\n"
            "lgr_settings:\n"
            "  - name: LGR1\n"
            "    mapsettings:\n"
            "      pixel_to_cell_ratio: 4"
        )
        raise ValueError(format_error(error_text))
    settings = [LgrMapSettings(**lgr) for lgr in lgr_config]
    names = [lgr.name for lgr in settings]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        error_text = (
            f"LGR(s) listed more than once in 'lgr_settings': {', '.join(duplicates)}"
        )
        raise ValueError(format_error(error_text))
    return settings, True


def load_yaml(
    yaml_file: str,
    map_folder: Optional[str],
    plot_folder: Optional[str],
    grid_folder: Optional[str],
    replacements: Dict[str, str],
) -> Dict[str, Any]:
    """
    Loads a yaml config file. `replacements` is used to overwrite specific keywords in
    the file before parsing. `map_folder` and `plot_folder` can be used to override the
    corresponding keywords in the file.
    """
    with open(yaml_file, encoding="utf-8") as yml:
        content = yml.read()
    config = yaml.safe_load(content)
    for kw in ("eclroot", "folderroot"):
        if kw in config["input"] and kw not in replacements:
            replacements[kw] = config["input"][kw]
    for key, rep in replacements.items():
        content = content.replace(f"${key}", rep)
    if len(replacements) > 0:
        # Re-parse file content after replacements and remove keywords from "input" to
        # avoid unintended usages beyond this point
        config = yaml.safe_load(content)
        for key in replacements.keys():
            config["input"].pop(key, None)
    if map_folder is not None:
        config["output"]["mapfolder"] = map_folder
    if plot_folder is not None:
        config["output"]["plotfolder"] = plot_folder
    if grid_folder is not None:
        config["output"]["gridfolder"] = grid_folder
    # Handle things that is implemented in avghc, but not in this module
    redundant_keywords = set(config["input"].keys()).difference(
        {"properties", "grid", "dates"}
    )
    if redundant_keywords:
        error_text = (
            "The 'input' section only allows keywords 'properties' and 'grid'."
            " Keywords 'dates' and 'diffdates' are not implemented for this action."
            " Keywords representing properties must be defined under 'properties' for"
            f" this action. Redundant keywords: {', '.join(redundant_keywords)}"
        )
        raise ValueError(format_error(error_text))
    if "filters" in config:
        error_text = "Keyword 'filters' is not supported by this action"
        raise NotImplementedError(format_error(error_text))
    if "superranges" in config.get("zonation", {}):
        error_text = "Keyword 'superranges' is not supported by this action"
        raise NotImplementedError(format_error(error_text))
    return config


def _check_directories(map_folder: str):
    if not os.path.exists(map_folder):
        parent_dir = os.path.dirname(map_folder)
        if os.path.exists(parent_dir):
            os.mkdir(map_folder)
            logging.info(f"\nCreated new map folder: {map_folder}")
        else:
            error_text = "\nERROR: Specified map folder is invalid (no parent folder):"
            error_text += f"\n    Path            : {map_folder}"
            if not os.path.isabs(map_folder):
                error_text += f"\n    -> Absolute path: {os.path.abspath(map_folder)}"
            error_text += f"\n    Parent folder   : {parent_dir}"
            if not os.path.isabs(parent_dir):
                error_text += f"\n    -> Absolute path: {os.path.abspath(parent_dir)}"
            raise FileNotFoundError(format_error(error_text))


def _check_thresholds(config):
    if config.computesettings.aggregation in [
        AggregationMethod.MIN,
        AggregationMethod.MEAN,
    ]:
        thresholds_input = [p.lower_threshold for p in config.input.properties]
        for p in config.input.properties:
            p.lower_threshold = None
        if any([x not in [DEFAULT_LOWER_THRESHOLD, None] for x in thresholds_input]):
            agg_name = config.computesettings.aggregation.name.lower()
            warning_str = (
                "\nWARNING: Lower threshold cannot be used in combination with "
            )
            warning_str += f'aggregation method "{agg_name}".'
            warning_str += "\n         => Removing the lower threshold, "
            warning_str += "using all grid cells in the calculations."
            logging.warning(format_warning(warning_str))


def extract_properties(
    property_spec: Optional[List[Property]],
    grid: Optional[xtgeo.Grid],
    dates: List[str],
    mask_low_values: bool = True,
) -> List[xtgeo.GridProperty]:
    """
    Extract 3D grid properties based on the provided property specification
    """
    properties: List[xtgeo.GridProperty] = []
    if property_spec is None:
        return properties
    # If property reading becomes a performance bottleneck, consider using
    # GridHandler for faster reading. GridHandler is currently best suited
    # for an EGRID/UNRST pair of files, so some adjustment to GridHandler
    # is necessary to better handle properties in multiple files that are
    # all related to the same grid.
    for spec in property_spec:
        try:
            names = (
                "all"
                if spec.name is None
                else [spec.name] if isinstance(spec.name, str) else spec.name
            )
            with suppress_xtgeo_warning_by_message("Unknown simulator code"):
                props = xtgeo.gridproperties_from_file(
                    spec.source,
                    names=names,
                    grid=grid,
                    dates=dates or "all",
                ).props
        except (RuntimeError, ValueError):
            with suppress_xtgeo_warning_by_message("Unknown simulator code"):
                props = [xtgeo.gridproperty_from_file(spec.source, name=spec.name)]
        if mask_low_values and spec.lower_threshold is not None:
            for prop in props:
                if not isinstance(prop.values.mask, np.ndarray):
                    prop.values.mask = np.asarray(prop.values.mask)
                prop.values.mask[np.abs(prop.values) < spec.lower_threshold] = True
        # Check if any of the properties missing a date had date as part of the file
        # stem, separated by a "--"
        for prop in props:
            if prop.date is None and "--" in spec.source:
                date = pathlib.Path(spec.source.split("--")[-1]).stem
                try:
                    # Make sure time stamp is on a valid format
                    datetime.datetime.strptime(date, "%Y%m%d")
                except ValueError:
                    continue
                prop.date = date
                prop.name += f"--{date}"
            if prop.date is not None and prop.name is not None:
                if prop.name.split("_")[-1] == prop.date:
                    prop.name = "--".join(prop.name.rsplit("_", 1))
        if len(dates) > 0 and props[0].date is not None:
            props = [p for p in props if p.date in dates]
        properties += props
    return properties


def extract_zonations(
    zonation: Zonation, grid: xtgeo.Grid
) -> List[Tuple[str, np.ndarray]]:
    """
    Extract boolean zonation arrays and corresponding names based on `zonation`
    """
    if zonation.zproperty is None:
        return _zonation_from_zranges(grid, zonation.zranges)
    return _zonation_from_zproperty(grid, zonation.zproperty)


def _zonation_from_zranges(
    grid: xtgeo.Grid, z_ranges: List[Dict[str, Tuple[int, int]]]
) -> List[Tuple[str, np.ndarray]]:
    logging.info("\nUsing the following zone ranges:")
    for z_def in z_ranges:
        for key, v in z_def.items():
            logging.info(f"{key:<14}: {v}")

    actnum = grid.actnum_indices
    zones = []
    k = grid.get_ijk()[2].values1d[actnum]
    for z_def in z_ranges:
        for z_name, zr in z_def.items():
            zones.append((z_name, (zr[0] <= k) & (k <= zr[1])))
    return zones


def _zonation_from_zproperty(
    grid: xtgeo.Grid, zproperty: ZProperty
) -> List[Tuple[str, np.ndarray]]:
    if zproperty.source.split(".")[-1] in ["yml", "yaml"]:
        with open(zproperty.source, "r", encoding="utf8") as stream:
            try:
                zfile = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                logging.error(exc)
                sys.exit()
        if "zranges" not in zfile:
            error_text = "The yaml zone file must be in the format:\nzranges:\
            \n    - Zone1: [1, 5]\n    - Zone2: [6, 10]\n    - Zone3: [11, 14])"
            raise Exception(format_error(error_text))
        zranges = zfile["zranges"]
        return _zonation_from_zranges(grid, zranges)
    actnum = grid.actnum_indices
    prop = xtgeo.gridproperty_from_file(
        zproperty.source, grid=grid, name=zproperty.name
    )
    assert prop.isdiscrete
    if len(zproperty.zones) == 0:
        # Return definition for all zones extracted from the property file
        return [
            (f_name, prop.values1d[actnum] == f_code)
            for f_code, f_name in prop.codes.items()
            if f_name != ""
        ]
    return [
        (z_name, np.isin(prop.values1d[actnum], z_codes))
        for zone_def in zproperty.zones
        for z_name, z_codes in zone_def.items()
    ]


def _log_surface_repr(surf: xtgeo.RegularSurface):
    col1 = 20
    logging.info(f"{'  Origo x':<{col1}} : {surf.xori}")
    logging.info(f"{'  Origo y':<{col1}} : {surf.yori}")
    logging.info(
        f"{'  Increment x':<{col1}} : {surf.xinc if surf.xinc is not None else '-'}"
    )
    logging.info(
        f"{'  Increment y':<{col1}} : {surf.yinc if surf.yinc is not None else '-'}"
    )
    logging.info(f"{'  Number of columns (x)':<{col1}} : {surf.ncol}")
    logging.info(f"{'  Number of rows (y)':<{col1}} : {surf.nrow}")


def create_map_template(
    map_settings: MapSettings,
) -> Union[xtgeo.RegularSurface, float]:
    """
    Creates the map template to use based on the provided settings. May instead return a
    float value that is intended as a pixel-to-cell-size ratio to be used later for
    automatically calculating a map template based on the grid extents.
    """
    if map_settings.templatefile is not None:
        surf = xtgeo.surface_from_file(map_settings.templatefile)
        if surf.rotation != 0.0:
            raise NotImplementedError(
                format_error("Rotated surfaces are not handled correctly yet")
            )
        logging.info(
            f"\nUsing template file {map_settings.templatefile}"
            f" to make surface representation."
        )
        _log_surface_repr(surf)
        return surf
    if map_settings.xori is not None:
        surf_kwargs = dict(
            ncol=map_settings.ncol,
            nrow=map_settings.nrow,
            xinc=map_settings.xinc,
            yinc=map_settings.yinc,
            xori=map_settings.xori,
            yori=map_settings.yori,
        )
        if not all((s is not None for s in surf_kwargs.values())):
            missing = [k for k, v in surf_kwargs.items() if v is None]
            error_text = (
                "Failed to create map template due to partial map specification. "
                f"Missing: {', '.join(missing)}"
            )
            raise ValueError(format_error(error_text))
        logging.info(
            "\nUsing input coordinates (xinc etc) to make surface representation."
        )
        surf = xtgeo.RegularSurface(**surf_kwargs)
        return surf
    logging.info("Use pixel-to-cell ratio when making surface representation.")
    return map_settings.pixel_to_cell_ratio
