"""CLI parsing, validation, and logging setup for CO2 containment."""

import argparse
import logging
import os
import pathlib
import sys
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely.geometry
import yaml

from ccs_scripts.co2_plume_tracking.compute import (
    calculate_plume_groups,
    load_plume_tracking_data,
)
from ccs_scripts.co2_plume_tracking.utils import (
    DEFAULT_THRESHOLD_DISSOLVED,
    Configuration,
    InjectionWellData,
)
from ccs_scripts.utils.timer import Timer
from ccs_scripts.utils.utils import (
    ExportFormat,
    add_export_format_argument,
    add_tagname_argument,
    format_error,
    format_warning,
    log_input_banner,
    replace_default_ert_dummies,
    setup_log_configuration,
    str_to_bool,
    tagname_log_text,
)


@dataclass
class ZoneInfo:
    """
    Dataclass holding information about zones.
    """

    source: Optional[str]
    zranges: Optional[Dict[str, List[int]]]
    int_to_zone: Optional[List[Optional[str]]]


@dataclass
class RegionInfo:
    """
    Dataclass holding information about regions.
    """

    source: Optional[str]
    int_to_region: Optional[List[Optional[str]]]
    property_name: Optional[str]


class CalculationType(Enum):
    """
    Which type of CO2 calculation is made
    """

    MASS = 0
    CELL_VOLUME = 1
    ACTUAL_VOLUME = 2

    @classmethod
    def check_for_key(cls, key: str):
        """
        Check if key in enum
        """
        if key not in cls.__members__:
            error_text = "Illegal calculation type: " + key
            error_text += "\nValid options:"
            for calc_type in CalculationType:
                error_text += "\n  * " + calc_type.name.lower()
            error_text += "\nExiting"
            raise ValueError(format_error(error_text))


@dataclass(frozen=True)
class GasSplitInfo:
    residual_trapping: bool = False
    find_stationary_gas: bool = False
    stationary_gas_n_years: int = 25

    def gas_phases(self) -> List[str]:
        if self.residual_trapping:
            if self.find_stationary_gas:
                return [
                    "trapped_gas",
                    "moving_free_gas",
                    "stationary_free_gas",
                ]
            return ["trapped_gas", "free_gas"]

        if self.find_stationary_gas:
            return ["moving_gas", "stationary_gas"]

        return ["gas"]


def process_input() -> Tuple[
    argparse.Namespace,
    ZoneInfo,
    RegionInfo,
    CalculationType,
    GasSplitInfo,
    Optional[shapely.geometry.Polygon],
    Optional[shapely.geometry.Polygon],
    Optional[List[List[str]]],
]:
    """
    Process input arguments, check that they are valid, and log the provided
    input.

    Returns the processed arguments, and data used for CO2 and containment calculations.
    """
    args = _process_args()
    _check_input(args)

    zone_info = ZoneInfo(
        source=args.zonefile,
        zranges=None,
        int_to_zone=None,
    )
    region_info = RegionInfo(
        source=args.regionfile,
        int_to_region=None,  # set during calculation if source or property is given
        property_name=args.region_property,
    )
    if zone_info.source is not None:
        zone_info.zranges = _process_zonefile_if_yaml(zone_info.source)

    calc_type = set_calc_type_from_input_string(args.calc_type_input)
    gas_split_info = GasSplitInfo(
        residual_trapping=args.residual_trapping,
        find_stationary_gas=args.find_stationary_gas,
        stationary_gas_n_years=args.stationary_gas_n_years,
    )

    setup_log_configuration(args)
    _log_input_configuration(args)

    if args.config_plume_tracking == "":
        plume_groups = None
    else:
        config = Configuration(args.config_plume_tracking)
        injection_wells = config.injection_wells
        info_file = args.cirrus_info_file
        plume_groups = _find_plume_groups(
            args.egrid,
            args.unrst,
            injection_wells,
            info_file if info_file and os.path.isfile(info_file) else None,
        )

    cont_polygon = _read_polygon(args.containment_polygon)
    nogo_polygon = _read_polygon(args.nogo_polygon)

    return (
        args,
        zone_info,
        region_info,
        calc_type,
        gas_split_info,
        cont_polygon,
        nogo_polygon,
        plume_groups,
    )


def _get_parser() -> argparse.ArgumentParser:
    """
    Make parser and define arguments

    Returns:
        argparse.ArgumentParser
    """
    path_name = pathlib.Path(__file__).name
    parser = argparse.ArgumentParser(path_name)
    parser.add_argument(
        "case",
        help="Path to Eclipse case (EGRID, INIT and UNRST files), including base name,\
        but excluding the file extension (.EGRID, .INIT, .UNRST)",
        metavar="<CASE>",
    )
    parser.add_argument(
        "calc_type_input",
        help="CO2 calculation options: mass / cell_volume / actual_volume. "
        "Mass is calculated in tons, volume in cubic metres.",
        metavar="<CALC_TYPE_INPUT>",
    )
    parser.add_argument(
        "--root_dir",
        help="Path to root directory. The other paths can be provided relative \
        to this or as absolute paths. Default is 2 levels up from Eclipse case.",
        default=None,
        metavar="<ROOT_DIR>",
    )
    parser.add_argument(
        "--out_dir",
        help="Path to output directory (file name is set to \
        'plume_<calculation type>.csv'). \
        Defaults to <root_dir>/share/results/tables. With --export_format \
        fmu-dataio only the readable output (if selected) is written here.",
        default=None,
        metavar="<OUT_DIR>",
    )
    parser.add_argument(
        "--containment_polygon",
        help="Path to polygon that determines the bounds of the containment area. \
        Count all CO2 as contained if polygon is not provided.",
        default=None,
        metavar="<CONTAINMENT_POLYGON>",
    )
    parser.add_argument(
        "--nogo_polygon",
        help="Path to polygon that determines the bounds of the no-go area.",
        default=None,
        metavar="<NOGO_POLYGON>",
    )
    parser.add_argument(
        "--hazardous_polygon",
        help="Deprecated: use --nogo_polygon instead.",
        default=None,
        metavar="<HAZARDOUS_POLYGON>",
    )
    parser.add_argument(
        "--egrid",
        help="Path to EGRID file. Overwrites <case> if provided.",
        default=None,
        metavar="<EGRID>",
    )
    parser.add_argument(
        "--unrst",
        help="Path to UNRST file. Overwrites <case> if provided.",
        default=None,
        metavar="<UNRST>",
    )
    parser.add_argument(
        "--init",
        help="Path to INIT file. Overwrites <case> if provided.",
        default=None,
        metavar="<INIT>",
    )
    parser.add_argument(
        "--zonefile",
        help="Path to yaml or roff file containing zone information.",
        default=None,
        metavar="<ZONEFILE>",
    )
    parser.add_argument(
        "--regionfile",
        help="Path to roff file containing region information. "
        "Use either 'regionfile' or 'region_property', not both.",
        default=None,
        metavar="<REGIONFILE>",
    )
    parser.add_argument(
        "--region_property",
        help="Property in INIT file containing integer grid of regions. "
        "Use either 'regionfile' or 'region_property', not both.",
        default=None,
        metavar="<REGION_PROPERTY>",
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
    parser.add_argument(
        "--residual_trapping",
        help="Compute mass/volume of trapped CO2 in gas phase.",
        type=str_to_bool,
        nargs="?",
        const=True,
        metavar="<RESIDUAL_TRAPPING>",
    )
    parser.add_argument(
        "--find_stationary_gas",
        help="Calculate moving and stationary gas based on n-year "
        "comparison. Use '--stationary_gas_n_years' to set the number of "
        "years to look back.",
        type=str_to_bool,
        nargs="?",
        const=True,
        metavar="<FIND_STATIONARY_GAS>",
    )
    parser.add_argument(
        "--stationary_gas_n_years",
        help="Number of years to look back for stationary gas"
        " calculation. Default is 25."
        " Only relevant if '--find_stationary_gas' is set to True.",
        type=int,
        default=25,
        metavar="<STATIONARY_GAS_N_YEARS>",
    )
    parser.add_argument(
        "--readable_output",
        help="Generate output text-file that is easier to parse than the standard"
        " output. Written to --out_dir, also with --export_format fmu-dataio.",
        type=str_to_bool,
        nargs="?",
        const=True,
        metavar="<READABLE_OUTPUT>",
    )
    add_export_format_argument(parser)
    add_tagname_argument(parser)
    parser.add_argument(
        "--config_plume_tracking",
        help="YML file with configurations for plume tracking calculations.",
        default="",
        metavar="<CONFIG_PLUME_TRACKING>",
    )
    parser.add_argument(
        "--cirrus_info_file",
        help="Path to Cirrus info file. Relevant for COMP3/4",
        default=None,
        metavar="<CIRRUS_INFO_FILE>",
    )

    return parser


def _handle_deprecated_args(args):
    if args.hazardous_polygon is not None:
        warning_text = (
            "'--hazardous_polygon' / '<HAZARDOUS_POLYGON>' is deprecated and "
            "will be removed in a future "
            "release.\nPlease use '--nogo_polygon' / '<NOGO_POLYGON>' instead."
        )
        logging.warning(format_warning(warning_text))
        warnings.warn(warning_text, DeprecationWarning)
        if args.nogo_polygon is None:
            args.nogo_polygon = args.hazardous_polygon


class InputError(Exception):
    """Raised for various mistakes in the provided input."""


# pylint: disable-msg=too-many-branches
def _process_args() -> argparse.Namespace:
    """
    Process arguments and do some minor conversions.
    Create absolute paths if relative paths are provided.

    Returns:
        argparse.Namespace
    """
    args = _get_parser().parse_args()

    replace_default_ert_dummies(
        args,
        false_list=[
            "no_logging",
            "debug",
            "residual_trapping",
            "find_stationary_gas",
            "readable_output",
        ],
        none_list=[
            "root_dir",
            "egrid",
            "unrst",
            "init",
            "out_dir",
            "zonefile",
            "regionfile",
            "region_property",
            "containment_polygon",
            "nogo_polygon",
            "hazardous_polygon",
            "cirrus_info_file",
        ],
    )

    _handle_deprecated_args(args)

    args.calc_type_input = args.calc_type_input.lower()
    if args.residual_trapping and args.calc_type_input == "cell_volume":
        args.residual_trapping = False
    args.find_stationary_gas_disabled = False
    if args.find_stationary_gas and args.calc_type_input != "mass":
        args.find_stationary_gas_disabled = True
        args.find_stationary_gas = False
    if args.stationary_gas_n_years == -1:
        args.stationary_gas_n_years = 25
    elif args.stationary_gas_n_years <= 0:
        error_text = "'stationary_gas_n_years' must be greater than zero."
        raise InputError(format_error(error_text))

    if args.root_dir is None:
        p = pathlib.Path(args.case).parents
        if len(p) < 3:
            error_text = "Invalid input, <case> must have at least two parent levels \
            if <root_dir> is not provided."
            raise InputError(format_error(error_text))
        args.root_dir = p[2]
    adict = vars(args)
    paths = [
        "case",
        "out_dir",
        "egrid",
        "unrst",
        "init",
        "zonefile",
        "regionfile",
        "containment_polygon",
        "nogo_polygon",
        "cirrus_info_file",
    ]
    for key in paths:
        if adict[key] is not None and not pathlib.Path(adict[key]).is_absolute():
            adict[key] = os.path.join(args.root_dir, adict[key])
    if args.out_dir is None:
        args.out_dir = os.path.join(args.root_dir, "share", "results", "tables")

    if args.egrid is None:
        args.egrid = args.case
        if not args.egrid.endswith(".EGRID"):
            args.egrid += ".EGRID"
    if args.unrst is None:
        args.unrst = args.case
        if args.unrst.endswith(".EGRID"):
            args.unrst = args.unrst.replace(".EGRID", ".UNRST")
        else:
            args.unrst += ".UNRST"
    if args.init is None:
        args.init = args.case
        if args.init.endswith(".EGRID"):
            args.init = args.init.replace(".EGRID", ".INIT")
        else:
            args.init += ".INIT"
    if args.cirrus_info_file is None:
        args.cirrus_info_file = args.case
        if args.cirrus_info_file.endswith(".EGRID"):
            args.cirrus_info_file = args.cirrus_info_file.replace(".EGRID", "_INFO.CSV")
        else:
            args.cirrus_info_file += "_INFO.CSV"
    return args


def _check_input(arguments: argparse.Namespace):
    """
    Checks that input arguments are valid. Checks if files exist etc.

    Args:
        arguments (argparse.Namespace): Input arguments

    Raises:
        ValueError: If calc_type_input is invalid
        FileNotFoundError: If one or more input files are not found
    """
    CalculationType.check_for_key(arguments.calc_type_input.upper())

    files_not_found = []
    if not os.path.isfile(arguments.egrid):
        files_not_found.append(arguments.egrid)
    if not os.path.isfile(arguments.unrst):
        files_not_found.append(arguments.unrst)
    if arguments.zonefile is not None and not os.path.isfile(arguments.zonefile):
        files_not_found.append(arguments.zonefile)
    if arguments.regionfile is not None and not os.path.isfile(arguments.regionfile):
        files_not_found.append(arguments.regionfile)
    if arguments.containment_polygon is not None and not os.path.isfile(
        arguments.containment_polygon
    ):
        files_not_found.append(arguments.containment_polygon)
    if arguments.nogo_polygon is not None and not os.path.isfile(
        arguments.nogo_polygon
    ):
        files_not_found.append(arguments.nogo_polygon)
    if files_not_found:
        error_text = "The following file(s) were not found:"
        for file in files_not_found:
            error_text += "\n  * " + file
        raise FileNotFoundError(format_error(error_text))

    if arguments.regionfile is not None and arguments.region_property is not None:
        error_text = (
            "Both 'regionfile' and 'region_property' have been provided. "
            "Please provide only one of the two options."
        )
        raise InputError(format_error(error_text))

    if (
        arguments.export_format != ExportFormat.FMU_DATAIO or arguments.readable_output
    ) and not os.path.isdir(arguments.out_dir):
        warning_text = "Output directory doesn't exist. Creating a new folder."
        logging.warning(format_warning(warning_text))
        os.mkdir(arguments.out_dir)

    if not os.path.isfile(arguments.init):
        logging.info(f"The INIT-file {arguments.init} was not found\n")


def set_calc_type_from_input_string(calc_type_input: str) -> CalculationType:
    """
    Creates a CalculationType object from an input string

    Args:
      calc_type_input (str): Input string with calculation type to perform

    Returns:
      CalculationType

    """
    calc_type_input = calc_type_input.upper()
    CalculationType.check_for_key(calc_type_input)
    return CalculationType[calc_type_input]


def _process_zonefile_if_yaml(zonefile: str) -> Optional[Dict[str, List[int]]]:
    """
    Processes zone_file if it is provided as a yaml file, ex:
    zranges:
        - Zone1: [1, 5]
        - Zone2: [6, 10]
        - Zone3: [11, 14]

    Returns:
        Dictionary connecting names of zones to their layers:
    {
        "Zone1": [1,5]
        "Zone2": [6,10]
        "Zone3": [11,14]
    }
    """
    if zonefile.split(".")[-1].lower() in ["yml", "yaml"]:
        with open(zonefile, "r", encoding="utf8") as stream:
            try:
                zfile = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                logging.error(format_error(exc))
                sys.exit(1)
        if "zranges" not in zfile:
            error_text = "The yaml zone file must be in the format:\nzranges:\
            \n    - Zone1: [1, 5]\n    - Zone2: [6, 10]\n    - Zone3: [11, 14])"
            raise InputError(format_error(error_text))
        zranges = zfile["zranges"]
        if len(zranges) > 1:
            zranges_ = zranges[0]
            for zr in zranges[1:]:
                zranges_.update(zr)
            zranges = zranges_
        return zranges
    return None


def _log_input_configuration(args: argparse.Namespace) -> None:
    col1 = 24
    log_input_banner(
        __file__,
        "Containment calculations",
        is_dev_version=True,
        col_width=col1,
    )

    logging.info(f"\n{'Case':<{col1}} : {args.case}")
    if not os.path.isabs(args.case):
        logging.info(
            f"{'  => Absolute path':<{col1}} : " f"{os.path.abspath(args.case)}"
        )
    logging.info(f"{'Calculation type':<{col1}} : {args.calc_type_input}")
    unit_str = "tons" if args.calc_type_input == "mass" else "cubic metres"
    logging.info(f"{'Unit':<{col1}} : {unit_str}")
    logging.info(f"{'Root directory':<{col1}} : {args.root_dir}")
    out_dir_str = args.out_dir
    if args.export_format == ExportFormat.FMU_DATAIO:
        out_dir_str += " (only used for readable output)"
    logging.info(f"{'Output directory':<{col1}} : {out_dir_str}")
    logging.info(f"{'Export format':<{col1}} : {args.export_format}")
    logging.info(
        f"{'Tagname':<{col1}} : {tagname_log_text(args.tagname, args.export_format)}"
    )
    logging.info(f"{'Containment polygon':<{col1}} : {args.containment_polygon}")
    logging.info(f"{'No-go polygon':<{col1}} : {args.nogo_polygon}")
    logging.info(f"{'EGRID file':<{col1}} : {args.egrid}")
    logging.info(f"{'UNRST file':<{col1}} : {args.unrst}")
    logging.info(f"{'INIT file':<{col1}} : {args.init}")
    logging.info(f"{'Zone file':<{col1}} : {args.zonefile}")
    regionfile_str = args.regionfile if args.regionfile is not None else "-"
    logging.info(f"{'Region file':<{col1}} : " f"{regionfile_str}")
    region_property_str = (
        args.region_property if args.region_property is not None else "-"
    )
    logging.info(f"{'Region property':<{col1}} : " f"{region_property_str}")
    logging.info(
        f"{'Residual trapping':<{col1}} : "
        f"{'yes' if args.residual_trapping else 'no'}"
    )
    if args.find_stationary_gas_disabled:
        warning_text = (
            "'--find_stationary_gas' is only implemented for the 'mass' "
            f"calculation type, not '{args.calc_type_input}'."
        )
        logging.warning(format_warning(warning_text))
    logging.info(
        f"{'Find stationary gas':<{col1}} : "
        f"{'yes' if args.find_stationary_gas else 'no'}"
    )
    if args.find_stationary_gas:
        logging.info(
            f"{'Stationary gas N years':<{col1}} : {args.stationary_gas_n_years}"
        )
    readable_output_str = (
        "yes" if args.readable_output is not None and args.readable_output else "no"
    )
    logging.info(f"{'Readable output':<{col1}} : " f"{readable_output_str}")
    config_plume_tracking_str = (
        args.config_plume_tracking if args.config_plume_tracking != "" else "-"
    )
    logging.info(
        f"{'Plume tracking YAML-file':<{col1}} : " f"{config_plume_tracking_str}\n"
    )


def _find_plume_groups(
    grid_file: str,
    unrst_file: str,
    injection_wells: List[InjectionWellData],
    cirrus_info_file: Optional[str] = None,
) -> Optional[List[List[str]]]:
    if len(injection_wells) == 0:
        return None
    # Plume groups are found from dissolved CO2
    grid_data, properties, dates, gasless, proxies = load_plume_tracking_data(
        grid_file,
        unrst_file,
        read_gas_proxy=False,
        cirrus_info_file=cirrus_info_file,
    )
    if proxies.dissolved is None:
        logging.warning(
            format_warning(
                "WARNING: Plume groups are not calculated, so results will not be "
                "split per plume. There is no property for dissolved CO2 to track "
                f"the plumes with: {proxies.dissolved_reason}."
            )
        )
        return None

    plume_groups, _ = calculate_plume_groups(
        attribute_key=proxies.dissolved,
        threshold=0.1 * DEFAULT_THRESHOLD_DISSOLVED,
        grid_data=grid_data,
        properties=properties,
        dates=dates,
        inj_wells=injection_wells,
        gasless=gasless,
    )
    return plume_groups


def _read_polygon(polygon_file: Optional[str]) -> Optional[shapely.geometry.Polygon]:
    """
    Reads a polygon from file.

    Args:
        polygon_file (str): Path to polygon file

    Returns:
        shapely.geometry.Polygon
    """
    if not polygon_file:
        return None
    poly_xy = np.genfromtxt(polygon_file, skip_header=1, delimiter=",")[:, :2]
    return shapely.geometry.Polygon(poly_xy)


def init_timer():
    timer = Timer()
    timer.reset_timings()
    timer.code_parts = {
        "extract_source_data": "Extract source data",
        "calculate_co2": "Calculate CO2 per grid cell from source data",
        "plume_tracking": "Plume tracking",
        "plume_tracking_represent_as_property": "Represent as property",
        "plume_tracking_init_groups": "Initialize groups from previous step",
        "plume_tracking_resolve_undetermined": "Resolve undetermined cells",
        "plume_tracking_find_unique_groups": "Find unique groups",
        "plume_tracking_logging": "Various logging",
        "conversion_active_to_gasless_cells": "Convert active to gasless cells",
        "calculate_co2_containment": "Calculate CO2 containment",
        "make_location_filters": "Make location filters for polygons",
        "plume_group_mapping": "Map plume groups",
        "sum_and_store": "Sum and store amount of CO2",
        "export_results": "Export results",
        "logging": "Various logging",
    }


# pylint: disable = too-many-statements
