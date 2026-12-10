"""CLI and runtime setup for CO2 plume tracking calculations."""

import argparse
import logging
import os
from typing import Tuple

from ccs_scripts.co2_plume_tracking.utils import (
    DEFAULT_THRESHOLD_DISSOLVED,
    DEFAULT_THRESHOLD_GAS,
    DEFAULT_THRESHOLD_GAS_MOLE_FRACTION,
    Configuration,
)
from ccs_scripts.utils.utils import (
    ExportFormat,
    add_export_format_argument,
    log_input_banner,
    setup_log_configuration,
)


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculations for tracking plume groups"
    )
    parser.add_argument("case", help="Name of Eclipse case")
    parser.add_argument(
        "--config_file",
        help="YML file with configurations for plume tracking calculations.",
        default="",
    )
    parser.add_argument(
        "--output_csv",
        help="Path to output CSV file",
        default=None,
    )
    add_export_format_argument(parser)
    parser.add_argument(
        "--threshold_gas",
        default=DEFAULT_THRESHOLD_GAS,
        type=float,
        help="Threshold for gas saturation (SGAS)",
    )
    parser.add_argument(
        "--threshold_gas_mole_fraction",
        default=DEFAULT_THRESHOLD_GAS_MOLE_FRACTION,
        type=float,
        help="Threshold for the mole fraction of CO2 in the gas phase, used instead "
        "of --threshold_gas in depleted fields (YMF2/YMFS)",
    )
    parser.add_argument(
        "--threshold_dissolved",
        default=DEFAULT_THRESHOLD_DISSOLVED,
        type=float,
        help="Threshold for aqueous mole fraction of gas (AMFS, AMFG or XMF2)",
    )
    parser.add_argument(
        "--cirrus_info_file",
        default=None,
        help="Cirrus info file (CSV) with molar masses, MW_<component>. Used for "
        "Cirrus COMP cases to convert mass densities to moles, and to find CO2 among "
        "the components. Default: <CASE>_INFO.CSV, if it exists.",
    )
    parser.add_argument(
        "--no_logging",
        help="Skip print of detailed information during execution of script",
        action="store_true",
    )
    parser.add_argument(
        "--debug",
        help="Enable print of debugging data during execution of script. "
        "Normally not necessary for most users.",
        action="store_true",
    )

    return parser


def _log_input_configuration(arguments: argparse.Namespace) -> None:
    log_input_banner(
        __file__,
        "Plume tracking calculations",
        is_dev_version=True,
    )

    logging.info(f"\nCase                    : {arguments.case}")
    if not os.path.isabs(arguments.case):
        logging.info(f"  => Absolute path      : {os.path.abspath(arguments.case)}")
    logging.info(
        f"Configuration YAML-file : "
        f"{arguments.config_file if arguments.config_file != '' else 'Not specified'}"
    )
    if arguments.output_csv is None or arguments.output_csv == "":
        text = "Not specified, using default"
    else:
        text = arguments.output_csv
    if arguments.export_format == ExportFormat.FMU_DATAIO:
        text += " (not used with fmu-dataio)"
    logging.info(f"Output CSV file         : {text}")
    logging.info(f"Export format           : {arguments.export_format}")
    logging.info(f"Threshold gas           : {arguments.threshold_gas}")
    logging.info(f"Threshold gas mole frac.: {arguments.threshold_gas_mole_fraction}")
    logging.info(f"Threshold dissolved     : {arguments.threshold_dissolved}")
    info_text = (
        arguments.cirrus_info_file or "Not specified, <CASE>_INFO.CSV if it exists"
    )
    logging.info(f"Cirrus info file        : {info_text}\n")


def _log_configuration(config: Configuration) -> None:
    logging.info("\nInjection well data:")
    logging.info(f"\n{'Number':<8} {'Name':<15} {'x':<15} {'y':<15} {'z':<15}")
    logging.info("-" * 72)
    for i, well in enumerate(config.injection_wells, 1):
        z_str = f"{well.z[0]:<15}" if well.z is not None else "-"
        logging.info(f"{i:<8} {well.name:<15} {well.x:<15} {well.y:<15} {z_str}")
    logging.info("")


def process_input() -> Tuple[argparse.Namespace, Configuration]:
    args = _make_parser().parse_args()
    setup_log_configuration(args)
    _log_input_configuration(args)

    config = Configuration(
        args.config_file,
    )
    _log_configuration(config)
    return args, config
