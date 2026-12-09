"""Output assembly and reporting for plume extent calculations."""

import logging
import os
import string
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from ccs_scripts.co2_plume_extent.config import (
    Calculation,
    CalculationType,
    Configuration,
)
from ccs_scripts.co2_plume_tracking.utils import InjectionWellData, sort_well_names
from ccs_scripts.utils.timer import Timer
from ccs_scripts.utils.utils import OUTPUT_FORMAT_FILES, OUTPUT_FORMAT_FMU_DATAIO


def _find_output_file(output: Optional[str], case: str):
    if output is None:
        p = Path(case).parents[2]
        p2 = p / "share" / "results" / "tables" / "plume_extent.csv"
        return str(p2)
    return output


def _log_results(df: pd.DataFrame) -> None:
    dfs = df.sort_values("date")
    col_width = 1 + max(31, max([len(c) for c in df]))
    logging.info("\nSummary of results:")
    logging.info("===================")
    logging.info(
        f"Number of dates {' ' * (col_width - 5)}: {len(dfs['date'].unique()):>11}"
    )
    logging.info(f"First date      {' ' * (col_width - 5)}: {dfs['date'].iloc[0]:>11}")
    logging.info(f"Last date       {' ' * (col_width - 5)}: {dfs['date'].iloc[-1]:>11}")

    for col in df.drop("date", axis=1).columns:
        logging.info(f"End state {col:<{col_width}} : {dfs[col].iloc[-1]:>11.1f}")


def _log_results_detailed(df: pd.DataFrame):
    dist_cols = [col for col in df.columns if col != "date"]
    letter_names = list(string.ascii_uppercase)[: len(dist_cols)]
    col_mapping = dict(zip(dist_cols, letter_names))
    col_mapping["date"] = "date"
    df = df.rename(columns=col_mapping)
    pd.options.display.float_format = "{:.1f}".format
    for col in df.columns:
        if col != "date":
            df[col] = df[col].round(1)

    logging.info("\nDetailed summary of results:")
    logging.info("============================")
    logging.info("Columns:")
    for key, value in col_mapping.items():
        if key != "date":
            logging.info(f"  {value}: {key}")

    def custom_format(x):
        return "-" if x == 0.0 else f"{x:.1f}"

    formatters = {
        col: custom_format if col != "date" else "{: >10}".format for col in df.columns
    }

    logging.info("\nResults:")
    logging.info(df.to_string(index=False, formatters=formatters))


def _find_dates(all_results: List[Tuple[dict, Optional[dict], Optional[str]]]):
    one_dict = all_results[0][0][next(iter(all_results[0][0]))]
    one_array = one_dict[next(iter(one_dict))]
    dates = [[date] for (date, _) in one_array]
    return dates


def _find_column_name(
    single_config: Calculation,
    n_calculations: int,
    calculation_number: int,
):
    if single_config.type == CalculationType.PLUME_EXTENT:
        col = "MAX_"
    elif single_config.type in (CalculationType.POINT, CalculationType.LINE):
        col = "MIN_"
    else:
        col = "?"

    if single_config.column_name != "":
        col = col + single_config.column_name
    else:
        calc_number = "" if n_calculations == 1 else str(calculation_number)
        col = col + f"{single_config.type.name.upper()}{calc_number}"

    return col


def _collect_results_into_dataframe(
    all_results: List[Tuple[dict, Optional[dict], Optional[str]]],
    config: Configuration,
    injection_wells: Optional[List[InjectionWellData]] = None,
) -> pd.DataFrame:
    dates = _find_dates(all_results)
    df = pd.DataFrame.from_records(dates, columns=["date"])
    for i, (result, single_config) in enumerate(
        zip(all_results, config.distance_calculations), 1
    ):
        gas_results, dissolved_results, _ = result

        col = _find_column_name(single_config, len(config.distance_calculations), i)

        if injection_wells is not None and config.do_plume_tracking:
            gas_results = sort_well_names(gas_results, injection_wells)

        for group_str, results in gas_results.items():
            for well_name, result2 in results.items():
                full_col_name = col + "_GAS"
                if group_str != "ALL":
                    full_col_name += "_PLUME_" + group_str
                if well_name not in ("ALL", "WELL"):
                    full_col_name += "_FROM_INJ_" + well_name
                gas_df = pd.DataFrame.from_records(
                    result2, columns=["date", full_col_name]
                )
                df = pd.merge(df, gas_df, on="date")
        if dissolved_results is not None:
            if injection_wells is not None and config.do_plume_tracking:
                dissolved_results_sorted = sort_well_names(
                    dissolved_results, injection_wells
                )
            else:
                dissolved_results_sorted = dissolved_results
            for group_str, results in dissolved_results_sorted.items():
                for well_name, result2 in results.items():
                    if result2 is not None:
                        full_col_name = col + "_DISSOLVED"
                        if group_str != "ALL":
                            full_col_name += "_PLUME_" + group_str
                        if well_name not in ("ALL", "WELL"):
                            full_col_name += "_FROM_INJ_" + well_name
                        dissolved_df = pd.DataFrame.from_records(
                            result2, columns=["date", full_col_name]
                        )
                        df = pd.merge(df, dissolved_df, on="date")
    return df


def export_results(
    all_results: List[Tuple[dict, Optional[dict], Optional[str]]],
    config: Configuration,
    output_csv: Optional[str],
    case: str,
    output_format: str = OUTPUT_FORMAT_FILES,
):
    timer = Timer()
    timer.start("export_results")
    df = _collect_results_into_dataframe(
        all_results,
        config,
        config.injection_wells,
    )
    _log_results(df)
    _log_results_detailed(df)

    if output_format == OUTPUT_FORMAT_FMU_DATAIO:
        # Imported here so that fmu-dataio is only needed when it is used
        # pylint: disable-next=import-outside-toplevel
        from ccs_scripts.utils.fmu_export import TABLE_INDEX_DATE, export_table

        logging.info("\nExport results through fmu-dataio")
        file_path = export_table(
            df.fillna(0.0),  # As na_rep="0.0" in the csv file
            # Named as the csv file would be: the same table has the same name
            # with and without fmu-dataio
            name=Path(output_csv).stem if output_csv else "plume_extent",  # NBNB-AS: Why use output_csv at all for OUTPUT_FORMAT_FMU_DATAIO?
            table_index=TABLE_INDEX_DATE,
            unit="m",
        )
        logging.info(f"    - Path: {file_path}")
    else:
        output_file = _find_output_file(output_csv, case)
        logging.info("\nExport results to CSV file")
        logging.info(f"    - File path: {output_file}")
        if os.path.isfile(output_file):
            logging.info(
                "Output CSV file already exists => Will overwrite existing file"
            )
        df.to_csv(output_file, index=False, na_rep="0.0")
    timer.stop("export_results")
