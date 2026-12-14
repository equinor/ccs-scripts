#!/usr/bin/env python
import dataclasses
import logging
import os
import pathlib
import sys
import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import xtgeo
from xtgeo.common import XTGeoDialog

from ccs_scripts.aggregate import _config, _grid_aggregation
from ccs_scripts.aggregate._config import (
    AggregationMethod,
    ComputeSettings,
    Input,
    MapSettings,
    Output,
    Zonation,
)
from ccs_scripts.aggregate._parser import (
    create_map_template,
    extract_properties,
    extract_zonations,
    process_arguments,
)
from ccs_scripts.aggregate._utils import log_input_configuration
from ccs_scripts.utils.lgr import (
    lgr_values_to_gridprop,
    read_lgr_grids,
    read_lgr_sections,
    read_lgr_unrst_property,
)
from ccs_scripts.utils.timer import Timer
from ccs_scripts.utils.utils import format_error, format_warning
from ccs_scripts.utils.xtgeo_logging import setup_xtgeo_logging

setup_xtgeo_logging()

_XTG = XTGeoDialog()

# LGR maps go to <mapfolder>/lgr/<LGR name>; webviz looks for LGR maps there
LGR_MAP_FOLDER = "lgr"


def write_plot_using_plotly(surf: xtgeo.RegularSurface, filename: pathlib.Path):
    """
    Writes a 2D map to an html using the plotly library
    """
    # pylint: disable=import-outside-toplevel
    import plotly.express as px

    x_nodes = surf.xori + np.arange(0, surf.ncol) * surf.xinc
    y_nodes = surf.yori + np.arange(0, surf.nrow) * surf.yinc
    px.imshow(
        surf.values.filled(np.nan).T, x=x_nodes, y=y_nodes, origin="lower"
    ).write_html(filename.with_suffix(".html"), include_plotlyjs="cdn")


def write_plot_using_quickplot(surf: xtgeo.RegularSurface, filename: pathlib.Path):
    """
    Writes a 2D map using quickplot from xtgeoviz
    """
    # pylint: disable=import-outside-toplevel
    from xtgeoviz import quickplot

    if surf.values.count() >= 5:
        quickplot(surf, filename=filename.with_suffix(".png"))


def _check_input(computesettings: ComputeSettings) -> None:
    if not computesettings.aggregate_map and not computesettings.indicator_map:
        error_text = (
            "As neither indicator_map nor aggregate_map were requested,"
            " no map is produced"
        )
        raise Exception(format_error(error_text))


def _log_grid_info(grid: xtgeo.Grid) -> None:
    timer = Timer()
    timer.start("logging")
    col1 = 25
    logging.info("\nGrid read from file:")
    logging.info(
        f"{'  - Name':<{col1}} : {grid.name if grid.name is not None else '-'}"
    )
    logging.info(f"{'  - Number of columns (x)':<{col1}} : {grid.ncol}")
    logging.info(f"{'  - Number of rows (y)':<{col1}} : {grid.nrow}")
    logging.info(f"{'  - Number of layers':<{col1}} : {grid.nlay}")
    logging.info(
        f"{'  - Units':<{col1}} : "
        f"{grid.units.name.lower() if grid.units is not None else '?'}"
    )
    timer.stop("logging")


def _log_properties_info(properties: List[xtgeo.GridProperty]) -> None:
    timer = Timer()
    timer.start("logging")

    name_width = 4
    if properties:
        name_width = max(
            len(p.name.split("--")[0] if "--" in p.name else p.name) for p in properties
        )
    name_width = max(name_width, len("Name"))

    logging.info("\nProperties read from file:")  # NBNB-AS: Not always from file
    logging.info(
        f"\n{'Name':<{name_width}} {'Date':>10} {'Mean':>10} {'Max':>10} "
        f"{'n_values':>10} {'n_masked':>10}"
    )
    separator_length = name_width + 10 + 10 + 10 + 10 + 10 + 5  # 5 for spaces
    logging.info("-" * separator_length)
    for p in properties:
        n_values = p.values.count()
        name_stripped = p.name.split("--")[0] if "--" in p.name else p.name
        mean_val = f"{p.values.mean():.3f}" if n_values > 0 else "-"
        max_val = f"{p.values.max():.3f}" if n_values > 0 else "-"
        logging.info(
            f"{name_stripped:<{name_width}} "
            f"{p.date if p.date is not None else '-':>10} "
            f"{mean_val:>10} "
            f"{max_val:>10} "
            f"{n_values:>10} "
            f"{np.ma.count_masked(p.values):>10}"
        )
    timer.stop("logging")


def _log_surfaces_exported(
    surfs: List[xtgeo.RegularSurface], zone_names: List[str], map_type: str
) -> None:
    timer = Timer()
    timer.start("logging")
    categories = [s.name.split("--") for s in surfs]
    types = set([v[1] for v in categories])
    logging.info(f"\nDone exporting {len(surfs)} {map_type} maps")
    logging.info(f"  - {len(types):>2} types: {', '.join(types)}")
    logging.info(f"  - {len(zone_names):>2} zones: {', '.join(zone_names)}")
    dates = list(
        set([v[2] for v in categories if len(v) > 2])
    )  # Static properties don't have dates
    if len(dates) > 0:
        dates.sort()
        logging.info(f"  - {len(dates):>2} dates: {', '.join(dates)}")
    timer.stop("logging")


def generate_maps(
    input_: Input,
    zonation: Zonation,
    computesettings: ComputeSettings,
    map_settings: MapSettings,
    output: Output,
    preloaded_properties: Optional[List[xtgeo.GridProperty]] = None,
    preloaded_grid: Optional[xtgeo.Grid] = None,
):
    """
    Calculate and write aggregated property maps to file
    """
    timer = Timer()
    _check_input(computesettings)
    logging.info("\nReading grid, properties and zone(s)")
    timer.start("read_xtgeo_grid")
    if preloaded_grid is None:
        grid = xtgeo.grid_from_file(input_.grid)
    else:
        grid = preloaded_grid
    timer.stop("read_xtgeo_grid")
    _log_grid_info(grid)

    if preloaded_properties is None:
        timer.start("extract_properties")
        properties = extract_properties(input_.properties, grid, input_.dates)
        timer.stop("extract_properties")
    else:
        properties = []
        for _p in preloaded_properties:
            _c = _p.copy()
            _c.date, _c.name = _p.date, _p.name
            properties.append(_c)
        _apply_lower_thresholds(properties, input_.properties)
    _log_properties_info(properties)

    _filters: List[Tuple[str, Optional[Union[np.ndarray, None]]]] = []
    if computesettings.all:
        _filters.append(("all", None))
    if computesettings.zone:
        _filters += extract_zonations(zonation, grid)
        logging.info("\nNumber of grid cells for each zone")
        for filt in _filters:
            if filt[0] == "all" or filt[1] is None:
                continue
            logging.info(
                f"{filt[0]:<14}: {np.count_nonzero(filt[1]):>9} "
                f"({100.0 * np.count_nonzero(filt[1]) / len(filt[1]):.1f} %)"
            )

    logging.info(
        f"\nGenerating property maps for: {', '.join([f[0] for f in _filters])}"
    )
    xn, yn, p_maps = _grid_aggregation.aggregate_maps(
        create_map_template(map_settings),
        grid,
        properties,
        _filters,
        computesettings.aggregation,
        computesettings.weight_by_dz,
    )
    logging.info("\nDone calculating properties")
    if preloaded_properties is None:
        # Preserve legacy naming for standard aggregate flow
        prop_tags = [
            _property_tag(
                p.name,
                computesettings.aggregation,
                output.aggregation_tag,
            )
            for p in properties
        ]
    else:
        # In-memory CO2 mass path needs date in name to avoid overwriting
        prop_tags = [
            _property_tag(
                _name_with_date(p), computesettings.aggregation, output.aggregation_tag
            )
            for p in properties
        ]
    if computesettings.aggregate_map:
        surfs = _ndarray_to_regsurfs(
            [f[0] for f in _filters],
            prop_tags,
            xn,
            yn,
            p_maps,
            output.lowercase,
        )
        _write_surfaces(
            surfs,
            output.mapfolder,
            output.plotfolder,
            output.use_plotly,
            output.replace_masked_with_zero,
        )
        _log_surfaces(surfs)
        _log_surfaces_exported(surfs, [f[0] for f in _filters], "aggregate")
    if computesettings.indicator_map:
        prop_tags_indicator = [p.replace("max", "indicator") for p in prop_tags]
        p_maps_indicator = [
            [np.where(np.isfinite(p), 1, 0) for p in map_] for map_ in p_maps
        ]
        surfs_indicator = _ndarray_to_regsurfs(
            [f[0] for f in _filters],
            prop_tags_indicator,
            xn,
            yn,
            p_maps_indicator,
            output.lowercase,
        )
        _write_surfaces(
            surfs_indicator,
            output.mapfolder,
            output.plotfolder,
            output.use_plotly,
            output.replace_masked_with_zero,
        )
        _log_surfaces_exported(surfs_indicator, [f[0] for f in _filters], "indicator")


def _property_tag(prop: str, agg_method: AggregationMethod, agg_tag: bool):
    agg = f"{agg_method.value}_" if agg_tag else ""
    return f"{agg}{prop}"


def _name_with_date(prop: xtgeo.GridProperty) -> str:
    """
    Ensure date is part of property tag used for output map names.
    File-based extraction often embeds date in prop.name already, while
    preloaded properties may carry date only in prop.date.
    """
    name = prop.name if prop.name is not None else "property"
    if prop.date is not None and "--" not in name:
        return f"{name}--{prop.date}"
    return name


# pylint: disable=too-many-arguments
def _ndarray_to_regsurfs(
    filter_names: List[str],
    prop_names: List[str],
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    maps: List[List[np.ndarray]],
    lowercase: bool,
) -> List[xtgeo.RegularSurface]:
    timer = Timer()
    timer.start("ndarray_to_regsurfs")
    out = [
        xtgeo.RegularSurface(
            ncol=x_nodes.size,
            nrow=y_nodes.size,
            xinc=x_nodes[1] - x_nodes[0],
            yinc=y_nodes[1] - y_nodes[0],
            xori=x_nodes[0],
            yori=y_nodes[0],
            values=np.ma.array(map_, mask=np.isnan(map_)),
            name=_deduce_surface_name(fn, prop, lowercase),
        )
        for fn, inner in zip(filter_names, maps)
        for prop, map_ in zip(prop_names, inner)
    ]
    timer.stop("ndarray_to_regsurfs")
    return out


def _deduce_surface_name(filter_name, property_name, lowercase):
    name = f"{filter_name}--{property_name}"
    if lowercase:
        name = name.lower()
    return name


def _log_surfaces(surfaces: List[xtgeo.RegularSurface]):
    name_width = max(len(s.name) for s in surfaces) if surfaces else 4
    name_width = max(name_width, len("Name"))

    logging.info("\nSummary of calculated 2D maps:")
    logging.info(
        f"\n{'Name':<{name_width}} {'Mean':>10} {'Max':>10} "
        f"{'n_values':>10} {'n_pos':>10} {'n_masked':>10}"
    )
    separator_length = name_width + 10 + 10 + 10 + 10 + 10 + 5  # 5 for spaces
    logging.info("-" * separator_length)
    for s in surfaces:
        n_values = s.values.count()
        n_pos = np.sum(s.values > 1e-10) if n_values != 0 else 0
        mean_val = f"{s.values.mean():.3f}" if n_values > 0 else "-"
        max_val = f"{s.values.max():.3f}" if n_values > 0 else "-"
        txt = f"{s.name:<{name_width}} {mean_val:>10} {max_val:>10} "
        txt += f"{n_values:>10} {n_pos:>10} {np.ma.count_masked(s.values):>10}"
        if "all" in s.name:
            logging.info(txt)
        else:
            logging.debug(txt)


def _write_surfaces(
    surfaces: List[xtgeo.RegularSurface],
    map_folder: str,
    plot_folder: Optional[str],
    use_plotly: bool,
    replace_masked_with_zero: bool = True,
):
    timer = Timer()
    timer.start("write_surfaces")
    logging.info("\nWriting to map folder")
    logging.info(f"     Path         : {map_folder}")
    if not os.path.isabs(map_folder):
        logging.info(f"     Absolute path: {os.path.abspath(map_folder)}")
    # Note: Error handling of invalid map folder happens earlier

    if plot_folder:
        logging.info("\nWriting to plot folder")
        logging.info(f"     Path         : {plot_folder}")
        if not os.path.isabs(plot_folder):
            logging.info(f"     Absolute path: {os.path.abspath(plot_folder)}")
        if not os.path.exists(plot_folder):
            warning_text = "WARNING: Specified plot folder does not exist"
            logging.warning(format_warning(warning_text))

    for surface in surfaces:
        if replace_masked_with_zero:
            surface.values = surface.values.filled(0)
        with warnings.catch_warnings():
            # Can ignore xtgeo-warning for few/zero active nodes
            # (can happen for first map, before injection)
            warnings.filterwarnings("ignore", message=r"Number of maps nodes are*")
            surface.to_file(
                (pathlib.Path(map_folder) / surface.name).with_suffix(".gri")
            )
        if plot_folder and os.path.exists(plot_folder):
            pn = pathlib.Path(plot_folder) / surface.name
            if use_plotly:
                write_plot_using_plotly(surface, pn)
            else:
                write_plot_using_quickplot(surface, pn)
    timer.stop("write_surfaces")


def generate_from_config(config: _config.RootConfig):
    """
    Wrapper around `generate_maps` based on a configuration object (RootConfig)
    """
    # Read LGR grids first, so that unknown LGR names fail before any map is made
    lgr_grids = _read_lgr_grids_for_maps(config) if config.lgr_maps else {}
    generate_maps(
        config.input,
        config.zonation,
        config.computesettings,
        config.mapsettings,
        config.output,
    )
    if lgr_grids:
        generate_lgr_maps(config, lgr_grids)


def _read_lgr_grids_for_maps(config: _config.RootConfig) -> Dict[str, xtgeo.Grid]:
    """
    The LGRs of the grid, as standalone grids. LGRs are only read from EGRID files;
    other grid files give no LGR maps.
    """
    grid_file = config.input.grid
    listed = [lgr.name for lgr in config.lgr_settings]
    if pathlib.Path(grid_file).suffix.upper() != ".EGRID":
        if listed:
            error_text = (
                f"'lgr_settings' lists LGR(s) {', '.join(listed)}, but LGRs are "
                f"only read from EGRID files, and the grid is {grid_file}."
            )
            raise ValueError(format_error(error_text))
        logging.info("\nNo LGR maps: LGRs are only read from EGRID files.")
        return {}
    lgr_grids = read_lgr_grids(grid_file)
    missing = [name for name in listed if name not in lgr_grids]
    if missing:
        error_text = (
            f"LGR(s) in 'lgr_settings' not found in {grid_file}: "
            f"{', '.join(missing)}. Available LGRs: {', '.join(lgr_grids) or 'none'}."
        )
        raise ValueError(format_error(error_text))
    return lgr_grids


def generate_lgr_maps(
    config: _config.RootConfig, lgr_grids: Dict[str, xtgeo.Grid]
) -> None:
    """
    Write maps of each LGR in `lgr_grids` to <mapfolder>/lgr/<LGR name>. LGR cell
    values are read from the UNRST file, so only properties from UNRST files are
    mapped, and only for the whole LGR (no zones). The map settings of an LGR are
    those in `lgr_settings`, or else the pixel-to-cell-size ratio of the main maps.
    """
    specs, skipped = _lgr_property_specs(config.input.properties)
    _log_lgr_maps_summary(list(lgr_grids), specs, skipped, config.computesettings.zone)
    if not specs:
        return
    computesettings = dataclasses.replace(config.computesettings, all=True, zone=False)
    sections = read_lgr_sections(config.input.grid)
    active_masks = {s.name: s.active_mask for s in sections}
    dates = config.input.dates if len(config.input.dates) > 0 else None
    values_by_spec = [
        read_lgr_unrst_property(spec.source, str(spec.name), dates, sections)
        for spec in specs
    ]
    map_settings = {
        lgr.name: lgr.mapsettings
        for lgr in config.lgr_settings
        if lgr.mapsettings is not None
    }
    inherited = MapSettings(pixel_to_cell_ratio=config.mapsettings.pixel_to_cell_ratio)
    for name, lgr_grid in lgr_grids.items():
        logging.info(f"\nGenerating maps for LGR {name}")
        properties: List[xtgeo.GridProperty] = []
        for spec, values in zip(specs, values_by_spec):
            props = [
                lgr_values_to_gridprop(
                    lgr_grid,
                    active_masks[name],
                    by_lgr[name],
                    str(spec.name),
                    date,
                )
                for date, by_lgr in sorted(values.items())
                if name in by_lgr
            ]
            _apply_lower_thresholds(props, [spec] * len(props))
            properties += props
        if not properties:
            logging.warning(
                format_warning(f"WARNING: No property values found for LGR {name}")
            )
            continue
        generate_maps(
            Input(grid=config.input.grid, dates=config.input.dates),
            Zonation(),
            computesettings,
            map_settings.get(name, inherited),
            _lgr_output(config.output, name),
            preloaded_properties=properties,
            preloaded_grid=lgr_grid,
        )


def _lgr_property_specs(
    properties: Optional[List[_config.Property]],
) -> Tuple[List[_config.Property], List[str]]:
    """
    The properties that can be mapped for LGRs (named and from an UNRST file), and
    the names of the other properties.
    """
    specs: List[_config.Property] = []
    skipped: List[str] = []
    for spec in _distribute_config_property(properties) or []:
        if spec.name is None or not spec.source.upper().endswith(".UNRST"):
            skipped.append(str(spec.name or pathlib.Path(spec.source).name))
            continue
        specs.append(spec)
    return specs, skipped


def _log_lgr_maps_summary(
    lgr_names: List[str],
    specs: List[_config.Property],
    skipped: List[str],
    zones: bool,
) -> None:
    mapped = ", ".join(str(spec.name) for spec in specs) or "none"
    txt = f"\nLGR maps ({', '.join(lgr_names)}): {mapped}"
    if skipped:
        txt += f"; skipped {', '.join(skipped)} (not from an UNRST file)"
    if zones and specs:
        txt += "; 'all' only (no zones)"
    logging.info(txt)


def _lgr_output(output: Output, lgr_name: str) -> Output:
    map_folder = pathlib.Path(output.mapfolder) / LGR_MAP_FOLDER / lgr_name
    map_folder.mkdir(parents=True, exist_ok=True)
    plot_folder = None
    if output.plotfolder is not None:
        plot_folder = pathlib.Path(output.plotfolder) / LGR_MAP_FOLDER / lgr_name
        # Missing plot folder: no plots, with a warning when writing the surfaces
        if pathlib.Path(output.plotfolder).is_dir():
            plot_folder.mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(
        output,
        mapfolder=str(map_folder),
        plotfolder=None if plot_folder is None else str(plot_folder),
    )


def _apply_lower_thresholds(
    properties: List[xtgeo.GridProperty],
    property_spec: Optional[List[_config.Property]],
) -> None:
    """
    Apply lower-threshold masking on already-loaded properties.
    Mirrors logic in _parser.extract_properties.
    """
    if property_spec is None:
        return
    for spec, prop in zip(property_spec, properties):
        if spec.lower_threshold is None:
            continue
        if not isinstance(prop.values.mask, np.ndarray):
            prop.values.mask = np.asarray(prop.values.mask)
        prop.values.mask[np.abs(prop.values) < spec.lower_threshold] = True


def _distribute_config_property(
    properties: Optional[List[_config.Property]],
) -> Union[List[_config.Property], None]:
    if properties is None:
        return properties
    distributed_props = []
    for prop in properties:
        if not isinstance(prop.name, list):
            distributed_props.append(prop)
            continue
        if isinstance(prop.lower_threshold, list):
            if len(prop.name) == len(prop.lower_threshold):
                distributed_props.extend(
                    [
                        _config.Property(prop.source, name, threshold)
                        for name, threshold in zip(prop.name, prop.lower_threshold)
                    ]
                )
            elif len(prop.lower_threshold) == 1:
                logging.info(
                    f"Only one value of threshold for {str(len(prop.name))} "
                    f"properties. The same threshold will be assumed for all the "
                    f"properties."
                )
                distributed_props.extend(
                    [
                        _config.Property(prop.source, name, threshold)
                        for name, threshold in zip(prop.name, prop.lower_threshold)
                    ]
                )
            else:
                error_text = (
                    f"{str(len(prop.lower_threshold))} values of co2_threshold "
                    f"provided, but {str(len(prop.name))} properties in config"
                    f" file input. Fix the amount of values in co2_threshold or "
                    f"the amount of properties in config file"
                )
                raise Exception(format_error(error_text))
        elif isinstance(prop.lower_threshold, (float, int)):
            logging.info(
                f"Only one value of threshold for {str(len(prop.name))} "
                f"properties. The same threshold will be assumed for all the "
                f"properties."
            )
            distributed_props.extend(
                [
                    _config.Property(prop.source, name, prop.lower_threshold)
                    for name in prop.name
                ]
            )
        else:
            raise Exception(format_error("Unsupported type for lower_threshold"))

    return distributed_props


def _init_timer():
    timer = Timer()
    timer.reset_timings()
    timer.code_parts = {
        "read_xtgeo_grid": "Aggregate: Read grid using xtgeo",
        "extract_properties": "Aggregate: Extract properties from files",
        "aggregate_maps": "Aggregate: Aggregate 3D grid to 2D maps",
        "ndarray_to_regsurfs": "Aggregate: Convert results to xtgeo.RegularSurface",
        "write_surfaces": "Aggregate: Write maps to files",
        "logging": "Various logging",
    }


def main(arguments=None):
    """
    Main function that wraps `generate_from_config` with argument parsing
    """
    if arguments is None:
        arguments = sys.argv[1:]
    _init_timer()
    timer = Timer()
    timer.start("total")

    config_ = process_arguments(arguments, map_type="aggregate")
    config_.input.properties = _distribute_config_property(config_.input.properties)
    log_input_configuration(config_, map_type="aggregate")
    generate_from_config(config_)

    timer.stop("total")
    timer.report()


if __name__ == "__main__":
    main()
