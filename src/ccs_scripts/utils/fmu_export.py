"""Thin wrapper around fmu-dataio ExportData for ccs-scripts outputs.

No fmu-dataio "Standard Result" schema exists for CCS/CO2 content yet, so this is
deliberately freeform ExportData usage (content="property"), not a custom
serializer - fmu-dataio itself already knows how to handle xtgeo.RegularSurface,
pandas.DataFrame and xtgeo.Grid/GridProperty objects.
Extend _CONTENT_MAP when a new property is added; keep the content decision here
instead of scattering string checks elsewhere.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import xtgeo
from fmu.dataio import ExportData

from ccs_scripts.aggregate._migration_time import MIGRATION_TIME_PNAME

# Common content type for ccs-scripts table exports:
TABLE_CONTENT_TYPE = "co2_migration"
WORKFLOW = "ccs-scripts"

# Name of the exported 3D grid holding the CO2 mass properties. Grids are looked
# up by name, so it must be unique within a realization, and in particular differ
# from the simulation case name sim2sumo uses for the grid it uploads.
CO2_MASS_GRID_NAME = "co2_mass_grid"

# Index (key) columns of the exported tables:
TABLE_INDEX_DATE = ["date"]  # plume_extent, plume_area, plume_tracking
TABLE_INDEX_CONTAINMENT = [  # plume_mass, plume_cell_volume, plume_actual_volume
    "date",
    "phase",
    "containment",
    "zone",
    "region",
    "plume_group",
]


@dataclass(frozen=True)
class ContentTag:
    content: str
    unit: str = ""


# Keyed by the property name ccs-scripts already uses internally (see
# aggregate._co2_mass.MapName for the co2_mass_* values). Matched by suffix
# against the property part of a surface name, since aggregation-method
# prefixes (e.g. "mean_", "max_") may precede it.
_CO2_MASS_TAG = ContentTag("property", "tons")
_CONTENT_MAP: Dict[str, ContentTag] = {
    "co2_mass_total": _CO2_MASS_TAG,
    "co2_mass_dissolved_water_phase": _CO2_MASS_TAG,
    "co2_mass_dissolved_oil_phase": _CO2_MASS_TAG,
    "co2_mass_gas_phase": _CO2_MASS_TAG,
    "co2_mass_trapped_gas_phase": _CO2_MASS_TAG,
    "co2_mass_free_gas_phase": _CO2_MASS_TAG,
}

# Migration time maps are named "MigrationTime_<property>" (see
# aggregate._migration_time), possibly lowercased and/or with an aggregation
# prefix. They must be matched before _CONTENT_MAP, since e.g.
# "MigrationTime_co2_mass_total" would otherwise match "co2_mass_total".
_MIGRATION_TIME_TAG = ContentTag("property", "years")


def _tag_for(property_key: str) -> ContentTag:
    if MIGRATION_TIME_PNAME.lower() in property_key.lower():
        return _MIGRATION_TIME_TAG
    for known_key, tag in _CONTENT_MAP.items():
        if property_key.endswith(known_key):
            return tag
    # Fall back to a generic property tag rather than hard-failing: aggregate
    # maps cover an open-ended set of grid properties (SWAT, PORO, ...) that
    # can't all be enumerated up front.
    return ContentTag("property")


def filter_property_and_date_from_surface_name(
    name: str,
) -> Tuple[Optional[str], str, Optional[str]]:
    """Split a "{filter}--{property}[--{date}]" surface name (see
    grid3d_aggregate_map._deduce_surface_name / _name_with_date) into the
    filter name (e.g. "all", or a zone name), the property key used for
    content lookup, and the date if present.
    """
    parts = name.split("--")
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], parts[1], None
    return None, parts[0], None


def export_surface(
    surface: xtgeo.RegularSurface,
    property_key: str,
    date: Optional[str] = None,
    filter_name: Optional[str] = None,
) -> str:
    tag = _tag_for(property_key)
    exporter = ExportData(
        content=tag.content,
        content_metadata={"attribute": property_key, "is_discrete": False},
        name=filter_name or property_key,
        tagname=property_key,
        unit=tag.unit,
        vertical_domain="depth",
        timedata=[[date]] if date else None,
        workflow=WORKFLOW,
    )
    return str(exporter.export(surface))


def export_grid(grid: xtgeo.Grid, name: str) -> str:
    """Export a 3D grid geometry through fmu-dataio (as a ROFF file) and return
    the path it was written to.

    The returned path is what export_grid_property needs as geometry.
    """
    exporter = ExportData(
        content="depth",
        name=name,
        vertical_domain="depth",
        workflow=WORKFLOW,
    )
    return str(exporter.export(grid))


def export_grid_property(
    grid_property: xtgeo.GridProperty,
    property_key: str,
    geometry: str,
    date: Optional[str] = None,
) -> str:
    """Export a 3D grid property through fmu-dataio (as a ROFF file) and return
    the path it was written to.

    geometry is the path to the grid the property belongs to, as returned by
    export_grid. The link is stored in the metadata, and is what consumers
    (e.g. Webviz) use to find the properties of a grid.

    The property is identified by name (property_key) and date, so the date
    must not be part of property_key.
    """
    tag = _tag_for(property_key)
    exporter = ExportData(
        content=tag.content,
        content_metadata={
            "attribute": property_key,
            "is_discrete": grid_property.isdiscrete,
        },
        name=property_key,
        unit=tag.unit,
        vertical_domain="depth",
        timedata=[[date]] if date else None,
        geometry=geometry,
        workflow=WORKFLOW,
    )
    return str(exporter.export(grid_property))


def export_table(
    table: pd.DataFrame,
    name: str,
    table_index: List[str],
    unit: str = "",
    tagname: str = "",
) -> str:
    """Export a table through fmu-dataio and return the path it was written to.

    Tables are exported with content "co2_migration". fmu-dataio has no standard
    table index for that content, so the index (key) columns must be given
    explicitly through table_index, e.g. TABLE_INDEX_DATE or
    TABLE_INDEX_CONTAINMENT.

    The optional tagname separates several exports with the same name from one
    realization; the file is then named "<name>--<tagname>.csv".
    """
    exporter = ExportData(
        content=TABLE_CONTENT_TYPE,
        name=name,
        tagname=tagname,
        unit=unit,
        table_index=table_index,
        workflow=WORKFLOW,
    )
    return str(exporter.export(table))
