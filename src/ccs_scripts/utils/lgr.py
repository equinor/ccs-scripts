import io
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import resfo
import xtgeo

from ccs_scripts.utils.utils import format_error, format_warning

# Keywords that make a standalone EGRID out of an LGR block, see read_lgr_grids()
_EGRID_HEADER_KEYWORDS = ("FILEHEAD", "MAPUNITS", "MAPAXES", "GRIDUNIT")
_LGR_GRID_KEYWORDS = ("GRIDHEAD", "COORD", "ZCORN", "ACTNUM")

# Maps of an LGR are named lgr-<LGR name>-<zone>--<property>--<date>, in the same
# folder as the maps of the main grid. Webviz recognizes LGR maps by this prefix.
LGR_MAP_PREFIX = "lgr-"


def lgr_map_name_prefix(lgr_name: str) -> str:
    """Prefix of the names of the maps of an LGR."""
    return f"{LGR_MAP_PREFIX}{lgr_name}-"


@dataclass
class LGRSection:
    """Data class for LGR sections"""

    name: str
    parent: Optional[str]
    local_cells: np.ndarray  # Child cell numbers
    host_cells: np.ndarray  # Parent cell numbers
    active_mask: np.ndarray


def read_lgr_sections(grid_file: str) -> List[LGRSection]:
    """
    Parse LGR blocks of an EGRID file for their HOSTNUM (child-to-parent cell mapping)
    and ACTNUM.
    """
    sections: List[LGRSection] = []
    current: Optional[Dict[str, Any]] = None
    for entry in resfo.lazy_read(grid_file):
        keyword = entry.read_keyword().strip()
        if keyword == "LGR":
            current = {
                "name": _first_resfo_string(entry.read_array()),
                "parent": None,
                "hostnum": None,
                "actnum": None,
            }
            continue
        if current is None:
            continue
        if keyword == "LGRPARNT":  # In case of nested LGRs
            current["parent"] = _first_resfo_string(entry.read_array())
        elif keyword == "HOSTNUM":
            current["hostnum"] = np.asarray(entry.read_array(), dtype=int).reshape(-1)
        elif keyword == "ACTNUM":
            current["actnum"] = np.asarray(entry.read_array(), dtype=int).reshape(-1)
        elif keyword == "ENDLGR":
            hostnum = current["hostnum"]
            if hostnum is None:
                raise ValueError(f"LGR {current['name']} has no HOSTNUM")
            actnum = current["actnum"]
            if actnum is None:
                active_mask = np.ones(hostnum.size, dtype=bool)
            else:
                if actnum.size != hostnum.size:
                    raise ValueError(
                        f"LGR {current['name']}: ACTNUM and HOSTNUM have "
                        "different sizes"
                    )
                active_mask = actnum > 0
            parent = current["parent"]
            if parent:  # currently nested LGRs are not supported
                raise ValueError(
                    f"LGR {current['name']} is nested inside LGR '{parent}'."
                    "Nested LGRs are not supported"
                )
            local_cells = np.arange(1, hostnum.size + 1, dtype=int)
            sections.append(
                LGRSection(
                    name=current["name"],
                    parent=parent,
                    local_cells=local_cells[active_mask],
                    host_cells=hostnum[active_mask],
                    active_mask=active_mask,
                )
            )
            current = None
    return sections


def read_lgr_grids(
    grid_file: str, names: Optional[List[str]] = None
) -> Dict[str, xtgeo.Grid]:
    """Read the geometry of LGRs in an EGRID file as standalone grids.

    xtgeo discards LGRs when reading an EGRID. Each LGR block is therefore written,
    with the header of the file, to an in-memory EGRID that xtgeo reads as an
    ordinary grid.

    Args:
        grid_file: Path to the EGRID file.
        names: LGRs to read. All LGRs if None.

    Returns:
        Dict LGR name -> grid, in the order of the EGRID file.
    """
    header: List[Tuple[str, Any]] = []
    blocks: Dict[str, List[Tuple[str, Any]]] = {}
    all_names: List[str] = []
    in_header = True
    current: Optional[str] = None
    for entry in resfo.lazy_read(grid_file):
        keyword = entry.read_keyword().strip()
        if keyword == "LGR":
            name = _first_resfo_string(entry.read_array())
            all_names.append(name)
            current = name if names is None or name in names else None
            if current is not None:
                blocks[current] = []
        elif keyword == "ENDLGR":
            current = None
        elif current is not None and keyword in _LGR_GRID_KEYWORDS:
            array = np.array(entry.read_array())
            if keyword == "GRIDHEAD":
                array[4] = 0  # LGR number; 0 is the global grid
            blocks[current].append((keyword.ljust(8), array))
        elif in_header and keyword == "GRIDHEAD":
            in_header = False
        elif in_header and keyword in _EGRID_HEADER_KEYWORDS:
            header.append((keyword.ljust(8), entry.read_array()))

    missing = [name for name in names or [] if name not in blocks]
    if missing:
        raise ValueError(
            format_error(
                f"LGR(s) {', '.join(missing)} not found in {grid_file}. "
                f"Available LGRs: {', '.join(all_names) or 'none'}."
            )
        )
    grids: Dict[str, xtgeo.Grid] = {}
    for name, records in blocks.items():
        found = {keyword.strip() for keyword, _ in records}
        missing_keywords = [
            kw for kw in ("GRIDHEAD", "COORD", "ZCORN") if kw not in found
        ]
        if missing_keywords:
            raise ValueError(
                format_error(
                    f"LGR {name} in {grid_file} has no "
                    f"{', '.join(missing_keywords)}; cannot read its geometry."
                )
            )
        buffer = io.BytesIO()
        resfo.write(
            buffer, header + records + [("ENDGRID ", np.array([], dtype=np.int32))]
        )
        buffer.seek(0)
        grids[name] = xtgeo.grid_from_file(buffer, fformat="egrid")
    return grids


def _first_resfo_string(values: Any) -> str:
    value = np.asarray(values).reshape(-1)[0]
    # the start of the array is a bytes object, so we decode it
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode().strip()
    return str(value).strip()


def active_lookup_by_egrid_index(active_cells: np.ndarray) -> np.ndarray:
    """Map EGRID global cell numbers to the active-array order used by xtgeo."""
    lookup = np.full(active_cells.size, -1, dtype=int)
    active_ijk = np.argwhere(active_cells)
    nx, ny, _ = active_cells.shape
    egrid_indices = (
        active_ijk[:, 0] + nx * active_ijk[:, 1] + nx * ny * active_ijk[:, 2]
    )
    lookup[egrid_indices] = np.arange(len(active_ijk))
    return lookup


def read_lgr_unrst_property(
    unrst_file: str,
    keyword: str,
    dates: Optional[List[str]],
    sections: List[LGRSection],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Read keyword values in active LGR cells, by date and LGR name.

    Args:
        unrst_file: Path to the UNRST file.
        keyword: Property keyword, e.g. "SGAS".
        dates: Dates to extract, as YYYYMMDD strings. All report dates if None.
        sections: LGR sections from read_lgr_sections().

    Returns:
        Dict date -> LGR name -> values in active LGR cells.
    """
    masks = {s.name: s.active_mask for s in sections}
    wanted = None if dates is None else set(dates)
    result: Dict[str, Dict[str, np.ndarray]] = {}
    report_dates: List[str] = []
    date: Optional[str] = None
    lgr_name: Optional[str] = None
    for entry in resfo.lazy_read(unrst_file):
        kw = entry.read_keyword().strip()
        if kw == "SEQNUM":
            date, lgr_name = None, None
        elif kw == "INTEHEAD" and date is None:
            head = np.asarray(entry.read_array())
            date = f"{head[66]:04d}{head[65]:02d}{head[64]:02d}"
            report_dates.append(date)
        elif kw == "LGR":
            lgr_name = _first_resfo_string(entry.read_array())
        elif kw == "ENDLGR":  # Eclipse closes LGR blocks, Cirrus does not
            lgr_name = None
        elif (
            kw == keyword
            and lgr_name is not None
            and lgr_name in masks
            and date is not None
            and (wanted is None or date in wanted)
        ):
            values = np.asarray(entry.read_array(), dtype=float).reshape(-1)
            result.setdefault(date, {})[lgr_name] = align_lgr_values(
                values, masks[lgr_name], f"{keyword} in LGR {lgr_name}"
            )
    for date_ in report_dates if dates is None else dates:
        missing = [name for name in masks if name not in result.get(date_, {})]
        if missing:
            logging.warning(
                format_warning(
                    f"WARNING: {keyword} not found in {unrst_file} for date {date_} "
                    f"in LGR(s) {', '.join(missing)}. Check that {date_} is a report "
                    f"step and that {keyword} is in RPTRST; no LGR maps for this date."
                )
            )
    return result


def align_lgr_values(
    values: np.ndarray, active_mask: np.ndarray, label: str
) -> np.ndarray:
    """Return the values in active LGR cells.

    Args:
        values: Values for all LGR cells or only for the active ones.
        active_mask: Active-cell mask of the LGR.
        label: Description of the values, used in the error message.

    Returns:
        Values in active LGR cells.
    """
    if values.size == active_mask.size:
        return values[active_mask]
    if values.size == int(active_mask.sum()):
        return values
    raise ValueError(
        f"{label} has {values.size} values, but the LGR has {active_mask.size} "
        f"cells ({int(active_mask.sum())} active)."
    )


def lgr_values_to_gridprop(
    grid: xtgeo.Grid,
    active_mask: np.ndarray,
    values: np.ndarray,
    name: str,
    date: Optional[str] = None,
) -> xtgeo.GridProperty:
    """Make a grid property on an LGR grid from values in its active cells.

    Args:
        grid: LGR grid from read_lgr_grids().
        active_mask: Active-cell mask of the LGR, in EGRID cell order.
        values: Values in active LGR cells, e.g. from read_lgr_unrst_property().
        name: Property name.
        date: Date as a YYYYMMDD string, if any.

    Returns:
        Grid property, masked in inactive cells.
    """
    if active_mask.size != grid.ntotal:
        raise ValueError(
            f"LGR active mask has {active_mask.size} cells, but the LGR grid has "
            f"{grid.ntotal}."
        )
    full = np.zeros(active_mask.size)
    full[active_mask] = align_lgr_values(values, active_mask, name)
    shape = tuple(grid.dimensions)
    # EGRID cell order is i fastest, then j, then k
    values_3d = np.ma.array(
        full.reshape(shape, order="F"), mask=~active_mask.reshape(shape, order="F")
    )
    return xtgeo.GridProperty(grid, name=name, date=date, values=values_3d)
