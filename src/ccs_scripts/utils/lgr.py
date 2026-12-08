from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import logging
import numpy as np
import resfo

from ccs_scripts.utils.utils import format_warning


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
    dates: List[str],
    sections: List[LGRSection],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Read keyword values in active LGR cells, by date and LGR name.

    Args:
        unrst_file: Path to the UNRST file.
        keyword: Property keyword, e.g. "SGAS".
        dates: Dates to extract, as YYYYMMDD strings.
        sections: LGR sections from read_lgr_sections().

    Returns:
        Dict date -> LGR name -> values in active LGR cells.
    """
    masks = {s.name: s.active_mask for s in sections}
    wanted = set(dates)
    result: Dict[str, Dict[str, np.ndarray]] = {}
    date: Optional[str] = None
    lgr_name: Optional[str] = None
    for entry in resfo.lazy_read(unrst_file):
        kw = entry.read_keyword().strip()
        if kw == "SEQNUM":
            date, lgr_name = None, None
        elif kw == "INTEHEAD" and lgr_name is None:
            head = np.asarray(entry.read_array())
            date = f"{head[66]:04d}{head[65]:02d}{head[64]:02d}"
        elif kw == "LGR":
            lgr_name = _first_resfo_string(entry.read_array())
        elif (
            kw == keyword
            and lgr_name in masks
            and date in wanted
            and lgr_name is not None
            and date is not None
        ):
            values = np.asarray(entry.read_array(), dtype=float).reshape(-1)
            result.setdefault(date, {})[lgr_name] = align_lgr_values(
                values, masks[lgr_name], f"{keyword} in LGR {lgr_name}"
            )
    for date_ in dates:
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
