# pylint: disable=missing-class-docstring
"""
Configuration for the `aggregate` module. Starting from `RootConfig`, it is possible to
deduce mandatory and optional parameters, as well as default values for whatever is not
explicitly provided.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from ccs_scripts.utils.utils import format_error

DEFAULT_LOWER_THRESHOLD = 1e-10
DEFAULT_LOWER_THRESHOLD_DISSOLVED = 0.0005


class AggregationMethod(Enum):
    """
    Enum representing the available aggregation methods for `grid3d_aggregate_map`
    """

    MAX = "max"
    MIN = "min"
    MEAN = "mean"
    SUM = "sum"
    DISTRIBUTE = "distribute"


class MapOutputFormat(Enum):
    """
    Enum representing how maps produced by `grid3d_aggregate_map` are written:
    as plain files on disk, or exported through fmu-dataio (with FMU metadata).
    """

    FILES = "files"
    FMU_DATAIO = "fmu-dataio"


@dataclass
class Property:
    source: str
    name: Optional[str] = None
    lower_threshold: Optional[float] = DEFAULT_LOWER_THRESHOLD

    def __post_init__(self):
        if isinstance(self.lower_threshold, str):
            self.lower_threshold = float(self.lower_threshold)


@dataclass
class Input:
    grid: str
    properties: Optional[List[Property]] = None
    dates: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.dates = [str(d).replace("-", "") for d in self.dates]
        if (
            self.properties is not None
            and len(self.properties) > 0
            and isinstance(self.properties[0], dict)
        ):
            self.properties = [Property(**p) for p in self.properties]


@dataclass
class ZProperty:
    source: str
    name: Optional[str] = None
    zones: List[Dict[str, List[int]]] = field(default_factory=list)


@dataclass
class Zonation:
    zproperty: Optional[ZProperty] = None
    zranges: List[Dict[str, Tuple[int, int]]] = field(default_factory=list)

    def __post_init__(self):
        if self.zproperty is None or isinstance(self.zproperty, ZProperty):
            return
        self.zproperty = ZProperty(**self.zproperty)


@dataclass
class ComputeSettings:
    aggregation: AggregationMethod = AggregationMethod.MAX
    weight_by_dz: bool = False
    all: bool = True
    zone: bool = True
    aggregate_map: bool = True
    indicator_map: bool = False

    def __post_init__(self):
        if isinstance(self.aggregation, str):
            # pylint: disable=no-member
            self.aggregation = AggregationMethod(self.aggregation.lower())
        if self.all is False and self.zone is False:
            error_text = (
                "Both 'all' and 'zone' is turned off, meaning no maps will be computed"
            )
            raise ValueError(format_error(error_text))


@dataclass
class CO2MassSettings:
    unrst_source: str
    init_source: str
    maps: Optional[List[str]] = None
    residual_trapping: bool = False
    cirrus_info_file: Optional[str] = None
    calculate_migration_time_map: bool = False
    migration_time_threshold: Optional[float] = None  # In tons

    def __post_init__(self):
        if self.migration_time_threshold is not None:
            self.migration_time_threshold = float(self.migration_time_threshold)


@dataclass
class MigrationTimeSettings:
    first_injection_year: Optional[int] = None

    def __post_init__(self):
        if self.first_injection_year is not None:
            try:
                year = int(self.first_injection_year)
            except (TypeError, ValueError) as exc:
                error_text = (
                    "Invalid value for 'first_injection_year' in"
                    " 'migration_time_settings': "
                    f"{self.first_injection_year!r}. Expected an integer "
                    f"year between 1 and 9999."
                )
                raise ValueError(format_error(error_text)) from exc

            if year <= 0 or year > 9999:
                error_text = (
                    "Invalid value for 'first_injection_year' in "
                    "'migration_time_settings': "
                    f"{year}. Year must be between 1 and 9999."
                )
                raise ValueError(format_error(error_text))

            self.first_injection_year = year


@dataclass
class MapSettings:
    # pylint: disable=too-many-instance-attributes
    xori: Optional[float] = None
    xinc: Optional[float] = None
    yori: Optional[float] = None
    yinc: Optional[float] = None
    ncol: Optional[int] = None
    nrow: Optional[int] = None
    templatefile: Optional[str] = None
    pixel_to_cell_ratio: float = 2.0


@dataclass
class Output:
    mapfolder: str
    lowercase: bool = True
    plotfolder: Optional[str] = None
    use_plotly: bool = False
    aggregation_tag: bool = True
    gridfolder: Optional[str] = None
    replace_masked_with_zero: bool = True
    output_format: MapOutputFormat = MapOutputFormat.FILES

    def __post_init__(self):
        if isinstance(self.output_format, str):
            # pylint: disable=no-member
            self.output_format = MapOutputFormat(self.output_format)
        if self.mapfolder == "fmu-dataio":  # NBNB-AS: What is the point of this?
            self.output_format = MapOutputFormat.FMU_DATAIO

    @property
    def use_fmu_dataio(self) -> bool:  # NBNB-AS: Need this property, or just check output_format directly?
        return self.output_format == MapOutputFormat.FMU_DATAIO


@dataclass
class RootConfig:
    input: Input
    output: Output
    zonation: Zonation = field(default_factory=Zonation)
    computesettings: ComputeSettings = field(default_factory=ComputeSettings)
    mapsettings: MapSettings = field(default_factory=MapSettings)
    co2_mass_settings: Optional[CO2MassSettings] = None
    migration_time_settings: Optional[MigrationTimeSettings] = None
