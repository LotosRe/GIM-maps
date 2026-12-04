"""Самостоятельное внесение TID в IONEX.

ЗАПУСК: измените параметры ниже и запустите этот файл целиком
кнопкой «Run Python File» в VS Code. Блок запуска уже находится в конце файла.
Интерпретатор должен иметь numpy и matplotlib.

Команда для PowerShell с установленными зависимостями в D:\\CODE:
& 'D:\\CODE\\Task_4_rms\\.venv\\Scripts\\python.exe' 'D:\\CODE\\tid_injector.py'

Результаты сохраняются в D:/CODE/Maps с автоматической нумерацией (output_dir ниже).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
import re
from numbers import Integral, Real
from pathlib import Path
import sys

import numpy as np

# ---------- Parameters of the synthetic TID ----------
tid_shape = "sine"                    # "sine", "gaussian_anomaly", "plume", "radial_wave"
plume_axis_points = None              # [(lat_deg, lon_deg, amplitude_tecu, sigma_km), ...]
plume_end_taper_km = None             # Same taper length at both ends, up to half the axis length
radial_sigma_km = None                # Width of the radial Gaussian envelope, km
radial_phase_deg = None               # Initial phase, degrees
radial_phase_speed_m_s = None         # Phase speed, m/s; separate from the envelope
radial_initial_radius_km = 0.0        # Initial envelope center, km
radial_group_speed_m_s = 0.0          # Envelope speed, m/s; 0 with r0=0 gives a fixed envelope
radial_taper_inner_nsigma = 2.0       # Gaussian is unmodified up to this q
radial_taper_outer_nsigma = 3.0       # Zero from this q onward

localized = False                     # If True, the TID is localized in latitude/longitude; otherwise it is global.
local_geometry = "spherical"          # Local only: "spherical" or "equatorial_template"
dynamic = False                      # If True, the TID moves with speed_m_s along propagation_azimuth_deg; otherwise it is static.
amplitude = 10.0                     # TECU
period = 45.0                        # Period of the TID in degrees or kilometers
period_unit = "deg"                  # "deg" or "km"
center_lat = 60                    # Latitude of the TID center
center_lon = 0                  # Longitude of the TID center
propagation_azimuth_deg = 90      # Static None -> 90 (east); dynamic requires an explicit azimuth
ionosphere_height_km = 300.0         # Height of maximum ionization
speed_m_s = None                     # Required only when dynamic=True
halfwidth_perp_deg = 10.5              # Across the packet direction, degrees
halfwidth_parallel_deg = 30.0          # Along the packet direction, degrees
gaussian_edge_nsigma = 3.0           # sigma = halfwidth / gaussian_edge_nsigma
lat_range_deg = (45.0, 60.0)        # Global only; inclusive; None means all latitudes
lon_range_deg = None               # Global only; (170,-170) crosses the seam

# ---------- Time: seconds after the epoch selected by map_index ----------
# Static GIM holds the background at the first requested time; Dynamic GIM follows every frame.
formation_time_s = None             # Seconds from t=0 to full amplitude; None or 0 disables formation.
formation_profile = None            # With active formation choose "linear", "half_cosine", or "exponential".
time_s = 0                       # Single state, seconds relative to t=0
time_start_s = None                 # Series: time_s must be None
time_step_s = None
n_time_steps = None

# ---------- Choose the input numerical map and output directory ----------
background_mode = "static"       # "static" (Static GIM) or "dynamic" (Dynamic GIM)
ionex_path = r"D:\CODE\Task_1_data\GFZ0OPSFIN_20240010000_01D_02H_ION.IOX.gz"                   # e.g. Path(r"D:\maps\input.ionex.gz")
map_index = 0                    # 0-based TEC map index; its UTC epoch defines t=0
output_dir = Path(r"D:\CODE\Maps")  # Общая папка результатов всех запусков


def finite_number(name, value, *, positive=False, nonnegative=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name}: a finite number is required")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name}: a finite number is required")
    if positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"{name}: {'positive' if positive else 'nonnegative'} value required")
    return float(value)


_TID_SHAPES = ("sine", "gaussian_anomaly", "plume", "radial_wave")
_FORMATION_PROFILES = ("linear", "half_cosine", "exponential")


def _validated_formation_duration(c):
    if c.formation_time_s is None:
        return 0.0
    duration = finite_number("formation_time_s", c.formation_time_s, nonnegative=True)
    if duration > 0 and c.amplitude is not None:
        profile = c.formation_profile
        if not isinstance(profile, str) or profile not in _FORMATION_PROFILES:
            choices = ", ".join(_FORMATION_PROFILES)
            raise ValueError(f"formation_profile: choose one of {choices} when formation_time_s is positive")
    return duration


@dataclass(frozen=True)
class Config:
    localized: bool = True
    dynamic: bool = False
    amplitude: float | None = 10.0
    period: float = 45.0
    period_unit: str = "deg"
    center_lat: float = 52.5
    center_lon: float = -100.0
    propagation_azimuth_deg: float | None = None
    ionosphere_height_km: float = 300.0
    speed_m_s: float | None = None
    halfwidth_perp_deg: float | None = 10.5
    halfwidth_parallel_deg: float | None = 30.0
    gaussian_edge_nsigma: float | None = 3.0
    lat_range_deg: tuple[float,float] | None = None
    lon_range_deg: tuple[float,float] | None = None
    time_s: float | None = None
    time_start_s: float | None = None
    time_step_s: float | None = None
    n_time_steps: int | None = None
    ionex_path: Path | str | list[Path | str] | None = None
    map_index: int | None = None
    output_dir: Path = output_dir
    local_geometry: str = "spherical"
    background_mode: str = "static"
    formation_time_s: float | None = None
    formation_profile: str | None = None
    tid_shape: str = "sine"
    plume_axis_points: list[tuple[float, float, float, float]] | tuple | None = None
    plume_end_taper_km: float | None = None
    radial_sigma_km: float | None = None
    radial_phase_deg: float | None = None
    radial_phase_speed_m_s: float | None = None
    radial_initial_radius_km: float = 0.0
    radial_group_speed_m_s: float = 0.0
    radial_taper_inner_nsigma: float = 2.0
    radial_taper_outer_nsigma: float = 3.0

    def times(self):
        series = (self.time_start_s, self.time_step_s, self.n_time_steps)
        if self.time_s is not None:
            if any(x is not None for x in series):
                raise ValueError("time_s: single and series requests cannot be active together")
            return [finite_number("time_s", self.time_s)]
        if not self.dynamic and all(x is None for x in series):
            return [0.0]  # Reference time for a spatially stationary TID.
        if any(x is None for x in series):
            raise ValueError("time_s or all of time_start_s/time_step_s/n_time_steps must be set")
        start = finite_number("time_start_s", self.time_start_s)
        step = finite_number("time_step_s", self.time_step_s, positive=True)
        if isinstance(self.n_time_steps, bool) or not isinstance(self.n_time_steps, Integral) or self.n_time_steps <= 0:
            raise ValueError("n_time_steps: a positive integer is required")
        times = [start + i*step for i in range(self.n_time_steps)]
        if not all(math.isfinite(t) for t in times):
            raise ValueError("time series contains a nonfinite time")
        return times

    def validate(self):
        if not isinstance(self.tid_shape, str) or self.tid_shape not in _TID_SHAPES:
            raise ValueError(f"tid_shape: choose one of {', '.join(_TID_SHAPES)}")
        if self.tid_shape == "sine":
            self._validate()
            return
        try:
            return self._validate()
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"{self.tid_shape}: {error}") from error

    def _validate(self):
        if self.background_mode not in ("static", "dynamic"):
            raise ValueError('background_mode: choose "static" or "dynamic"')
        for name in ("localized", "dynamic"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name}: True or False is required")
        if self.tid_shape != "sine" and not self.localized:
            raise ValueError("localized: True is required for this tid_shape")
        _validated_formation_duration(self)
        if self.amplitude is None:
            self.times()
            json.dumps(asdict(self), default=_json_default, allow_nan=False)
            return
        if self.tid_shape != "sine":
            return self._validate_spatial_profile()
        if self.local_geometry not in ("spherical", "equatorial_template"):
            raise ValueError('local_geometry: choose "spherical" or "equatorial_template"')
        if not self.localized and self.local_geometry != "spherical":
            raise ValueError('equatorial_template requires localized=True')
        finite_number("amplitude", self.amplitude, nonnegative=True)
        finite_number("period", self.period, positive=True)
        if self.period_unit not in ("deg", "km"):
            raise ValueError("period_unit: choose deg or km")
        if self.localized and abs(finite_number("center_lat", self.center_lat)) > 90:
            raise ValueError("center_lat: must lie in [-90, 90]")
        finite_number("center_lon", self.center_lon)
        if self.localized and (self.dynamic or self.propagation_azimuth_deg is not None):
            finite_number("propagation_azimuth_deg", self.propagation_azimuth_deg)
        finite_number("ionosphere_height_km", self.ionosphere_height_km, nonnegative=True)
        if self.dynamic:
            finite_number("speed_m_s", self.speed_m_s, nonnegative=True)
        if not self.localized:
            validate_global_mode(self)
        if self.localized:
            finite_number("halfwidth_perp_deg", self.halfwidth_perp_deg, positive=True)
            if finite_number("halfwidth_parallel_deg", self.halfwidth_parallel_deg, positive=True) >= 180:
                raise ValueError("halfwidth_parallel_deg: must be less than 180")
            finite_number("gaussian_edge_nsigma", self.gaussian_edge_nsigma, positive=True)
        times=self.times()
        if self.localized and self.local_geometry == "equatorial_template":
            g = geometry(self)
            for t in times:
                rotation(self, g, t)
        # Check even unused settings are safely recordable, without using them in the field.
        try:
            json.dumps(asdict(self), default=_json_default, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ValueError(f"parameters must be serializable as finite JSON: {error}") from error


    def _validate_spatial_profile(self):
        finite_number("amplitude", self.amplitude, nonnegative=self.tid_shape == "radial_wave")
        height = finite_number("ionosphere_height_km", self.ionosphere_height_km, nonnegative=True)
        if not math.isfinite(math.pi * (6371.0 + height)):
            raise ValueError("ionosphere_height_km: unrepresentable spherical distance")
        if self.tid_shape in ("gaussian_anomaly", "radial_wave"):
            if abs(finite_number("center_lat", self.center_lat)) > 90:
                raise ValueError("center_lat: must lie in [-90, 90]")
            finite_number("center_lon", self.center_lon)
        if self.tid_shape in ("gaussian_anomaly", "plume"):
            if self.dynamic or self.propagation_azimuth_deg is not None:
                finite_number("propagation_azimuth_deg", self.propagation_azimuth_deg)
            if self.dynamic:
                finite_number("speed_m_s", self.speed_m_s, nonnegative=True)
        if self.tid_shape == "gaussian_anomaly":
            if self.local_geometry not in ("spherical", "equatorial_template"):
                raise ValueError('local_geometry: choose "spherical" or "equatorial_template"')
            finite_number("halfwidth_perp_deg", self.halfwidth_perp_deg, positive=True)
            if finite_number("halfwidth_parallel_deg", self.halfwidth_parallel_deg, positive=True) >= 180:
                raise ValueError("halfwidth_parallel_deg: must be less than 180")
            finite_number("gaussian_edge_nsigma", self.gaussian_edge_nsigma, positive=True)
        times = self.times()
        prepared = geometry(self)
        for t in times:
            if self.tid_shape == "radial_wave":
                _radial_state(prepared, t)
            else:
                rotation(self, prepared.transport if self.tid_shape == "plume" else prepared, t)
        json.dumps(asdict(self), default=_json_default, allow_nan=False)
        return prepared


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported value {type(value).__name__}")


@dataclass(frozen=True)
class IonexMap:
    path: Path
    sha256: str
    map_index: int
    map_number: int
    epoch: datetime
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    tec: np.ndarray
    source_height_km: float
    base_radius_km: float
    exponents: tuple[int, ...]


def _label(line):
    return line[60:80].strip()


def _numbers(line):
    # IONEX records mix text with numbers and adjacent signed fixed-width fields.
    tokens=re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?",line[:60])
    return [float(x.replace("D", "E").replace("d", "e")) for x in tokens]


def _axis(values, name):
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"IONEX {name}: invalid axis")
    start, stop, step = values
    if step == 0:
        raise ValueError(f"IONEX {name}: zero grid step")
    count = int(round((stop-start)/step))+1
    if count < 2 or not math.isclose(start+(count-1)*step, stop, abs_tol=1e-7):
        raise ValueError(f"IONEX {name}: inconsistent limits/step")
    return start+step*np.arange(count)


def read_ionex(path, map_index):
    """Strict 2D reader; native axes/order retained, only the selected TEC stored."""
    if isinstance(map_index, bool) or not isinstance(map_index, Integral) or map_index < 0:
        raise ValueError("map_index: a nonnegative integer is required")
    return _read_ionex(path, map_index)[0]


def read_ionex_maps(path):
    """Read all TEC epochs once, retaining native values, axes and source metadata."""
    return _read_ionex(path, None)


def _read_ionex(path, map_index):
    path = Path(path).resolve()
    raw_file = path.read_bytes()
    try:
        content = gzip.decompress(raw_file) if raw_file.startswith(b"\x1f\x8b") else raw_file
        lines = content.decode("ascii").splitlines()
    except (UnicodeError, OSError, EOFError) as error:
        raise ValueError(f"IONEX: cannot decode input {path}: {error}") from error
    end = next((i for i,l in enumerate(lines) if _label(l) == "END OF HEADER"), None)
    if end is None:
        raise ValueError("IONEX: END OF HEADER missing")
    header = {_label(l): _numbers(l) for l in lines[:end]
              if _label(l) in ("IONEX VERSION / TYPE", "MAP DIMENSION", "HGT1 / HGT2 / DHGT",
                              "LAT1 / LAT2 / DLAT", "LON1 / LON2 / DLON", "BASE RADIUS", "EXPONENT")}
    try:
        if header["MAP DIMENSION"] != [2.]:
            raise ValueError("IONEX: only MAP DIMENSION=2 is supported")
        h1,h2,dh = header["HGT1 / HGT2 / DHGT"]
        if not all(math.isfinite(x) for x in (h1,h2,dh)) or h1 != h2 or dh != 0:
            raise ValueError("IONEX: a single constant source height is required; 3D is unsupported")
        lat = _axis(header["LAT1 / LAT2 / DLAT"], "latitude")
        lon = _axis(header["LON1 / LON2 / DLON"], "longitude")
        base = header["BASE RADIUS"][0]
        exponent = _exponent(header.get("EXPONENT", [-1.]))
    except (KeyError, IndexError) as error:
        raise ValueError(f"IONEX: missing required geometry header {error}") from error
    if not np.all(np.abs(lat) <= 90) or not math.isfinite(base) or base <= 0:
        raise ValueError("IONEX: invalid latitude or BASE RADIUS")
    index, selected, height_maps = -1, [], []
    i = end+1
    while i < len(lines):
        tag = _label(lines[i])
        if tag == "EXPONENT":
            exponent = _exponent(_numbers(lines[i]))
        elif tag in ("START OF TEC MAP", "START OF RMS MAP", "START OF HEIGHT MAP"):
            kind = tag[len("START OF "):-len(" MAP")]
            number = int(_numbers(lines[i])[0])
            grid = np.full((lat.size,lon.size), np.nan)
            filled = np.zeros(lat.size,dtype=bool)
            epoch, scales = None, [None]*lat.size
            i += 1
            while i < len(lines) and _label(lines[i]) != f"END OF {kind} MAP":
                rowtag = _label(lines[i])
                if rowtag == "EXPONENT":
                    exponent = _exponent(_numbers(lines[i]))
                elif rowtag == "EPOCH OF CURRENT MAP":
                    vals = _numbers(lines[i])
                    if len(vals) != 6 or any(x != int(x) for x in vals):
                        raise ValueError("IONEX: invalid epoch")
                    epoch = datetime(*(int(v) for v in vals))
                elif rowtag == "LAT/LON1/LON2/DLON/H":
                    vals = _numbers(lines[i])
                    if len(vals) != 5:
                        raise ValueError("IONEX: incomplete row header")
                    rowlat,l1,l2,dl,height = vals
                    matches = np.flatnonzero(np.isclose(lat,rowlat,rtol=0,atol=1e-7))
                    if matches.size != 1 or filled[matches[0]]:
                        raise ValueError("IONEX: invalid or duplicated latitude row")
                    rowlon = _axis([l1,l2,dl], "row longitude")
                    if rowlon.shape != lon.shape or not np.allclose(rowlon,lon,rtol=0,atol=1e-7) or height != h1:
                        raise ValueError("IONEX: inconsistent longitude grid or source height")
                    values=[]
                    i += 1
                    while i < len(lines) and len(values) < lon.size:
                        line = lines[i]
                        if _label(line) and not all(c in " +-0123456789" for c in line):
                            raise ValueError("IONEX: truncated numeric row")
                        if len(line) > 80 and line[80:].strip():
                            raise ValueError("IONEX: TEC data line exceeds 16 I5 fields")
                        for offset in range(0,min(len(line),80),5):
                            token = line[offset:offset+5]
                            if token.strip():
                                try:
                                    values.append(int(token))
                                except ValueError as error:
                                    raise ValueError("IONEX: invalid I5 field") from error
                        i += 1
                    if len(values) != lon.size:
                        raise ValueError("IONEX: incorrect number of longitude values")
                    raw = np.asarray(values, dtype=float)
                    valid = raw != 9999
                    with np.errstate(over="ignore", invalid="ignore"):
                        scaled = np.full(raw.shape,np.nan)
                        scaled[valid] = raw[valid]*10.**exponent
                    if not np.all(np.isfinite(scaled[valid])):
                        raise ValueError("IONEX: nonfinite scaled TEC values")
                    grid[matches[0]]=scaled
                    filled[matches[0]]=True
                    scales[int(matches[0])]=exponent
                    continue
                elif rowtag.startswith("START OF") or rowtag.startswith("END OF"):
                    raise ValueError("IONEX: mismatched map boundaries")
                i += 1
            if i >= len(lines) or epoch is None or not np.all(filled):
                raise ValueError("IONEX: incomplete map or missing epoch")
            if int(_numbers(lines[i])[0]) != number:
                raise ValueError("IONEX: mismatched map number")
            if kind == "TEC":
                index += 1
                if map_index is None or index == map_index:
                    selected.append((index,number,epoch,grid,tuple(scales)))
            elif kind == "HEIGHT":
                finite = grid[np.isfinite(grid)]
                if finite.size != grid.size or not np.all(finite == finite[0]):
                    raise ValueError("IONEX: variable or incomplete HEIGHT map is unsupported")
                height_maps.append((epoch,finite[0]))
        elif tag.startswith("END OF") and tag not in ("END OF FILE",):
            raise ValueError("IONEX: unexpected map ending")
        i += 1
    if not selected:
        raise ValueError(f"map_index: {map_index} outside {index+1} TEC maps")
    digest=hashlib.sha256(raw_file).hexdigest()
    maps=[]
    for selected_index,number,epoch,grid,scales in selected:
        corrections=[h for ep,h in height_maps if ep == epoch]
        if len(corrections)>1:
            raise ValueError("IONEX: multiple HEIGHT maps for selected epoch")
        source_height=h1+(corrections[0] if corrections else 0.)
        maps.append(IonexMap(path,digest,selected_index,number,epoch,lat,lon,grid,
                             source_height,base,scales))
    return maps


def _exponent(values):
    if len(values)!=1 or not math.isfinite(values[0]) or values[0]!=int(values[0]):
        raise ValueError("IONEX: invalid EXPONENT")
    return int(values[0])


def _unique_meridian_count(field):
    """Check IONEX closure before removing a duplicate endpoint from the calculation."""
    lon=field.lon_deg
    duplicate=abs(lon[-1]-lon[0])==360.0
    count=len(lon)-int(duplicate)
    if abs(lon[-1]-lon[0])>360.0 or len(np.unique(lon[:count]%360.0))!=count:
        raise ValueError(f"IONEX: unexpected duplicate meridians at {field.epoch.isoformat()}")
    if duplicate and not np.array_equal(field.tec[:,0],field.tec[:,-1],equal_nan=True):
        raise ValueError(f"IONEX: unequal duplicate seam values at {field.epoch.isoformat()} "
                         f"({lon[0]:g} and {lon[-1]:g} degrees)")
    return count


def _restore_meridian(values, field):
    if values.shape[-1]==len(field.lon_deg):
        return values
    return np.concatenate((values,values[...,:1]),axis=-1)


def background_at(maps, reference_epoch, t):
    """Sample native TEC in time; exact epochs never mix with adjacent maps."""
    offsets=np.array([(field.epoch-reference_epoch).total_seconds() for field in maps])
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("IONEX: background epochs must be strictly increasing")
    epoch=reference_epoch+timedelta(seconds=t)
    index=int(np.searchsorted(offsets,t))
    if index < len(maps) and offsets[index] == t:
        field=maps[index]
        _unique_meridian_count(field)
        sources=[field]
        weights=[1.0]
        method="exact"
    else:
        if index == 0 or index == len(maps):
            raise ValueError(f"background time {epoch.isoformat()} outside IONEX range "
                             f"{maps[0].epoch.isoformat()} .. {maps[-1].epoch.isoformat()}")
        left,right=maps[index-1:index+1]
        if (not np.array_equal(left.lat_deg,right.lat_deg)
                or not np.array_equal(left.lon_deg,right.lon_deg)
                or left.source_height_km != right.source_height_km
                or left.base_radius_km != right.base_radius_km):
            raise ValueError("IONEX: temporal interpolation requires matching native geometry")
        weight=float((t-offsets[index-1])/(offsets[index]-offsets[index-1]))
        count=_unique_meridian_count(left)
        _unique_meridian_count(right)
        values=(1.-weight)*left.tec[:,:count]+weight*right.tec[:,:count]
        values=_restore_meridian(values,left)
        field=replace(left,epoch=epoch,tec=values,map_index=-1,map_number=-1,exponents=())
        sources=[left,right]
        weights=[1.-weight,weight]
        method="linear"
    info=dict(epoch_utc=field.epoch.isoformat(),method=method,weights=weights,
              source_height_km=field.source_height_km,base_radius_km=field.base_radius_km,
              sources=[dict(map_index=source.map_index,map_number=source.map_number,
                            path=str(source.path),sha256=source.sha256,
                            epoch_utc=source.epoch.isoformat(),
                            exponents_by_latitude=list(source.exponents)) for source in sources],
              finite_nodes=int(np.isfinite(field.tec).sum()))
    return field,info


def read_ionex_collection(paths):
    """Merge native daily files; each UTC day's own map wins its midnight."""
    if not isinstance(paths,(list,tuple)) or not paths:
        raise ValueError('ionex_path: a nonempty list of IONEX paths is required')
    groups={}
    for path in paths:
        maps=read_ionex_maps(path)
        day=maps[0].epoch.date()
        for field in maps:groups.setdefault(field.epoch,[]).append((day,field))
    result=[]
    for epoch,candidates in sorted(groups.items()):
        own=[field for day,field in candidates if day==epoch.date()]
        chosen=own or [field for _,field in candidates]
        first=chosen[0]
        if any(not np.array_equal(first.tec,f.tec,equal_nan=True)
               or not np.array_equal(first.lat_deg,f.lat_deg)
               or not np.array_equal(first.lon_deg,f.lon_deg)
               or first.source_height_km!=f.source_height_km
               or first.base_radius_km!=f.base_radius_km for f in chosen[1:]):
            raise ValueError(f'IONEX: conflicting maps at {epoch.isoformat()} without a unique daily source')
        result.append(first)
    first=result[0]
    if any(not np.array_equal(first.lat_deg,f.lat_deg) or not np.array_equal(first.lon_deg,f.lon_deg)
           or first.source_height_km!=f.source_height_km or first.base_radius_km!=f.base_radius_km for f in result):
        raise ValueError('IONEX: multiple files require matching native geometry')
    return result


def prepare_backgrounds(c,times):
    """Resolve the entire series before reserving or writing any output."""
    multiple=isinstance(c.ionex_path,(list,tuple))
    if c.background_mode == "static" and times[0] == 0 and not multiple:
        reference=read_ionex(c.ionex_path,c.map_index)
        maps=[reference]
    else:
        if isinstance(c.map_index,bool) or not isinstance(c.map_index,Integral) or c.map_index < 0:
            raise ValueError("map_index: a nonnegative integer is required")
        maps=read_ionex_collection(c.ionex_path) if multiple else read_ionex_maps(c.ionex_path)
        if c.map_index >= len(maps):
            raise ValueError(f"map_index: {c.map_index} outside {len(maps)} TEC maps")
        reference=maps[c.map_index]
    initial=background_at(maps,reference.epoch,times[0])
    backgrounds=([initial]*len(times) if c.background_mode == "static" else
                 [initial]+[background_at(maps,reference.epoch,t) for t in times[1:]])
    for field,_ in backgrounds:
        if not np.any(np.isfinite(field.tec)):
            raise ValueError(f"IONEX: selected TEC map has no finite nodes at {field.epoch.isoformat()}")
    return reference,backgrounds


def unit_vector(lat_deg, lon_deg):
    lat,lon = np.broadcast_arrays(np.deg2rad(lat_deg),np.deg2rad(lon_deg))
    return np.stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)),axis=-1)


@dataclass(frozen=True)
class Geometry:
    center: np.ndarray
    tangent: np.ndarray
    axis: np.ndarray
    radius_km: float
    period_rad: float | None


def _local_basis(c, lat, lon):
    azimuth=90.0 if not c.dynamic and c.propagation_azimuth_deg is None else c.propagation_azimuth_deg
    phi,lam,az = np.deg2rad([lat,lon % 360,azimuth % 360])
    p0 = unit_vector(lat,lon % 360)
    north = np.array([-np.sin(phi)*np.cos(lam),-np.sin(phi)*np.sin(lam),np.cos(phi)])
    east = np.array([-np.sin(lam),np.cos(lam),0.])
    u = north*np.cos(az)+east*np.sin(az)
    return p0,u,np.cross(p0,u)


def geometry(c):
    r = 6371.+c.ionosphere_height_km
    if c.tid_shape == "plume":
        return _plume_geometry(c, r)
    if c.tid_shape == "radial_wave":
        return _radial_geometry(c, r)
    if c.localized and c.local_geometry == "equatorial_template":
        return geometry(equatorial_reference(c))
    if c.tid_shape == "gaussian_anomaly":
        return Geometry(*_local_basis(c, c.center_lat, c.center_lon), r, None)
    L = np.deg2rad(c.period) if c.period_unit=="deg" else c.period/r
    if not math.isfinite(r) or not math.isfinite(L) or L <= 0:
        raise ValueError("radius/period: unrepresentable geometry")
    if not c.localized:
        return Geometry(None,None,None,r,float(L))
    return Geometry(*_local_basis(c, c.center_lat, c.center_lon), r, float(L))


def rotation(c,g,t):
    if not c.dynamic or c.speed_m_s == 0 or t == 0:
        return np.eye(3)
    angle = (c.speed_m_s/(g.radius_km*1000.))*t
    if not math.isfinite(angle):
        raise ValueError("speed_m_s/time_s: nonfinite angular displacement")
    axis=g.axis if c.localized else np.array([0.,0.,1.])
    x,y,z = axis
    cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)*np.cos(angle)+cross*np.sin(angle)+np.outer(axis,axis)*(1-np.cos(angle))


def equatorial_reference(c):
    """Same spherical packet and dynamics, before the constant chart translation."""
    return replace(c,local_geometry="spherical",center_lat=0.,center_lon=0.)


def _sinusoid_extrema(a,b,lo,hi):
    """Exact extrema of a*cos(x)+b*sin(x) on a closed angular interval."""
    candidates=[lo,hi]
    stationary=math.atan2(b,a)
    first=math.ceil((lo-stationary)/math.pi)
    last=math.floor((hi-stationary)/math.pi)
    candidates.extend(stationary+k*math.pi for k in range(first,last+1))
    values=[a*math.cos(x)+b*math.sin(x) for x in candidates]
    return min(values),max(values)


def template_latitude_bounds(c,t,*,g=None):
    """Return the full translated support bounds before clipping at the poles.

    z(s,b) = cos(b)*(Cz*cos(s)+Uz*sin(s)) + Kz*sin(b).
    Since cos(b)>=0 for physical cross-track angles, optimize s first, then b.
    This also covers widths >90 deg: asin's actual range remains [-90,90].
    """
    g=geometry(c) if g is None else g
    q=rotation(c,g,t)
    cz,uz,kz=(float((q @ v)[2]) for v in (g.center,g.tangent,g.axis))
    span=math.radians(c.halfwidth_parallel_deg)
    cross_span=math.radians(min(c.halfwidth_perp_deg,90.))
    hmin,hmax=_sinusoid_extrema(cz,uz,-span,span)
    zmin=_sinusoid_extrema(hmin,kz,-cross_span,cross_span)[0]
    zmax=_sinusoid_extrema(hmax,kz,-cross_span,cross_span)[1]
    return np.rad2deg(np.arcsin(np.clip([zmin,zmax],-1.,1.)))+c.center_lat


def evaluate_equatorial_template(c,lat_deg,lon_deg,t,*,g=None,return_singular=False):
    g=geometry(c) if g is None else g  # This geometry belongs to the reference sphere.
    lat,lon=np.broadcast_arrays(np.asarray(lat_deg,dtype=float),np.asarray(lon_deg,dtype=float))
    ref_lat=lat-c.center_lat
    ref_lon=(lon-c.center_lon+180.)%360.-180.
    in_chart=(np.abs(lat)<=90.) & (np.abs(ref_lat)<=90.)
    # Evaluate only the intersection of the target and shifted reference charts.
    values,singular=evaluate_tid(equatorial_reference(c),np.where(in_chart,ref_lat,0.),
                                 ref_lon,t,g=g,return_singular=True)
    values=np.where(in_chart,values,0.)
    singular=singular & in_chart
    return (values,singular) if return_singular else values


def edge_gaussian(d,halfwidth,nsigma):
    d=np.asarray(d,dtype=float)
    a=.5*nsigma**2
    if not math.isfinite(a) or a == 0:
        raise ValueError("gaussian_edge_nsigma: unrepresentable Gaussian width")
    z=np.abs(d)/halfwidth
    inside=z<1
    out=np.zeros_like(z)
    zi=z[inside]
    # Algebraically equivalent expression avoids subtracting almost equal exponentials.
    out[inside]=np.exp(-a*zi**2)*(-np.expm1(-a*(1-zi**2)))/(-np.expm1(-a))
    out[z==0]=1.
    return out


def _formation_factor(c, t):
    duration = _validated_formation_duration(c)
    if duration == 0.0 or c.amplitude is None or t >= duration:
        return 1.0
    if t <= 0.0:
        return 0.0

    u = t / duration
    if c.formation_profile == "linear":
        factor = u
    elif c.formation_profile == "half_cosine":
        factor = math.sin(math.pi * u / 2.0) ** 2
    else:
        factor = math.expm1(-3.0 * u) / math.expm1(-3.0)
    return factor


def _effective_amplitude(c, t):
    factor = _formation_factor(c, t)
    if factor == 1.0:
        return c.amplitude
    if t <= 0.0:
        return 0.0
    return c.amplitude * factor


@dataclass(frozen=True)
class PlumeGeometry:
    transport: Geometry
    vertices: np.ndarray
    tangents: np.ndarray
    angles: np.ndarray
    length_km: np.ndarray
    amplitude_tecu: np.ndarray
    sigma_km: np.ndarray
    taper_km: float


def _geo_vector(lat, lon):
    lat = np.asarray(lat, dtype=float)
    lon = np.where(np.abs(lat) == 90.0, 0.0, np.asarray(lon, dtype=float) % 360.0)
    return unit_vector(lat, lon)


def _angular_distance(p, q):
    return np.arctan2(np.linalg.norm(np.cross(p, q), axis=-1), np.sum(p*q, axis=-1))


def _plume_geometry(c, radius):
    points = c.plume_axis_points
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("plume_axis_points: at least two vertices are required")
    valid = []
    for i, point in enumerate(points):
        name = f"plume_axis_points[{i}]"
        if not isinstance(point, (list, tuple)) or len(point) != 4:
            raise ValueError(f"{name}: expected (lat_deg, lon_deg, amplitude_tecu, sigma_km)")
        lat = finite_number(f"{name}.lat_deg", point[0])
        if abs(lat) > 90:
            raise ValueError(f"{name}.lat_deg: must lie in [-90, 90]")
        lon = finite_number(f"{name}.lon_deg", point[1])
        amp = finite_number(f"{name}.amplitude_tecu", point[2])
        width = finite_number(f"{name}.sigma_km", point[3], positive=True)
        valid.append((lat, lon, amp, width))
    lat, lon, amplitude, sigma = np.asarray(valid).T
    vertices = _geo_vector(lat, lon)
    a, b = vertices[:-1], vertices[1:]
    normal = np.cross(a, b)
    norms = np.linalg.norm(normal, axis=-1)
    angles = np.arctan2(norms, np.sum(a*b, axis=-1))
    same_lon = lon[:-1] % 360.0 == lon[1:] % 360.0
    opposite_lon = (lon[:-1] % 360.0 - lon[1:] % 360.0) % 360.0 == 180.0
    polar = np.abs(lat[:-1]) == 90.0
    same = (lat[:-1] == lat[1:]) & (same_lon | polar)
    antipodal = (lat[:-1] == -lat[1:]) & (opposite_lon | polar)
    invalid = np.flatnonzero(same | antipodal | (angles == 0.0) | (angles == math.pi))
    if invalid.size:
        i = int(invalid[0])
        raise ValueError(f"plume_axis_points[{i}] and [{i+1}]: coincident or antipodal vertices")
    tangents = np.cross(normal/norms[:, None], a)
    lengths = np.r_[0.0, np.cumsum(radius*angles)]
    if not np.isfinite(lengths).all() or np.any(np.diff(lengths) <= 0):
        raise ValueError("plume_axis_points: unrepresentable cumulative arc lengths")
    taper = finite_number("plume_end_taper_km", c.plume_end_taper_km, positive=True)
    if taper > lengths[-1]/2.0:
        raise ValueError("plume_end_taper_km: must not exceed half the axis length")
    transport = Geometry(*_local_basis(c, lat[0], lon[0]), radius, None)
    return PlumeGeometry(transport, vertices, tangents, angles, lengths, amplitude, sigma, taper)


def _evaluate_plume(c, g, p, t):
    p = p @ rotation(c, g.transport, t)
    nearest = np.full(p.shape[:-1], np.inf)
    s = np.zeros(p.shape[:-1])
    tolerance = 8*np.finfo(float).eps
    for i, (a, tangent, angle) in enumerate(zip(g.vertices[:-1], g.tangents, g.angles)):
        along = np.arctan2(p @ tangent, p @ a)
        interior = (along > 0.0) & (along < angle)
        foot = np.cos(along)[..., None]*a + np.sin(along)[..., None]*tangent
        arc_start, arc_end = g.length_km[i:i+2]
        for distance, position in (
            (_angular_distance(p, a), arc_start),
            (_angular_distance(p, g.vertices[i+1]), arc_end),
            (np.where(interior, _angular_distance(p, foot), np.inf),
             arc_start + g.transport.radius_km*along),
        ):
            closer = distance < nearest - tolerance
            tied = np.isfinite(distance) & (distance <= nearest + tolerance) & (position < s)
            use = closer | tied
            nearest = np.where(use, distance, nearest)
            s = np.where(use, position, s)
    segment = np.clip(np.searchsorted(g.length_km, s, side="right") - 1, 0, len(g.angles) - 1)
    start, end = g.length_km[segment], g.length_km[segment+1]
    fraction = np.clip((s - start)/(end - start), 0.0, 1.0)
    amplitude = (1.0 - fraction)*g.amplitude_tecu[segment] + fraction*g.amplitude_tecu[segment+1]
    sigma = np.interp(s, g.length_km, g.sigma_km)
    end_distance = np.minimum(s, g.length_km[-1] - s)
    end_fraction = np.clip(end_distance, 0.0, g.taper_km)/g.taper_km
    taper = np.sin(0.5*math.pi*end_fraction)**2
    with np.errstate(over="ignore"):
        q = g.transport.radius_km*nearest/sigma
        gaussian = np.exp(-0.5*q*q)
    return amplitude*_formation_factor(c, t)*gaussian*taper


@dataclass(frozen=True)
class RadialGeometry:
    center: np.ndarray
    radius_km: float
    wavelength_km: float
    sigma_km: float
    phase_rad: float
    phase_speed_km_s: float
    group_speed_km_s: float
    initial_radius_km: float
    inner: float
    outer: float


def _radial_geometry(c, radius):
    wavelength = finite_number("period", c.period, positive=True)
    if c.period_unit == "deg":
        wavelength = math.radians(wavelength)*radius
    elif c.period_unit != "km":
        raise ValueError("period_unit: choose deg or km")
    if not math.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("period: unrepresentable wavelength in km")
    sigma = finite_number("radial_sigma_km", c.radial_sigma_km, positive=True)
    phase = math.radians(finite_number("radial_phase_deg", c.radial_phase_deg))
    phase_speed = finite_number("radial_phase_speed_m_s", c.radial_phase_speed_m_s)/1000.0
    group_speed = finite_number("radial_group_speed_m_s", c.radial_group_speed_m_s, nonnegative=True)/1000.0
    initial = finite_number("radial_initial_radius_km", c.radial_initial_radius_km, nonnegative=True)
    if group_speed == 0.0 and initial != 0.0:
        raise ValueError("radial_initial_radius_km: must be zero for a fixed envelope")
    inner = finite_number("radial_taper_inner_nsigma", c.radial_taper_inner_nsigma, nonnegative=True)
    outer = finite_number("radial_taper_outer_nsigma", c.radial_taper_outer_nsigma, positive=True)
    if inner >= outer:
        raise ValueError("radial_taper_outer_nsigma: must exceed radial_taper_inner_nsigma")
    return RadialGeometry(_geo_vector(c.center_lat, c.center_lon), radius, wavelength, sigma,
                          phase, phase_speed, group_speed, initial, inner, outer)


def _radial_state(g, t):
    center = g.initial_radius_km + g.group_speed_km_s*t
    phase_shift = g.phase_speed_km_s*t
    if not math.isfinite(center):
        raise ValueError("radial_group_speed_m_s/time: nonfinite envelope center")
    if not math.isfinite(phase_shift):
        raise ValueError("radial_phase_speed_m_s/time: nonfinite phase displacement")
    return center, phase_shift


def _evaluate_radial(c, g, p, t):
    center, phase_shift = _radial_state(g, t)
    r = g.radius_km*_angular_distance(p, g.center)
    with np.errstate(over="ignore"):
        q = np.abs(r - center)/g.sigma_km
    active = q < g.outer
    q_active = q[active]
    transition = np.maximum(q_active - g.inner, 0.0)/(g.outer - g.inner)
    taper = 0.5*(1.0 + np.cos(math.pi*transition))
    with np.errstate(over="ignore", invalid="ignore"):
        phase = 2*math.pi*((r[active] - phase_shift)/g.wavelength_km) + g.phase_rad
        envelope = np.exp(-0.5*q_active*q_active)*taper
    if not np.isfinite(phase).all():
        raise ValueError("radial_wave: period/time: nonfinite phase")
    values = np.zeros(p.shape[:-1])
    values[active] = _effective_amplitude(c, t)*np.cos(phase)*envelope
    return values


def evaluate_tid(c,lat_deg,lon_deg,t,*,g=None,return_singular=False):
    if c.amplitude is None:
        shape=np.broadcast_arrays(lat_deg,lon_deg)[0].shape
        values=np.zeros(shape,dtype=float)
        return (values,np.zeros(shape,dtype=bool)) if return_singular else values
    if not c.localized:
        return evaluate_global_tid(c,lat_deg,lon_deg,t,return_singular=return_singular)
    if c.tid_shape in ("plume", "radial_wave"):
        g = geometry(c) if g is None else g
        p = _geo_vector(lat_deg, lon_deg)
        values = _evaluate_plume(c, g, p, t) if c.tid_shape == "plume" else _evaluate_radial(c, g, p, t)
        return (values, np.zeros(values.shape, dtype=bool)) if return_singular else values
    if c.local_geometry == "equatorial_template":
        return evaluate_equatorial_template(c,lat_deg,lon_deg,t,g=g,return_singular=return_singular)
    g=geometry(c) if g is None else g
    p=unit_vector(lat_deg,lon_deg)
    initial=p @ rotation(c,g,t)  # row-vector equivalent of Q.T @ p
    shape=p.shape[:-1]
    at_center=np.linalg.norm(initial-g.center,axis=-1) <= 8*np.finfo(float).eps
    x=initial @ g.center
    y=initial @ g.tangent
    undefined=np.hypot(x,y) <= 8*np.finfo(float).eps
    phase_coordinate=np.where(undefined,0.0,np.arctan2(y,x))
    parallel=np.rad2deg(phase_coordinate)
    perpendicular=np.rad2deg(np.arcsin(np.clip(initial @ g.axis,-1.,1.)))
    parallel=np.where(at_center,0.,parallel)
    perpendicular=np.where(at_center,0.,perpendicular)
    # Snap only roundoff-sized errors at an analytically exact boundary.
    tolerance_deg=np.rad2deg(8*np.finfo(float).eps)
    parallel=np.where(np.abs(np.abs(parallel)-c.halfwidth_parallel_deg)<=tolerance_deg,
                      np.copysign(c.halfwidth_parallel_deg,parallel),parallel)
    perpendicular=np.where(np.abs(np.abs(perpendicular)-c.halfwidth_perp_deg)<=tolerance_deg,
                           np.copysign(c.halfwidth_perp_deg,perpendicular),perpendicular)
    envelope=edge_gaussian(parallel,c.halfwidth_parallel_deg,c.gaussian_edge_nsigma)*edge_gaussian(
        perpendicular,c.halfwidth_perp_deg,c.gaussian_edge_nsigma)
    if c.tid_shape == "gaussian_anomaly":
        values = _effective_amplitude(c, t)*envelope
        return (values, np.zeros(shape, dtype=bool)) if return_singular else values
    active=envelope>0
    singular=active & undefined
    out=np.zeros(shape)
    phase=2*np.pi*(phase_coordinate[active]/g.period_rad)
    if not np.all(np.isfinite(phase)):
        raise ValueError("period: nonfinite phase")
    out[active]=_effective_amplitude(c,t)*np.sin(phase)*envelope[active]
    out[at_center]=0.0
    return (out,singular) if return_singular else out


def _global_period_deg(c):
    if c.period_unit=="deg":
        return c.period
    return float(np.rad2deg(c.period/(6371.+c.ionosphere_height_km)))


def validate_global_mode(c):
    for name in ('lat_range_deg','lon_range_deg'):
        bounds=getattr(c,name)
        if bounds is None:
            continue
        if not isinstance(bounds,(tuple,list)) or len(bounds)!=2:
            raise ValueError(f'{name}: use None or a pair of endpoints')
        lo,hi=(finite_number(name,x) for x in bounds)
        if name=='lat_range_deg' and not (-90<=lo<=hi<=90):
            raise ValueError('lat_range_deg: require -90 <= min <= max <= 90')
        if name=='lon_range_deg' and abs(hi-lo)>360:
            raise ValueError('lon_range_deg: interval cannot exceed 360 degrees; use None for all longitudes')
    full_longitude=c.lon_range_deg is None or abs(c.lon_range_deg[1]-c.lon_range_deg[0])==360.0
    if full_longitude and c.amplitude is not None:
        period_deg=_global_period_deg(c)
        waves=360.0/period_deg if period_deg>0 else math.inf
        # The division and the km-to-degree conversion can introduce a few ulps.
        if (not math.isfinite(waves) or round(waves)<1
                or abs(waves-round(waves))>4*math.ulp(waves)):
            raise ValueError("period: a global sine over all longitudes requires an integer "
                             "number of waves on 360 degrees (360/N deg or 2*pi*R/N km)")


def global_region(c,lat,lon):
    mask=np.ones(np.broadcast_shapes(np.shape(lat),np.shape(lon)),dtype=bool)
    if c.lat_range_deg is not None:
        lo,hi=c.lat_range_deg
        mask &= (lat>=lo)&(lat<=hi)
    if c.lon_range_deg is not None:
        lo,hi=c.lon_range_deg
        if abs(hi-lo)<360:
            mask &= (lon-lo)%360 <= (hi-lo)%360
    return mask


def global_seam_jump(c):
    period_deg=_global_period_deg(c)
    phase=2*np.pi*(180./period_deg)
    if not math.isfinite(phase):
        raise ValueError('period: nonfinite seam phase')
    jump=2*c.amplitude*abs(float(np.sin(phase)))
    threshold=.1*c.amplitude
    return dict(jump_tecu=jump,threshold_tecu=threshold,threshold_fraction=.1,
                strong=jump>threshold,scope='analytic jump at longitude phase cut; not an adjacent-grid difference')


def evaluate_global_tid(c,lat_deg,lon_deg,t,*,return_singular=False):
    """Longitude sine on supplied native nodes; no spherical atan2 phase."""
    validate_global_mode(c)
    lat,lon=np.broadcast_arrays(np.asarray(lat_deg,dtype=float),np.asarray(lon_deg,dtype=float))
    shift=0.0
    if c.dynamic:
        shift=np.rad2deg((finite_number("speed_m_s",c.speed_m_s,nonnegative=True)/(1000.*(6371.+c.ionosphere_height_km)))*t)
        if not math.isfinite(shift):
            raise ValueError("speed_m_s/time_s: nonfinite longitude displacement")
    dlon=(lon-c.center_lon-shift+180.)%360.-180.
    period_deg=_global_period_deg(c)
    phase=2*np.pi*(dlon/period_deg)
    if not np.all(np.isfinite(phase)):
        raise ValueError("period: nonfinite phase")
    out=np.where(global_region(c,lat,lon),_effective_amplitude(c,t)*np.sin(phase),0.0)
    singular=np.zeros(lat.shape,dtype=bool)
    return (out,singular) if return_singular else out


def _native_frame(c,field,t,g):
    count=_unique_meridian_count(field)
    lat,lon=np.meshgrid(field.lat_deg,field.lon_deg[:count],indexing="ij")
    pure,singular=evaluate_tid(c,lat,lon,t,g=g,return_singular=True)
    if not np.all(np.isfinite(pure)):
        raise ValueError("TID: nonfinite disturbance on the original grid")
    background=field.tec[:,:count]
    valid=np.isfinite(background)
    if c.amplitude is None:
        return background.copy(),pure,singular
    after=np.full(background.shape,np.nan)
    after[valid]=background[valid]+pure[valid]
    if not np.all(np.isfinite(after[valid])):
        raise ValueError("amplitude/input: nonfinite modified TEC")
    return after,pure,singular


def _singular_nodes(field, mask):
    return [dict(row=int(row),column=int(col),lat_deg=float(field.lat_deg[row]),
                 lon_deg=float(field.lon_deg[col]),s_rad=0.0)
            for row,col in zip(*np.nonzero(mask))]


def modified_map(c,field,t,*,g=None,return_singular=False):
    after,_,singular=_native_frame(c,field,t,g)
    values=_restore_meridian(after,field)
    if return_singular:
        return values,_singular_nodes(field,singular & np.isfinite(after))
    return values


def _frame_diagnostics(c,t,frame_epoch,after,pure,tid_amplitude):
    empty=bool(tid_amplitude>0 and _formation_factor(c,t)>0 and not np.any(pure))
    negative=after[np.isfinite(after) & (after<0)]
    minimum=float(negative.min()) if negative.size else None
    if empty:
        print(f"ПРЕДУПРЕЖДЕНИЕ: ΔTEC равно нулю во всех узлах сетки "
              f"при t={t:g} с (UTC {frame_epoch}).",file=sys.stderr)
    if negative.size:
        print(f"ПРЕДУПРЕЖДЕНИЕ: отрицательный GIM+TID при t={t:g} с (UTC {frame_epoch}). "
              f"Узлов: {negative.size}, минимум: {minimum:.12g} TECU.",file=sys.stderr)
    return dict(zero_disturbance_on_grid=empty,negative_node_count=int(negative.size),
                negative_min_tecu=minimum)


def save_map(path,field,values,vmin,vmax,title,*,value_label="TEC (TECU)"):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    cmap=plt.get_cmap("jet").with_extremes(bad="gray")
    fig,ax=plt.subplots(figsize=(11,5.5))
    try:
        zero_tid=value_label=="TID (TECU)" and vmin==0 and vmax==0
        mesh=ax.pcolormesh(field.lon_deg,field.lat_deg,np.ma.masked_invalid(values),
                           cmap=cmap,vmin=-1 if zero_tid else vmin,vmax=1 if zero_tid else vmax,shading="auto")
        ax.set(xlabel="Longitude (deg)",ylabel="Latitude (deg)",title=title)
        if zero_tid:
            ax.text(1.02,.5,"TID = 0 TECU",transform=ax.transAxes,rotation=90,va='center')
        else:
            fig.colorbar(mesh,ax=ax,label=value_label)
        fig.tight_layout()
        fig.savefig(path,dpi=160)
    finally:
        plt.close(fig)


def save_numerical_map(path,field,values,t,*,background=None,frame_epoch=None,background_mode=None):
    """Save the exact plotted GIM+TID array on its unchanged native grid."""
    extra={}
    if background is not None:
        extra=dict(background_method=np.array(background['method']),
                   background_source_epochs_utc=np.array([s['epoch_utc'] for s in background['sources']]),
                   background_source_map_indices=np.array([s['map_index'] for s in background['sources']]),
                   background_source_paths=np.array([s['path'] for s in background['sources']]),
                   background_source_sha256=np.array([s['sha256'] for s in background['sources']]),
                   background_weights=np.array(background['weights']),
                   background_mode=np.array(background_mode),
                   frame_epoch_utc=np.array(frame_epoch))
    np.savez_compressed(path,gim_plus_tid=values,lat_deg=field.lat_deg,lon_deg=field.lon_deg,
                        units=np.array('TECU'),source_epoch_utc=np.array(field.epoch.isoformat()),
                        time_s=np.array(t),**extra)


def reserve_output_paths(destination,count,*,include_tid=False,include_npz=False):
    """Reserve new names exclusively; never overwrite an existing output."""
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    while True:
        frame_max=run_max=-1
        for path in destination.iterdir():
            frame=re.fullmatch(r'gim_after_(\d+)\.(?:png|npz)',path.name,re.IGNORECASE)
            if frame is None and include_tid:
                frame=re.fullmatch(r'tid_(\d+)\.png',path.name,re.IGNORECASE)
            run_name=re.fullmatch(r'(?:original_gim(?:_(\d+))?\.png|provenance(?:_(\d+))?\.json)',path.name,re.IGNORECASE)
            if frame:
                frame_max=max(frame_max,int(frame[1]))
            if run_name:
                run_max=max(run_max,int(run_name[1] or run_name[2] or 0))
        run_number=run_max+1
        suffix=f'_{run_number:02d}' if run_number else ''
        original=destination/f'original_gim{suffix}.png'
        manifest=destination/f'provenance{suffix}.json'
        after=[destination/f'gim_after_{frame_max+1+i:04d}.png' for i in range(count)]
        tid_paths=[destination/f'tid_{frame_max+1+i:04d}.png' for i in range(count)] if include_tid else []
        npz_paths=[path.with_suffix('.npz') for path in after] if include_npz else []
        reserved=[]
        try:
            for path in [original,manifest,*after,*tid_paths,*npz_paths]:
                with path.open('xb'):
                    pass
                reserved.append(path)
        except FileExistsError:
            # Only our exclusive reservations are removed, never pre-existing files.
            for path in reserved:
                path.unlink()
            continue
        if include_tid:
            return original,after,manifest,tid_paths
        return original,after,manifest


def _profile_provenance(c, g):
    if c.tid_shape == "plume":
        return dict(
            field_model="spherical_plume", radius_km=g.transport.radius_km,
            plume_axis_vectors=g.vertices.tolist(), plume_axis_length_km=float(g.length_km[-1]),
            rotation_axis=g.transport.axis.tolist(),
            amplitude_definition="vertex amplitudes in TECU interpolated along the axis and multiplied by g(t)",
            transport="spherical rotation referenced to the first GEO vertex",
        )
    if c.tid_shape == "radial_wave":
        return dict(
            field_model="spherical_radial_wave", radius_km=g.radius_km,
            source_lat_deg=c.center_lat, source_lon_deg=c.center_lon,
            source_vector=g.center.tolist(), wavelength_km=g.wavelength_km, phase_rad=g.phase_rad,
            phase_speed_km_s=g.phase_speed_km_s, group_speed_km_s=g.group_speed_km_s,
            envelope_mode="fixed" if g.group_speed_km_s == 0.0 else "expanding",
            amplitude_definition="cosine coefficient before the radial envelope, multiplied by g(t)",
        )
    return dict(
        field_model="spherical_local_gaussian_anomaly", radius_km=g.radius_km,
        sigma_perp_deg=c.halfwidth_perp_deg/c.gaussian_edge_nsigma,
        sigma_parallel_deg=c.halfwidth_parallel_deg/c.gaussian_edge_nsigma,
        initial_center=g.center.tolist(), initial_direction=g.tangent.tolist(),
        rotation_axis=g.axis.tolist(),
        amplitude_definition="signed center TECU before formation; center equals amplitude times g(t)",
        transport="the existing spherical packet rotation",
    )


def run(c):
    prepared = c.validate()
    requested=c
    if c.amplitude is None:
        # Geometry is inactive. Safe internal values let the shared renderer run
        # without evaluating or recording a fictitious TID model.
        defaults=Config()
        names=('period','period_unit','center_lat','center_lon','propagation_azimuth_deg',
               'ionosphere_height_km','halfwidth_perp_deg','halfwidth_parallel_deg','gaussian_edge_nsigma')
        c=replace(c,**{name:getattr(defaults,name) for name in names},
                  localized=False,local_geometry='spherical',speed_m_s=0.,tid_shape="sine")
    g = geometry(c) if prepared is None else prepared
    if c.amplitude is None:
        tid_amplitude = 0.0
    elif c.tid_shape == "plume":
        tid_amplitude = float(np.max(np.abs(g.amplitude_tecu)))
    elif c.tid_shape == "gaussian_anomaly":
        tid_amplitude = abs(c.amplitude)
    else:
        tid_amplitude = c.amplitude
    if c.tid_shape in ("plume", "radial_wave"):
        model_label = f"{c.tid_shape} | GEO"
    else:
        model_label = f"localized={c.localized}, dynamic={c.dynamic}"
        if c.tid_shape == "gaussian_anomaly":
            model_label = f"{c.tid_shape} | {model_label}"
        if c.localized:
            model_label += f" | {c.local_geometry}"
    if c.ionex_path is None:
        raise ValueError("ionex_path: choose an input IONEX file in the settings")
    times=c.times()
    reference,backgrounds=prepare_backgrounds(c,times)
    field=backgrounds[0][0]
    valid=field.tec[np.isfinite(field.tec)]
    vmin,vmax=float(valid.min()),float(valid.max())
    for t,(frame_field,_) in zip(times,backgrounds):
        background_values=frame_field.tec[np.isfinite(frame_field.tec)]
        vmin=min(vmin,float(background_values.min()))
        vmax=max(vmax,float(background_values.max()))
        try:
            values,_,_=_native_frame(c,frame_field,t,g)
        except (ValueError, OverflowError) as error:
            if c.tid_shape == "sine":
                raise
            raise ValueError(f"{c.tid_shape}: {error}") from error
        finite=values[np.isfinite(values)]
        vmin=min(vmin,float(finite.min()))
        vmax=max(vmax,float(finite.max()))
    destination=Path(c.output_dir).resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError("output_dir: expected a directory")
    original_path,after_paths,manifest,tid_paths=reserve_output_paths(destination,len(times),include_tid=True,include_npz=True)
    seam_jump=None if c.localized or c.amplitude is None else global_seam_jump(c)
    if seam_jump is not None and seam_jump['strong']:
        print(f"\033[31mПРЕДУПРЕЖДЕНИЕ: скачок синуса на долготном разрезе "
              f"{seam_jump['jump_tecu']:.6g} TECU превышает 10% A "
              f"({seam_jump['threshold_tecu']:.6g} TECU). "
              "Это аналитический скачок; разрез может находиться вне выбранной области. Расчёт продолжается.\033[0m",
              file=sys.stderr)
    save_map(original_path,field,field.tec,vmin,vmax,
             f"Original GIM | background epoch {field.epoch.isoformat()}")
    frames=[]
    for i,(t,(frame_field,background)) in enumerate(zip(times,backgrounds)):
        frame_epoch=(reference.epoch+timedelta(seconds=t)).isoformat()
        after,pure_tid,pure_singular=_native_frame(c,frame_field,t,g)
        diagnostics=_frame_diagnostics(c,t,frame_epoch,after,pure_tid,tid_amplitude)
        singular_nodes=_singular_nodes(frame_field,pure_singular & np.isfinite(after))
        values=_restore_meridian(after,frame_field)
        filename=after_paths[i].name
        npz_path=after_paths[i].with_suffix('.npz')
        save_numerical_map(npz_path,frame_field,values,t,background=background,
                           frame_epoch=frame_epoch,background_mode=c.background_mode)
        save_map(destination/filename,frame_field,values,vmin,vmax,
                 f"{'GIM (no TID)' if c.amplitude is None else 'GIM + TID'} | t = {t:g} s | {model_label}"
                 + f" | {c.background_mode.title()} GIM | UTC {frame_epoch}")
        save_map(tid_paths[i],frame_field,_restore_meridian(pure_tid,frame_field),
                 -tid_amplitude,tid_amplitude,
                 f"TID | t = {t:g} s | {model_label}",value_label="TID (TECU)")
        pure_nodes=_singular_nodes(frame_field,pure_singular)
        frame=dict(index=i,time_s=t,png=filename,npz=npz_path.name,tid_png=tid_paths[i].name,
                   frame_epoch_utc=frame_epoch,background=background,diagnostics=diagnostics,
                   tid_singular_phase_node_count=len(pure_nodes),tid_singular_phase_nodes=pure_nodes,
                   singular_phase_node_count=len(singular_nodes),singular_phase_nodes=singular_nodes)
        if c.tid_shape == "plume":
            moved = g.vertices @ rotation(c, g.transport, t).T
            frame["plume_axis_vectors"] = moved.tolist()
            lat = np.rad2deg(np.arctan2(moved[:, 2], np.hypot(moved[:, 0], moved[:, 1])))
            lon = np.rad2deg(np.arctan2(moved[:, 1], moved[:, 0]))
            frame["plume_axis_lat_lon_deg"] = np.column_stack((lat, lon)).tolist()
        elif c.tid_shape == "radial_wave":
            center, shift = _radial_state(g, t)
            frame.update(radial_envelope_center_km=center, radial_phase_shift_km=shift)
        elif c.localized:
            q=rotation(c,g,t)
            center=q @ g.center
            lat=float(np.rad2deg(np.arctan2(center[2],np.hypot(center[0],center[1]))))
            lon=float(np.rad2deg(np.arctan2(center[1],center[0])))
            frame.update(center_lat=lat,center_lon=lon,center_vector=center.tolist(),
                         direction_vector=(q@g.tangent).tolist())
            if c.local_geometry == "equatorial_template":
                full_bounds = template_latitude_bounds(c, t, g=g).tolist()
                south, north = max(-90.0, full_bounds[0]), min(90.0, full_bounds[1])
                center_lat = lat + c.center_lat
                center_lon = (lon + c.center_lon + 180.) % 360. - 180.
                frame.update(template_center_lat=lat,template_center_lon=lon,
                             template_center_vector=frame.pop('center_vector'),
                             template_direction_vector=frame.pop('direction_vector'),
                             center_lat=center_lat, center_lon=center_lon,
                             center_vector=unit_vector(center_lat, center_lon).tolist() if abs(center_lat) <= 90. else None,
                             support_latitude_bounds_deg=[south, north] if south <= north else None,
                             unclipped_support_latitude_bounds_deg=full_bounds)
        else:
            shift=float(np.rad2deg(c.speed_m_s*t/(g.radius_km*1000.))) if c.dynamic else 0.
            frame.update(longitude_shift_deg=shift,phase_reference_lon_deg=(c.center_lon+shift+180)%360-180)
        frames.append(frame)
    import matplotlib
    formation_active = c.amplitude is not None and c.formation_time_s not in (None, 0.0)
    growth_term = "g(t)*" if formation_active else ""
    amplitude_symbol = "A_eff(t)" if formation_active else "A"
    amplitude_definition = "coefficient of sine before envelope; not the value at the center"
    if formation_active:
        amplitude_definition = (
            "A is the full sine coefficient before the spatial envelope; A_eff(t)=A*g(t). "
            "g(t) is zero for t<=0, follows formation_profile inside formation_time_s, "
            "and is one for t>=formation_time_s."
        )
    data=dict(schema_version=1,status="complete",created_utc=datetime.now(timezone.utc).isoformat(),
              input=dict(path=str(reference.path),sha256=reference.sha256,map_index=reference.map_index,
                         map_number=reference.map_number,epoch=reference.epoch.isoformat(),shape=list(reference.tec.shape),
                         lat_deg=reference.lat_deg.tolist(),lon_deg=reference.lon_deg.tolist(),
                         exponents_by_latitude=list(reference.exponents),missing_sentinel=9999,
                         finite_nodes=int(np.isfinite(reference.tec).sum())),
              background=dict(mode=c.background_mode,reference_epoch_utc=reference.epoch.isoformat(),
                              initial_epoch_utc=field.epoch.isoformat(),
                              time_reference="frame UTC = epoch(map_index) + time_s seconds",
                              static_policy="hold background at first requested time",
                              interpolation="exact native map at matching epoch; otherwise linear in time",
                              missing_policy="NaN if either bracketing node is missing; exact map uses its own mask",
                              extrapolation=False),
              input_geometry=dict(base_radius_km=reference.base_radius_km,source_height_km=reference.source_height_km,
                                  map_dimension=2),parameters=asdict(c),
              derived=(dict(ionosphere_height_km=c.ionosphere_height_km,radius_km=g.radius_km,
                           effective_azimuth_deg=90.0 if not c.dynamic and c.propagation_azimuth_deg is None else c.propagation_azimuth_deg,
                           period_rad=g.period_rad,sigma_perp_deg=c.halfwidth_perp_deg/c.gaussian_edge_nsigma if c.localized else None,
                           sigma_parallel_deg=c.halfwidth_parallel_deg/c.gaussian_edge_nsigma if c.localized else None,
                           initial_center=g.center.tolist() if c.localized else None,initial_direction=g.tangent.tolist() if c.localized else None,
                           field_model="spherical_local_sine_packet" if c.localized else "wrapped_longitude_sine",
                           wave_function="sin", center_tid_tecu=0.0,
                           amplitude_definition=amplitude_definition,
                           global_phase_formula=None if c.localized else
                           (f"I_region(lat,lon)*{amplitude_symbol}*sin(2*pi*wrap180(lon-center_lon-shift_deg(t))/period_deg); "
                            "shift_rad=v*t/(1000*r_km) if dynamic else 0"),
                           phase_policy=(dict(evaluation="discrete original GIM nodes; no interpolation",
                                             undefined_s_rad=0.0,
                                             coincidence_roundoff_tolerance=8*np.finfo(float).eps,
                                             detection="hypot(p_prime.dot(p0), p_prime.dot(u0))",
                                             scope="finite input nodes with nonzero envelope") if c.localized else
                                         dict(evaluation="discrete original GIM nodes; no interpolation",
                                              coordinate="wrap180(lon-center_lon-shift_deg(t))",singularities="none")),
                           rotation_axis=g.axis.tolist() if c.localized else None,
                           transport=f"TID(p,t)={growth_term}F0(Q(t)^T p); delta=v*t/r" if c.localized else "longitude shift; delta_lambda_rad=v*t/r if dynamic else 0; center_lat is not used in field")
                       if c.tid_shape == "sine" else _profile_provenance(c, g)),
              times_s=times,frames=frames,
              rendering=dict(colormap="jet",missing_color="gray",interpolation=False,shading="auto",
                             vmin=vmin,vmax=vmax),
              tid_rendering=dict(colormap="jet",interpolation=False,shading="auto",
                                 vmin=-tid_amplitude,vmax=tid_amplitude,units="TECU",
                                 domain="all original GIM grid nodes, including missing background TEC",
                                 outside_support=0.,zero_amplitude_display="uniform zero with TID=0 label"),
              runtime=dict(python=sys.version.split()[0],numpy=np.__version__,matplotlib=matplotlib.__version__),
              files=[original_path.name]+[x["png"] for x in frames]+[x["tid_png"] for x in frames]
                    +[x["npz"] for x in frames]+[manifest.name])
    if isinstance(requested.ionex_path,(list,tuple)):
        data['parameters']['ionex_path']=[str(Path(p).resolve()) for p in requested.ionex_path]
        data['background']['duplicate_epoch_policy']='prefer map from its own UTC day; otherwise unique available map'
    else:
        data["parameters"]["ionex_path"]=str(reference.path)
    paths=requested.ionex_path if isinstance(requested.ionex_path,(list,tuple)) else [requested.ionex_path]
    data['inputs']=[dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in paths]
    if c.localized:
        data['parameters'].pop('lat_range_deg',None)
        data['parameters'].pop('lon_range_deg',None)
    if c.localized and c.tid_shape in ("sine", "gaussian_anomaly"):
        data['derived']['packet_coordinates']='parallel=deg(atan2(p_prime.u0,p_prime.p0)); perp=deg(asin(p_prime.k0))'
        data['derived']['boundary_roundoff_tolerance_deg']=float(np.rad2deg(8*np.finfo(float).eps))
        data['derived']['support']='abs(parallel)<=R_parallel and abs(perp)<=R_perp; G=0 on boundary/outside; transported by Q'
        if c.local_geometry == "equatorial_template":
            derived=data['derived']
            derived.update(field_model=('equatorial_spherical_template_coordinate_shift'
                                        if c.tid_shape == "sine" else 'equatorial_gaussian_anomaly'),
                           transport=f'F(lat,lon,t)={growth_term}F_eq(lat-center_lat,wrap180(lon-center_lon),t); '
                                     'F_eq uses the original spherical Q(t), initial center (0,0)',
                           packet_coordinates='reference coordinates: lat_ref=lat-center_lat; '
                                              'lon_ref=wrap180(lon-center_lon); '
                                              'p_prime=Q(t)^T unit_vector(lat_ref,lon_ref); '
                                              'parallel=deg(atan2(p_prime.u0,p_prime.p0)); '
                                              'perp=deg(asin(p_prime.k0))',
                           support='reference spherical support translated in latitude/longitude; '
                                   'target support is clipped to [-90,90] degrees latitude; '
                                   'support_latitude_bounds_deg is null when the intersection is empty',
                           target_latitude_cos_correction=False,
                           distance_units_scope='period in km and speed in m/s refer to the reference sphere',
                           template_origin_lat_lon_deg=[0.,0.],
                           coordinate_shift_deg=[c.center_lat,c.center_lon],
                           out_of_reference_chart='zero when target or reference latitude is outside [-90,90]')
            for key in ('initial_center','initial_direction','rotation_axis'):
                derived['template_'+key]=derived.pop(key)
            if c.tid_shape == "sine":
                derived['phase_policy']['detection']='hypot(p_prime.dot(p0), p_prime.dot(u0)) in equatorial template'
            else:
                derived['distance_units_scope']='speed in m/s refers to the reference sphere'
    elif not c.localized:
        data['derived']['seam_jump']=seam_jump
        data['derived']['region']='fixed geographic lat_range_deg/lon_range_deg, endpoints included, None=all; outside TID=0'
    if not c.localized:
        for key in ("center_lat","propagation_azimuth_deg","halfwidth_perp_deg","halfwidth_parallel_deg","gaussian_edge_nsigma","local_geometry"):
            data["parameters"].pop(key,None)
        for key in ("effective_azimuth_deg","sigma_perp_deg","sigma_parallel_deg","initial_center","initial_direction","rotation_axis","center_tid_tecu"):
            data["derived"].pop(key,None)
    data['tid_enabled']=requested.amplitude is not None
    if requested.amplitude is None:
        data['parameters']=asdict(requested)
        data['derived']=dict(field_model='background_only',tid_enabled=False)
        for frame in data['frames']:
            frame.pop('longitude_shift_deg',None)
            frame.pop('phase_reference_lon_deg',None)
            frame['tid_enabled']=False
    data["parameters"]["output_dir"]=str(destination)
    manifest.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=_json_default),encoding="utf-8")
    return manifest


def main():
    try:
        settings={name:globals()[name] for name in Config.__dataclass_fields__}
        manifest=run(Config(**settings))
    except (ValueError,TypeError,OSError,OverflowError) as error:
        print(f"TID error: {error}",file=sys.stderr)
        return 1
    print(f"TID complete: {manifest}")
    return 0


# ЗАПУСК: этот блок выполняется автоматически при запуске файла целиком.
if __name__ == "__main__":
    raise SystemExit(main())
