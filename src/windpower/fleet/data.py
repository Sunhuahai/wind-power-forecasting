"""Read fleet SCADA and weather on the registered time grids."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import tarfile
from datetime import UTC, datetime, time as clock, timedelta
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from xml.etree import ElementTree
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np

from windpower.data.quality_scada import FIELD_MAP, parse_number
from windpower.data.scada_f01 import sha256_of
from windpower.data.scada_grid import STEP
from windpower.db.core import engine

SCADA_PROTOCOL = Path("configs/fleet_scada_validation.json")
ROW_FIELDS = ("统计时间", "设备名称", "平均网侧有功功率(kW)")
STATE_FIELDS = ("平均风速(m/s)", "风机故障时间(h)", "风机维护时间(h)", "风机发电时间(h)")
SCADA_COLUMNS = tuple(FIELD_MAP[field] for field in (ROW_FIELDS[2], *STATE_FIELDS))
SCADA_STATUS_FIELDS = ("fault_h", "maintenance_h", "generating_h", "nacelle_wind_speed_ms")
SCADA_MECHANICAL_COLUMNS = ("pitch1_deg", "pitch2_deg", "pitch3_deg", "rotor_rpm")
SITE_TZ = ZoneInfo("Asia/Shanghai")
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
D1_CUTOFF = clock(8, 45)
GFS_D1_TABLE = "research_nwp.fleet_gfs_d1"
GFS_SEVEN_DAY_TABLE = "research_nwp.fleet_gfs_7d"
GFS_12Z_CONTEXT_TABLE = "research_nwp.fleet_gfs_12z_context"
GFS_WIND_TILES_TABLE = "research_nwp.fleet_gfs_wind_tiles"
GFS_D1_COLUMNS = "snapshot, grid_lat, grid_lon, issued_at, valid_at, public_at, grib_key, grib_etag, u100, v100"
IFS_D1_TABLE = "research_nwp.fleet_ifs_d1"
FIELD_WEATHER_TABLE = "research_nwp.fleet_field_hourly"

GFS_WIND_VARIABLES = ("wind_speed_100m", "wind_direction_100m")
# Map each requested variable to a value from the issued archive row.
_GFS_VARIABLES = {
    "wind_speed_100m": lambda row: np.hypot(row[8], row[9]),
    "wind_direction_100m": lambda row: np.degrees(np.arctan2(-row[8], -row[9])) % 360,
    "wind_u_100m": lambda row: row[8],
    "wind_v_100m": lambda row: row[9],
}
GFS_D1_EXTRA_FIELDS = ("wind_u_80m", "wind_v_80m", "wind_gust_surface")
GFS_VARIABLES = (*_GFS_VARIABLES, *GFS_D1_EXTRA_FIELDS)
GFS_CONTEXT_HOURS = range(-6, 30)


def training_capacity_kw(train_power: np.ndarray) -> float:
    train_available = np.isfinite(train_power)
    if not train_available.any():
        raise ValueError("No usable training power for the policy proxy")
    capacity_kw = float(train_power[train_available].max())
    if capacity_kw <= 0:
        raise ValueError("Training maximum must be positive for the policy proxy")
    return capacity_kw


def _load_grid(zipped, member, turbine, start, end):
    """Fill the original time grid; gaps stay NaN and are never shifted."""
    grid = np.full((end - start) // STEP, np.nan)
    seen = set()
    with io.TextIOWrapper(zipped.open(member), encoding="gb18030", newline="") as raw:
        reader = csv.reader(raw)
        header = next(reader)
        timestamp, name, power = (header.index(column) for column in ROW_FIELDS)
        for row in reader:
            parts = len(row)
            if parts != len(header) and not (parts == len(header) + 1 and row[-1] == ""):
                raise ValueError(f"Unexpected row width in {member}:{reader.line_num}")
            observed_at = datetime.fromisoformat(row[timestamp].replace("/", "-"))
            if not start <= observed_at < end:
                continue
            index, remainder = divmod(observed_at - start, STEP)
            if remainder or index in seen or row[name] != turbine:
                raise ValueError(f"Unaligned time, duplicate or wrong turbine in {member}:{reader.line_num}")
            seen.add(index)
            value, _ = parse_number(row[power])
            if value is not None:
                grid[index] = value
    return grid


def read_weather(archive, start, end, turbines):
    grids = {turbine: np.full(((end - start).days * 24, 2), np.nan) for turbine in turbines}
    seen = set()
    (member,) = [
        entry for entry in archive.getmembers() if entry.isfile()
        and PurePosixPath(entry.name).name == "ALL_10_TURBINES_WEATHER.csv"
    ]
    with io.TextIOWrapper(archive.extractfile(member), encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            valid = datetime.strptime(row["time"], "%Y/%m/%d %H:%M")
            if not start <= valid < end:
                continue
            turbine = row["turbine_id"]
            if turbine not in grids or valid.minute != 0 or valid.second != 0:
                raise ValueError("Unexpected turbine or non-hourly weather timestamp")
            hour = (valid - start) // HOUR
            key = (turbine, hour)
            if key in seen:
                raise ValueError("Duplicate turbine/hour in forecast export")
            seen.add(key)
            speed, _ = parse_number(row["wind_speed_100m"])
            direction, _ = parse_number(row["wind_direction_100m"])
            if speed is not None and speed >= 0 and direction is not None and 0 <= direction <= 360:
                grids[turbine][hour] = speed, direction
    return grids


def load_delivery(path, cfg, start, end):
    digest = sha256_of(path)
    if digest != cfg["archive_sha256"]:
        raise ValueError(f"Expected the registered archive, got {digest}")
    power_by_turbine = {}
    with tarfile.open(path) as outer, TemporaryFile() as stage:
        weather = read_weather(outer, start, end, cfg["turbines"])
        (inner,) = [entry for entry in outer.getmembers() if entry.isfile() and entry.name.endswith(".zip")]
        with outer.extractfile(inner) as stream:
            shutil.copyfileobj(stream, stage)
        stage.seek(0)
        with ZipFile(stage, metadata_encoding="gb18030") as zipped:
            for turbine in cfg["turbines"]:
                (member,) = [m for m in zipped.namelist() if PurePosixPath(m).parent.name == cfg["partition"]
                             and PurePosixPath(m).name == f"{turbine}号风机十分钟数据.csv"]
                power_by_turbine[turbine] = _load_grid(zipped, member, turbine, start, end)
    return digest, power_by_turbine, weather


def load_gfs(snapshot, grid, start, end, *, cycle=12, allow_missing=False, variables=GFS_WIND_VARIABLES):
    """Return hourly values in the requested column order and the archive row digest.

    The default columns are 100 m wind speed and direction. The registered
    archive also exposes its raw wind vector. Late or absent hours stay NaN
    when allow_missing is enabled.
    """
    variables = tuple(variables)
    if not variables or not set(variables) <= set(GFS_VARIABLES):
        raise ValueError("Expected registered GFS variables")
    extended = not set(variables) <= _GFS_VARIABLES.keys()
    extractors = dict(_GFS_VARIABLES)
    for index, name in enumerate(GFS_D1_EXTRA_FIELDS, start=10):
        extractors[name] = lambda row, index=index: row[index]
    left = day_times(start.date())[1]
    right = day_times(end.date())[1]
    with local_database().connect() as conn, conn.connection.cursor() as cursor:
        key = snapshot_key(snapshot, cycle)
        rows = (read_extended_gfs_rows(cursor, key, snapshot, grid, left, right)
                if extended else read_rows(cursor, key, grid, left, right))
    expected = [left + i * HOUR for i in range((end - start) // HOUR)]
    if not allow_missing and [row[4] for row in rows] != expected:
        raise ValueError(f"Snapshot is incomplete: have {len(rows)} of {len(expected)} hours")
    weather = np.full((len(expected), len(variables)), np.nan)
    for row in rows:
        issued_at, valid_at, public_at = row[3:6]
        hour, remainder = divmod(valid_at - left, HOUR)
        issued, valid_start, cutoff = day_times((start + hour * HOUR).date(), cycle)
        if remainder or not 0 <= hour < len(expected) or issued_at != issued or (
            valid_at != valid_start + (hour % 24) * HOUR or public_at < issued_at
        ):
            raise ValueError(f"Invalid archive visibility at hour {hour}")
        if issued_at > cutoff or public_at > cutoff:
            if allow_missing:
                continue
            raise ValueError(f"Archive timestamp after cutoff at hour {hour}")
        if not np.isfinite(row[8:10]).all():
            raise ValueError("The archive snapshot has non-finite winds")
        weather[hour] = [extractors[name](row) for name in variables]
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return weather, digest


def shared_vendor_weather(weather):
    first, *remaining = weather.values()
    if any(not np.array_equal(first, series, equal_nan=True) for series in remaining):
        raise ValueError("The registered delivered-weather baseline requires shared weather")
    return first


def _fill_scada_grid(observations, rows, turbines, start):
    # An all-NULL source row is still a revision. NaN alone cannot mark empty slots.
    filled = np.zeros(observations.shape[:2], dtype=bool)
    for turbine, timestamp, *row in rows:
        index, offset = divmod(timestamp - start, STEP)
        if offset or not 0 <= index < len(observations) or turbine not in turbines:
            raise ValueError("SCADA row is outside the registered turbine or time grid")
        column = turbines[turbine]
        if filled[index, column]:
            if not np.array_equal(observations[index, column], np.asarray(row, dtype=float), equal_nan=True):
                raise ValueError(f"Conflicting SCADA revisions for {turbine} at {timestamp}")
            continue
        observations[index, column] = row
        filled[index, column] = True
    if not filled.any(axis=0).all():
        raise ValueError("SCADA query did not return all registered turbines")


def read_scada_matrix(cfg, start, end, fields, *, scada_cutoff=None, all_partitions=False):
    """Read a local-time SCADA grid with an optional inclusive observation cutoff."""
    archive = cfg["archive_sha256"]
    partition = cfg["partition"]
    turbines = {turbine: i for i, turbine in enumerate(cfg["turbines"])}
    mechanical = set(fields).intersection(SCADA_MECHANICAL_COLUMNS)
    if not fields or not set(fields) <= set(SCADA_COLUMNS + SCADA_MECHANICAL_COLUMNS):
        raise ValueError("Expected registered SCADA fields")
    if scada_cutoff is not None and scada_cutoff.tzinfo is not None:
        raise ValueError("SCADA cutoff must use the local time of the observation grid")
    observations = np.full(((end - start) // STEP, len(turbines), len(fields)), np.nan)
    with local_database().connect() as conn, conn.connection.driver_connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        grid = cursor.execute(
            "SELECT grid_lat, grid_lon FROM research_scada.fleet_deliveries WHERE archive_sha256 = %s",
            (archive,),
        ).fetchone()
        if grid is None:
            raise ValueError("The registered SCADA delivery must be imported before prediction")
        partition_clause = "" if all_partitions else "AND f.partition_name = %s"
        params = (archive,) if all_partitions else (archive, partition)
        cutoff_clause = "" if scada_cutoff is None else "AND s.observed_at <= %s"
        params += (list(turbines), start, end)
        if scada_cutoff is not None:
            params += (scada_cutoff,)
        columns = ", ".join(f"{'m' if field in mechanical else 's'}.{field}" for field in fields)
        mechanics_join = ("LEFT JOIN research_scada.fleet_mechanics_10m m USING (file_id, observed_at)"
                          if mechanical else "")
        # A named binary cursor bounds client memory. Place rows by time and turbine
        # so PostgreSQL need not sort or deduplicate the entire training window.
        with conn.connection.driver_connection.cursor(name="fleet_scada_grid", binary=True) as rows:
            rows.itersize = 8192
            rows.execute(
                f"""SELECT f.turbine, s.observed_at, {columns}
                FROM research_scada.fleet_files f
                JOIN research_scada.fleet_scada_10m s USING (file_id)
                {mechanics_join}
                WHERE f.archive_sha256 = %s {partition_clause}
                  AND f.turbine = ANY(%s)
                  AND s.observed_at >= %s AND s.observed_at < %s {cutoff_clause}
                """, params,
            )
            _fill_scada_grid(observations, rows, turbines, start)
    return observations, grid


def scada_status_abnormal_mask(observations, *, wind_threshold: float = 5.0):
    """Flag explicit fault, maintenance or high-wind idle SCADA samples.

    The returned boolean grid is aligned to ``(time, turbine)``. Missing status
    columns or values are treated as normal so synthetic panels without the
    registered status fields remain safe. This mask is only for training weights.
    """
    values = np.asarray(observations, dtype=float)
    if values.ndim != 3:
        raise ValueError("SCADA status observations must be a time-by-turbine-by-field grid")
    mask = np.zeros(values.shape[:2], dtype=bool)
    if values.shape[-1] >= 2:
        fault, maintenance = values[..., 0], values[..., 1]
        mask |= np.isfinite(fault) & (fault > 0.)
        mask |= np.isfinite(maintenance) & (maintenance > 0.)
    if values.shape[-1] >= 3:
        generating = values[..., 2]
        idle = np.isfinite(generating) & (generating == 0.)
        if values.shape[-1] >= 4:
            wind = values[..., 3]
            idle &= np.isfinite(wind) & (wind >= wind_threshold)
        else:
            idle[:] = False
        mask |= idle
    return mask


def read_scada(cfg, start, end):
    observations, grid = read_scada_matrix(cfg, start, end, SCADA_COLUMNS)
    # Match the original per-turbine reduction order for exact source parity.
    power = np.sum(np.ascontiguousarray(observations[:, :, 0].T), axis=0)
    state = np.ascontiguousarray(observations[:, :, 1:])
    state[state < 0] = np.nan
    durations = state[:, :, 1:]
    np.greater(durations, 0, out=durations, where=np.isfinite(durations))
    return power, fleet_state(state), grid


def read_extra_weather(archive_path, start, end, columns):
    totals = np.zeros(((end - start) // timedelta(hours=1), len(columns)))
    counts = np.zeros(totals.shape, dtype=int)
    with tarfile.open(archive_path) as archive:
        weather, = [entry for entry in archive.getmembers() if entry.isfile()
                    and PurePosixPath(entry.name).name == "ALL_10_TURBINES_WEATHER.csv"]
        with io.TextIOWrapper(archive.extractfile(weather), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                valid = datetime.strptime(row["time"], "%Y/%m/%d %H:%M")
                if not start <= valid < end:
                    continue
                hour = (valid - start) // timedelta(hours=1)
                for j, column in enumerate(columns):
                    value, _ = parse_number(row[column])
                    if value is not None and value >= 0:
                        totals[hour, j] += value
                        counts[hour, j] += 1
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def load_period(archive, cfg, start, end, protocol):
    digest, turbines, weather = load_delivery(archive, cfg, start, end)
    return (
        digest, np.sum(list(turbines.values()), axis=0), shared_vendor_weather(weather),
        read_extra_weather(archive, start, end, protocol["weather_columns"]),
    )


def observed_state(archive_path, cfg, start, end, *, by_turbine=False):
    shape = ((end - start) // STEP, len(cfg["turbines"]), len(STATE_FIELDS))
    values = np.full(shape, np.nan)
    with tarfile.open(archive_path) as archive, TemporaryFile() as stage:
        inner, = [m for m in archive.getmembers() if m.isfile() and m.name.endswith(".zip")]
        with archive.extractfile(inner) as source:
            shutil.copyfileobj(source, stage)
        stage.seek(0)
        with ZipFile(stage, metadata_encoding="gb18030") as zipped:
            for i, turbine in enumerate(cfg["turbines"]):
                filename, = [m for m in zipped.namelist()
                             if PurePosixPath(m).parent.name == cfg["partition"]
                             and PurePosixPath(m).name == f"{turbine}号风机十分钟数据.csv"]
                with io.TextIOWrapper(zipped.open(filename), encoding="gb18030", newline="") as stream:
                    rows = csv.reader(stream)
                    header = next(rows)
                    stamp = header.index("统计时间")
                    indices = [header.index(field) for field in STATE_FIELDS]
                    for row in rows:
                        when = datetime.fromisoformat(row[stamp].replace("/", "-"))
                        if start <= when < end:
                            index = (when - start) // STEP
                            for j, column in enumerate(indices):
                                value, _ = parse_number(row[column])
                                if value is not None and value >= 0:
                                    values[index, i, j] = value if j == 0 else float(value > 0)
    return values if by_turbine else fleet_state(values)


def fleet_state(values):
    state = np.full((len(values), len(STATE_FIELDS)), np.nan)
    for j, feature in enumerate(values.transpose(2, 0, 1)):
        usable = np.isfinite(feature).any(axis=1)
        reducer = np.nanmedian if j == 0 else np.nanmean
        state[usable, j] = reducer(feature[usable], axis=1)
    return state


def read_research_data(cfg, start, end):
    keys = {name: i for i, name in enumerate(cfg["turbines"])}
    digest = cfg["archive_sha256"]
    power = np.full((len(keys), (end - start) // STEP), np.nan)
    field = np.full((len(keys), (end - start) // HOUR, 4), np.nan)
    with local_database().connect() as conn, conn.connection.driver_connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        grid = cursor.execute(
            "SELECT grid_lat, grid_lon FROM research_scada.fleet_deliveries WHERE archive_sha256=%s", (digest,),
        ).fetchone()
        if grid is None:
            raise ValueError("The SCADA delivery must be imported")
        cursor.execute("""
            SELECT f.turbine, s.observed_at, min(s.grid_active_power_kw),
                   count(DISTINCT s.grid_active_power_kw)
            FROM research_scada.fleet_files f
            JOIN research_scada.fleet_scada_10m s USING (file_id)
            WHERE f.archive_sha256=%s AND s.observed_at >= %s AND s.observed_at < %s
            GROUP BY f.turbine, s.observed_at
        """, (digest, start, end))
        for name, when, value, versions in cursor:
            pos, remainder = divmod(when - start, STEP)
            if remainder or versions > 1:
                raise ValueError("Invalid grid or conflicting SCADA revision")
            power[keys[name], pos] = value
        cursor.execute(f"""
            SELECT turbine, valid_at, winds FROM {FIELD_WEATHER_TABLE}
            WHERE archive_sha256=%s AND valid_at >= %s AND valid_at < %s
        """, (digest, start, end))
        for name, when, winds in cursor:
            pos, remainder = divmod(when - start, HOUR)
            if remainder:
                raise ValueError("Delivered weather is not on the hourly grid")
            field[keys[name], pos] = winds
    return power, field, grid


def gfs_archived_counts(snapshot, grid, start, end, cycles):
    _, begin, _ = day_times(start.date())
    _, stop, _ = day_times(end.date())
    with local_database().connect() as conn, conn.connection.driver_connection.cursor() as cursor:
        counts = {}
        for cycle in cycles:
            archived, late = cursor.execute("""
                SELECT count(*), count(*) FILTER (
                    WHERE public_at > (
                      ((valid_at AT TIME ZONE %s)::date - 1) + time '08:45'
                    ) AT TIME ZONE %s
                )
                FROM research_nwp.fleet_gfs_d1
                WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND valid_at >= %s AND valid_at < %s
            """, (SITE_TZ.key, SITE_TZ.key, snapshot_key(snapshot, cycle), *grid, begin, stop)).fetchone()
            counts[cycle] = dict(archived_hours=archived, archive_after_cutoff_hours=late)
    return counts


def confirmed_coordinates(delivery, cfg):
    if sha256_of(delivery) != cfg["archive_sha256"]:
        raise ValueError("Private delivery checksum differs from the registered archive")
    with tarfile.open(delivery) as archive:
        workbook, = [m for m in archive.getmembers()
                     if m.isfile() and PurePosixPath(m.name).name == "机组坐标.xlsx"]
        weather, = [m for m in archive.getmembers()
                    if m.isfile() and PurePosixPath(m.name).name == "ALL_10_TURBINES_WEATHER.csv"]
        with ZipFile(io.BytesIO(archive.extractfile(workbook).read())) as xlsx:
            strings = ElementTree.fromstring(xlsx.read("xl/sharedStrings.xml"))
            string_values = ["".join(t.text or "" for t in item.findall(".//{*}t"))
                             for item in strings]
            sheet = ElementTree.fromstring(xlsx.read("xl/worksheets/sheet1.xml"))
            cells = []
            for row in sheet.findall(".//{*}row"):
                values = {}
                for cell in row.findall("{*}c"):
                    column = cell.attrib["r"].rstrip("0123456789")
                    value = cell.findtext("{*}v")
                    values[column] = string_values[int(value)] if cell.get("t") == "s" else value
                cells.append(values)
        if [cells[0][name] for name in ("A", "B", "C")] != ["机组号", "经度", "纬度"]:
            raise ValueError("Unexpected site workbook columns")
        coords = {row["A"]: (float(row["C"]), float(row["B"])) for row in cells[1:]}
        if len(coords) != len(cells) - 1 or set(coords) != set(cfg["turbines"]):
            raise ValueError("Workbook needs one coordinate per registered turbine")
        with io.TextIOWrapper(archive.extractfile(weather), encoding="utf-8-sig") as stream:
            seen = set()
            for row in csv.DictReader(stream):
                turbine = row["turbine_id"]
                seen.add(turbine)
                weather_coord = (float(row["latitude"]), float(row["longitude"]))
                if not np.allclose(coords[turbine], weather_coord, rtol=0, atol=1e-5):
                    raise ValueError("Weather and workbook coordinates differ")
            if seen != coords.keys():
                raise ValueError("Coordinate coverage differs from workbook")
    return coords


def confirmed_grid(delivery, cfg):
    coords = confirmed_coordinates(delivery, cfg)
    grids = {(round(4 * lat) / 4, round(4 * lon) / 4) for lat, lon in coords.values()}
    if len(grids) != 1:
        raise ValueError("The registered experiment requires a single shared nearest grid cell")
    return grids.pop()


def snapshot_key(snapshot, cycle):
    return snapshot if cycle == 12 else f"{snapshot}:{cycle:02d}Z"


def day_times(day, cycle=12):
    valid_start = datetime.combine(day, clock(), SITE_TZ).astimezone(UTC)
    issued_at = valid_start - (40 - cycle) * HOUR
    cutoff = datetime.combine(day - DAY, D1_CUTOFF, SITE_TZ).astimezone(UTC)
    return issued_at, valid_start, cutoff


def local_database():
    db = engine()
    if (db.url.host, db.url.port, db.url.database) != ("127.0.0.1", 55432, "windpower"):
        raise ValueError("Expected the local windpower development database")
    return db


def read_rows(cursor, snapshot, grid, left, right):
    return cursor.execute(
        f"SELECT {GFS_D1_COLUMNS} FROM {GFS_D1_TABLE} "
        "WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND valid_at >= %s AND valid_at < %s "
        "ORDER BY valid_at",
        (snapshot, *grid, left, right),
    ).fetchall()


def read_extended_gfs_rows(cursor, d1_snapshot, snapshot, grid, left, right):
    """Read supplemental fields from the same run, lead and GRIB object."""
    return cursor.execute(f"""
        SELECT d.snapshot, d.grid_lat, d.grid_lon, d.issued_at, d.valid_at, d.public_at,
               d.grib_key, d.grib_etag, d.u100, d.v100,
               w.wind_u_80m, w.wind_v_80m, w.wind_gust_surface
        FROM {GFS_D1_TABLE} d
        LEFT JOIN {GFS_SEVEN_DAY_TABLE} w
          ON w.snapshot = %s AND w.grid_lat = d.grid_lat AND w.grid_lon = d.grid_lon
          AND w.issued_at = d.issued_at AND w.valid_at = d.valid_at
          AND w.lead_hour = EXTRACT(EPOCH FROM (d.valid_at - d.issued_at)) / 3600
          AND w.grib_key = d.grib_key AND w.grib_etag = d.grib_etag
          AND w.public_at <= ((d.valid_at AT TIME ZONE 'Asia/Shanghai')::date - 1 + time '08:45')
                             AT TIME ZONE 'Asia/Shanghai'
        WHERE d.snapshot = %s AND d.grid_lat = %s AND d.grid_lon = %s
          AND d.valid_at >= %s AND d.valid_at < %s
        ORDER BY d.valid_at
    """, (snapshot, d1_snapshot, *grid, left, right)).fetchall()


def gfs_context_grid(rows, first, stop, cycle, *, lead_day=1):
    """Lay out the same issued run per target day, retaining unobserved context hours."""
    context = np.full(((stop - first).days, len(GFS_CONTEXT_HOURS), 5), np.nan)
    lead_offset = lead_day - 1
    first_lead = 40 - cycle + 24 * lead_offset
    for origin, issued, valid, published, lead, _, _, *values in rows:
        expected, midnight, cutoff = day_times(origin, cycle)
        target = origin + lead_offset * DAY
        hour = lead - first_lead
        if (not first <= target < stop or hour not in GFS_CONTEXT_HOURS
                or issued != expected or valid != midnight + (hour + 24 * lead_offset) * HOUR
                or published < issued):
            raise ValueError("Invalid issue or valid time in the GFS day context")
        if issued <= cutoff and published <= cutoff:
            context[(target - first).days, hour - GFS_CONTEXT_HOURS.start] = values
    if lead_day > 1:
        leads = first_lead + np.asarray(GFS_CONTEXT_HOURS)
        archived = (leads >= 40 - cycle) & (leads < 208 - cycle)
        scheduled = archived & ((leads <= 120) | (leads % 3 == 0))
        missing_hours = np.flatnonzero(archived & ~scheduled)
        if len(missing_hours):
            for day in context:
                for field in day.T:
                    field[missing_hours] = np.interp(missing_hours, np.flatnonzero(scheduled), field[scheduled])
    return context


def load_gfs_day_context(snapshot, grid, first, stop, *, cycle, dual_cycle=False, lead_day=1):
    """Align selected runs by valid hour and keep the target's original issue cutoff."""
    offset = (lead_day - 1) * DAY
    origin_first, origin_stop = first - offset, stop - offset
    with local_database().connect() as connection, connection.connection.cursor() as cursor:
        def read(run_cycle):
            lead = 40 - run_cycle + 24 * (lead_day - 1)
            rows = cursor.execute(f"""
                SELECT target_day, issued_at, valid_at, public_at, lead_hour, grib_key, grib_etag,
                       wind_u_100m, wind_v_100m, wind_u_80m, wind_v_80m, wind_gust_surface
                FROM {GFS_SEVEN_DAY_TABLE}
                WHERE snapshot = %s AND grid_lat = %s AND grid_lon = %s AND cycle = %s
                  AND target_day >= %s AND target_day < %s AND lead_hour >= %s AND lead_hour < %s
                ORDER BY target_day, lead_hour
            """, (snapshot, *grid, run_cycle, origin_first, origin_stop, lead + GFS_CONTEXT_HOURS.start,
                  lead + GFS_CONTEXT_HOURS.stop)).fetchall()
            if run_cycle == 12 and lead_day == 1:
                rows += cursor.execute(f"""
                    SELECT target_day, issued_at, valid_at, public_at, lead_hour, grib_key, grib_etag,
                           wind_u_100m, wind_v_100m, wind_u_80m, wind_v_80m, wind_gust_surface
                    FROM {GFS_12Z_CONTEXT_TABLE}
                    WHERE snapshot = %s AND grid_lat = %s AND grid_lon = %s
                      AND target_day >= %s AND target_day < %s ORDER BY target_day, lead_hour
                """, (snapshot, *grid, origin_first, origin_stop)).fetchall()
            return rows

        rows = read(cycle)
        context = gfs_context_grid(rows, first, stop, cycle, lead_day=lead_day)
        if dual_cycle:
            other_rows = read(12)
            other = gfs_context_grid(other_rows, first, stop, 12, lead_day=lead_day)
            context = np.concatenate((context, other), axis=-1)
            rows.extend(other_rows)
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return context, digest


def load_medium_gfs(snapshot, grid, start, end, *, cycle, lead_day, variables, allow_missing):
    """Load one business lead day from each run visible at its original D+1 cutoff."""
    lead_offset = lead_day - 1
    first_hour = 40 - cycle + lead_offset * 24
    _, left, _ = day_times(start.date(), cycle)
    _, right, _ = day_times(end.date(), cycle)
    with local_database().connect() as connection, connection.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT target_day, issued_at, valid_at, public_at, lead_hour, grib_key, grib_etag,
                   wind_u_100m, wind_v_100m, wind_u_80m, wind_v_80m, wind_gust_surface
            FROM {GFS_SEVEN_DAY_TABLE}
            WHERE snapshot = %s AND grid_lat = %s AND grid_lon = %s AND cycle = %s
              AND target_day >= %s AND target_day < %s AND lead_hour >= %s AND lead_hour < %s
              AND valid_at >= %s AND valid_at < %s
            ORDER BY target_day, lead_hour
        """, (snapshot, *grid, cycle, start.date() - lead_offset * DAY, end.date() - lead_offset * DAY,
              first_hour, first_hour + 24, left, right)).fetchall()
    raw, scheduled = medium_weather_grid(rows, start.date(), end.date(), cycle, lead_day)
    outputs = {
        "wind_u_100m": raw[:, 0], "wind_v_100m": raw[:, 1],
        "wind_speed_100m": np.hypot(raw[:, 0], raw[:, 1]),
        "wind_direction_100m": np.degrees(np.arctan2(-raw[:, 0], -raw[:, 1])) % 360,
        "wind_u_80m": raw[:, 2], "wind_v_80m": raw[:, 3], "wind_gust_surface": raw[:, 4],
    }
    weather = np.column_stack([outputs[name] for name in variables])
    if not np.isfinite(weather).any():
        raise ValueError(f"GFS D+{lead_day} has no visible values before the registered cutoff")
    if not allow_missing and not np.isfinite(weather.reshape(-1, 24, len(variables))[:, scheduled]).all():
        raise ValueError(f"GFS D+{lead_day} is missing a scheduled hour before the registered cutoff")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return weather, digest


def medium_weather_grid(rows, start, stop, cycle, lead_day):
    """Interpolate structural 3 h spacing in each run without filling missing archive records."""
    offset = lead_day - 1
    lead0 = 40 - cycle + offset * 24
    hours = np.arange(24)
    scheduled = hours[((hours + lead0) <= 120) | ((hours + lead0) % 3 == 0)]
    raw = np.full(((stop - start).days, 24, 5), np.nan)
    for origin, issued, valid, published, lead, _, _, *values in rows:
        expected_issue, valid_start, cutoff = day_times(origin, cycle)
        day, hour = (origin - start).days + offset, lead - lead0
        if (issued != expected_issue or hour not in scheduled or not 0 <= day < len(raw)
                or valid != valid_start + (offset * 24 + hour) * HOUR or published < issued):
            raise ValueError("Medium-range forecast row does not match its issue and lead grid")
        if published <= cutoff:
            raw[day, hour] = values
    unscheduled = np.setdiff1d(hours, scheduled)
    if len(unscheduled):
        for day in raw:
            for field in day.T:
                field[unscheduled] = np.interp(unscheduled, scheduled, field[scheduled])
    return raw.reshape(-1, 5), scheduled


def load_ifs(first, end, *, allow_missing=False):
    start_day, end_day = first.date(), end.date()
    with local_database().connect() as connection, connection.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT target_day, issued_at, valid_start, response_sha256, hourly FROM {IFS_D1_TABLE}
            WHERE target_day >= %s AND target_day < %s ORDER BY target_day
        """, (start_day, end_day)).fetchall()
    expected = [start_day + i * DAY for i in range((end_day - start_day).days)]
    if not allow_missing and [row[0] for row in rows] != expected:
        raise ValueError(f"Incomplete IFS archive: {len(rows)}/{len(expected)} target days")
    if any((issued, valid) != day_times(day)[:2] for day, issued, valid, _, _ in rows):
        raise ValueError("IFS archive timestamps differ from registration")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    weather = np.full((len(expected), 24, 4), np.nan)
    for day, _, _, _, hourly in rows:
        weather[(day - start_day).days] = np.array(hourly).reshape(24, 4)
    return weather.reshape(-1, 4), digest
