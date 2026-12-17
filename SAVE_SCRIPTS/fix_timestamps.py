"""Repara timestamps inválidos y completa años ISO con malla de 15 minutos (SAVE).

Ejemplo:
  python3 fix_timestamps.py ../SAVE/save/ordered_files -w 8 --limit-files 2
  # ruta               : CSV o carpeta a procesar (por defecto: ../SAVE/save/ordered_files)
  # -w 8               : procesos en paralelo (por defecto: 8)
  # --limit-files 2    : solo los primeros 2 archivos, para pruebas
  # --min-days-pct     : % mínimo de días presentes (>= umbral) para completar años ISO (defecto: 75)
  # --report RUTA      : CSV resumen de años ISO por archivo
  # --no-report        : no generar el CSV resumen
  # Siempre sobrescribe el archivo de entrada.

Repara timestamps_local no válidos por interpolación con sus vecinos y añade
las filas que falten con paso de 15 minutos en los años ISO presentes en el
archivo que tengan al menos un 75% de los días. Las filas nuevas quedan con
imp=1 y energy vacío, para que apply_locf.py las complete después.
También actualiza weekday, iso_week, iso_year, hora y minutos cuando existen.

SAVE usa la hora local del Reino Unido (Europe/London) en timestamp_local,
sin zona horaria. La malla de 15 minutos se construye en hora local "de reloj":
al adelantar el reloj en primavera habrá instantes que no ocurrieron en tiempo
real pero aparecen en la malla; al atrasarlo en otoño la hora repetida puede
aparecer dos veces en los datos reales. El procesamiento posterior puede
promediar/gestionar duplicados si fuera necesario.
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "SAVE" / "save" / "ordered_files"
)
ID_COL = "id"
ALT_ID_COL = "bmg_id"
TIME_COL = "timestamp_local"
VALUE_COL = "energy"
FLAG_COL = "imp"
STEP_MINUTES = 15
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
MIN_PRESENT_DAYS_PCT = 75.0
REPORT_SUFFIX = ".iso_years.csv"
REPORT_COLUMNS = [
    "file",
    "iso_year",
    "complete",
    "expected_days",
    "present_days",
    "present_days_pct",
    "missing_days",
    "missing_days_pct",
    "expected_rows",
    "present_rows",
    "added_rows",
    "imputed_rows",
]

STEP = pd.Timedelta(minutes=STEP_MINUTES)


def natural_sort_key(path: Path) -> list[int | str]:
    """Ordena números de forma natural: 1, 2, 10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Convierte timestamp_local a datetime naive."""
    text = series.astype("string").str.strip()
    return pd.to_datetime(text, errors="coerce", utc=False)


def id_column(df: pd.DataFrame) -> str | None:
    if ID_COL in df.columns:
        return ID_COL
    if ALT_ID_COL in df.columns:
        return ALT_ID_COL
    return None


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    """Posiciones de las filas de cada serie (por id)."""
    col = id_column(df)
    if col is None:
        return [np.arange(len(df))]
    return [
        np.asarray(positions, dtype=np.int64)
        for positions in df.groupby(col, sort=False, dropna=False).indices.values()
    ]


def find_csv_files(target: Path) -> list[Path]:
    """Devuelve los CSV reales, sin temporales ni duplicados de macOS."""
    if target.is_file():
        return [target]
    return sorted(
        (
            path
            for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak", ".iso_years.csv"))
            and "__MACOSX" not in path.parts
        ),
        key=natural_sort_key,
    )


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Límites [inicio, fin) del año ISO."""
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Momentos cada 15 min en [start, end)."""
    return pd.date_range(start, end, freq=STEP, inclusive="left")


def year_grid(
    year: int,
) -> tuple[pd.DatetimeIndex, list[str], set[str], set[date]]:
    """Momentos, claves formateadas y fechas esperadas para un año ISO."""
    start, end = iso_year_bounds(year)
    moments = expected_timestamps(start, end)
    keys = moments.strftime(TS_FORMAT).tolist()
    days = set(pd.date_range(start, end, freq="D", inclusive="left").date)
    return moments, keys, set(keys), days


def default_report_path(target: Path) -> Path:
    name = target.stem if target.is_file() else target.name
    return target.parent / f"{name}{REPORT_SUFFIX}"


def update_temporal_columns(
    df: pd.DataFrame, positions: list[int] | np.ndarray, moments: pd.DatetimeIndex,
) -> None:
    """Actualiza weekday/iso_week/iso_year/hora/minutos para las filas dadas."""
    if len(positions) == 0:
        return
    iso = moments.isocalendar()
    updates = {
        "weekday": iso["day"],
        "iso_week": iso["week"],
        "iso_year": iso["year"],
        "hora": moments.hour,
        "minutos": moments.minute,
    }
    for column, values in updates.items():
        if column in df.columns:
            df.iloc[positions, df.columns.get_loc(column)] = [
                str(int(value)) for value in values
            ]


def fix_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, pd.Series]:
    """Repara timestamps inválidos y devuelve (df, reparados, sin reparar, parsed)."""
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")

    parsed = parse_timestamps(df[TIME_COL])
    invalid = parsed.isna().to_numpy()
    times = parsed.to_numpy(dtype="datetime64[ns]")
    values = df[TIME_COL].to_numpy(dtype=object).copy()
    fixed = np.zeros(len(df), dtype=bool)
    unresolved = 0
    fixed_parts: list[np.ndarray] = []
    moment_parts: list[np.ndarray] = []
    step_ns = STEP.value

    for positions in group_positions(df):
        missing = positions[invalid[positions]]
        if missing.size == 0:
            continue
        valid = positions[~invalid[positions]]
        if valid.size == 0:
            unresolved += int(missing.size)
            continue

        index = np.searchsorted(valid, missing, side="left")
        has_before = index > 0
        has_after = index < valid.size
        before_pos = valid[np.maximum(index - 1, 0)]
        after_pos = valid[np.minimum(index, valid.size - 1)]

        start_ns = times[before_pos].astype("datetime64[ns]").astype(np.int64)
        end_ns = times[after_pos].astype("datetime64[ns]").astype(np.int64)
        span_ns = end_ns - start_ns
        row_span = (missing - before_pos).astype(np.float64)
        full_span = (after_pos - before_pos).astype(np.float64)

        new_ns = np.empty(missing.size, dtype=np.int64)
        both = has_before & has_after
        interpolate = both & (span_ns > 0)
        new_ns[interpolate] = start_ns[interpolate] + (
            span_ns[interpolate] * (row_span[interpolate] / full_span[interpolate])
        ).astype(np.int64)

        fallback = both & ~interpolate
        new_ns[fallback] = start_ns[fallback] + step_ns * (
            missing[fallback] - before_pos[fallback]
        ).astype(np.int64)

        only_before = has_before & ~has_after
        new_ns[only_before] = start_ns[only_before] + step_ns * (
            missing[only_before] - before_pos[only_before]
        ).astype(np.int64)

        only_after = ~has_before & has_after
        new_ns[only_after] = end_ns[only_after] - step_ns * (
            after_pos[only_after] - missing[only_after]
        ).astype(np.int64)

        moments = pd.DatetimeIndex(new_ns.astype("datetime64[ns]"))
        values[missing] = moments.strftime(TS_FORMAT).to_numpy(dtype=object)
        fixed[missing] = True
        fixed_parts.append(missing)
        moment_parts.append(new_ns)

    normalized = parsed.dt.strftime(TS_FORMAT)
    values[~invalid] = normalized[~invalid].to_numpy(dtype=object)
    df[TIME_COL] = values

    if fixed_parts:
        fixed_all = np.concatenate(fixed_parts)
        moments_all = pd.DatetimeIndex(np.concatenate(moment_parts).astype("datetime64[ns]"))
        update_temporal_columns(df, fixed_all, moments_all)

    imp = (
        pd.to_numeric(df[FLAG_COL], errors="coerce")
        .fillna(0)
        .to_numpy(dtype="int8")
        if FLAG_COL in df.columns
        else np.zeros(len(df), dtype="int8")
    )
    imp[fixed] = 1
    df[FLAG_COL] = imp

    final_parsed = parse_timestamps(df[TIME_COL])
    return df, int(fixed.sum()), int(unresolved), final_parsed


def complete_timestamps(
    df: pd.DataFrame,
    min_present_days_pct: float = MIN_PRESENT_DAYS_PCT,
    parsed: pd.Series | None = None,
) -> tuple[pd.DataFrame, int, list[dict]]:
    """Añade filas faltantes en años ISO con >= umbral % de días presentes."""
    if df.empty or TIME_COL not in df.columns:
        return df, 0, []

    if parsed is None:
        parsed = parse_timestamps(df[TIME_COL])
    value_cols = [c for c in (VALUE_COL,) if c in df.columns]
    columns = list(df.columns)

    existing_imp_counts: dict[int, int] = {}
    if FLAG_COL in df.columns:
        imp_flags = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy() != 0
        valid_imp = parsed.notna().to_numpy() & imp_flags
        if valid_imp.any():
            imp_years = parsed[valid_imp].dt.isocalendar()["year"].value_counts()
            existing_imp_counts = {int(year): int(count) for year, count in imp_years.items()}

    grids: dict[int, tuple[pd.DatetimeIndex, list[str], set[str], set[date]]] = {}
    coverage: dict[int, dict] = {}

    def get_grid(year: int):
        if year not in grids:
            grids[year] = year_grid(year)
        return grids[year]

    def get_coverage(year: int):
        if year not in coverage:
            moments, _, _, expected_days = get_grid(year)
            coverage[year] = {
                "expected_days": len(expected_days),
                "expected_rows": len(moments),
                "present_days": set(),
                "present_keys": set(),
                "added_rows": 0,
                "complete": True,
            }
        return coverage[year]

    valid = parsed.notna().to_numpy()
    if valid.any():
        valid_years = parsed[valid].dt.isocalendar()["year"].astype(int)
        valid_days = parsed[valid].dt.date
        for year in valid_years.unique():
            get_coverage(int(year))
        for year, day in zip(valid_years.to_numpy(), valid_days.to_numpy()):
            get_coverage(int(year))["present_days"].add(day)
        valid_keys = parsed[valid].dt.strftime(TS_FORMAT)
        for year, key in zip(valid_years.to_numpy(), valid_keys.to_numpy()):
            get_coverage(int(year))["present_keys"].add(str(key))

    selected_years: list[int] = []
    for year, info in sorted(coverage.items()):
        present_days = len(info["present_days"])
        expected_days = info["expected_days"]
        present_pct = (present_days / expected_days * 100) if expected_days else 0.0
        info["present_days_count"] = present_days
        info["present_days_pct"] = present_pct
        info["missing_days"] = expected_days - present_days
        info["missing_days_pct"] = 100.0 - present_pct
        if present_pct >= min_present_days_pct:
            selected_years.append(year)

    reports: list[dict] = []
    for year, info in sorted(coverage.items()):
        reports.append(
            {
                "iso_year": year,
                "complete": False,
                "expected_days": info["expected_days"],
                "present_days": info["present_days_count"],
                "present_days_pct": round(info["present_days_pct"], 6),
                "missing_days": info["missing_days"],
                "missing_days_pct": round(info["missing_days_pct"], 6),
                "expected_rows": info["expected_rows"],
                "present_rows": 0,
                "added_rows": 0,
                "imputed_rows": int(existing_imp_counts.get(year, 0)),
            }
        )
    report_by_year = {r["iso_year"]: r for r in reports}

    if not selected_years:
        return df, 0, reports

    # Determine present row counts for selected years
    if valid.any():
        valid_years = parsed[valid].dt.isocalendar()["year"].astype(int)
        counts = valid_years.value_counts()
        for year, count in counts.items():
            y = int(year)
            if y in report_by_year:
                report_by_year[y]["present_rows"] = int(count)

    added_rows: list[dict] = []
    added_parts: list[np.ndarray] = []
    moment_parts: list[np.ndarray] = []
    # Precompute per-year missing masks once.
    selected_info = {}
    for year in selected_years:
        moments, keys, _, _ = get_grid(year)
        info = coverage[year]
        present_keys = info["present_keys"]
        missing_mask = np.fromiter((key not in present_keys for key in keys), dtype=bool, count=len(keys))
        if not missing_mask.any():
            report_by_year[year]["complete"] = True
            continue
        missing_positions = np.flatnonzero(missing_mask)
        selected_info[year] = (moments, keys, missing_positions)
        report_by_year[year]["complete"] = True

    if not selected_info:
        # No missing rows but years may be complete
        for year in selected_years:
            report_by_year[year]["complete"] = True
        return df, 0, reports

    for positions in group_positions(df):
        template = df.loc[positions[0]].to_dict()
        group_added_positions: list[int] = []
        group_added_moments: list[pd.Timestamp] = []
        base_index = len(df) + len(added_rows)
        for year, (moments, keys, missing_positions) in selected_info.items():
            if missing_positions.size == 0:
                continue
            year_moments = moments.take(missing_positions)
            for moment, stamp in zip(year_moments, np.asarray(keys, dtype=object)[missing_positions]):
                row = dict(template)
                row[TIME_COL] = str(stamp)
                if VALUE_COL in row:
                    row[VALUE_COL] = ""
                if FLAG_COL in row:
                    row[FLAG_COL] = "1"
                # clear id-specific non-temporal? keep template as-is (copy of first row)
                added_rows.append(row)
                group_added_positions.append(base_index + len(group_added_positions))
                group_added_moments.append(moment)
            coverage[year]["added_rows"] += int(missing_positions.size)

        if group_added_positions:
            added_parts.append(np.asarray(group_added_positions, dtype=np.int64))
            moment_parts.append(pd.DatetimeIndex(group_added_moments))

    for year in selected_years:
        rep = report_by_year[year]
        rep["added_rows"] = int(coverage[year]["added_rows"])
        rep["imputed_rows"] = int(existing_imp_counts.get(year, 0)) + rep["added_rows"]
        rep["complete"] = True

    if not added_rows:
        return df, 0, reports

    added_df = pd.DataFrame(added_rows, columns=columns)
    # Ensure flag column exists / is 1 for added rows
    if FLAG_COL not in added_df.columns:
        added_df[FLAG_COL] = "1"
    result = pd.concat([df, added_df], ignore_index=True)

    if added_parts:
        added_all = np.concatenate(added_parts)
        moments_all = pd.DatetimeIndex(np.concatenate([m.values for m in moment_parts]).astype("datetime64[ns]"))
        update_temporal_columns(result, added_all, moments_all)

    return result, len(added_rows), reports


def process_file(csv_path: Path, min_present_days_pct: float) -> tuple[bool, str, int, int, int, list[dict]]:
    """Repara y completa un CSV sobrescribiéndolo."""
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed_df, fixed, unresolved, parsed = fix_timestamps(df)
        fixed_df, added, reports = complete_timestamps(
            fixed_df, min_present_days_pct=min_present_days_pct, parsed=parsed
        )
        id_col = id_column(fixed_df)
        sort_cols = [id_col, TIME_COL] if id_col else [TIME_COL]
        fixed_df = fixed_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        # Write CSV
        with open(temp_path, "w", newline="", encoding="utf-8") as fp:
            fixed_df.to_csv(fp, index=False, lineterminator="\n")
        temp_path.replace(csv_path)

        for report in reports:
            report["file"] = csv_path.name
        detail = f"{len(fixed_df):,} filas, {fixed:,} reparados, {added:,} nuevos"
        if unresolved:
            detail += f", {unresolved:,} sin vecinos"
        return True, f"OK ({detail})", fixed, unresolved, added, reports
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return False, f"ERROR: {exc}", 0, 0, 0, []


def write_report(reports: list[dict], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for report in sorted(reports, key=lambda r: (r.get("file", ""), int(r.get("iso_year", 0)))):
        row = {col: report.get(col, "") for col in REPORT_COLUMNS}
        rows.append(row)
    df = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    df.to_csv(report_path, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", default=str(DEFAULT_PATH),
        help="CSV o directorio a procesar. Por defecto: ../SAVE/save/ordered_files",
    )
    parser.add_argument("-w", "--workers", type=int, default=8)
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument(
        "--min-days-pct", type=float, default=MIN_PRESENT_DAYS_PCT,
        help=f"%% mínimo de días presentes para completar un año ISO (defecto: {MIN_PRESENT_DAYS_PCT})",
    )
    parser.add_argument("--report", default=None, help="Ruta del CSV resumen")
    parser.add_argument("--no-report", action="store_true", help="No generar CSV resumen")
    args = parser.parse_args()

    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
        return 1
    if not (0 < args.min_days_pct <= 100):
        print("Error: --min-days-pct debe estar entre 0 y 100.")
        return 1

    target = Path(args.path)
    if not target.exists():
        print(f"Error: la ruta '{target}' no existe.")
        return 1

    files = find_csv_files(target)
    if args.limit_files is not None:
        files = files[: args.limit_files]
    if not files:
        print(f"No se encontraron archivos .csv en '{target}'.")
        return 0

    print(f"Archivos a procesar: {len(files):,}. Destino: en sitio", flush=True)
    done = errors = total_fixed = total_unresolved = total_added = 0
    all_reports: list[dict] = []

    def handle_result(path: Path, result):
        nonlocal done, errors, total_fixed, total_unresolved, total_added
        ok, msg, fixed, unresolved, added, reports = result
        print(f"[{done+errors+1}/{len(files)}] {path.name} ... {msg}", flush=True)
        done += ok
        errors += not ok
        total_fixed += fixed
        total_unresolved += unresolved
        total_added += added
        all_reports.extend(reports)

    work = [(p, args.min_days_pct) for p in files]
    if args.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(_worker, work)
            for path, result in zip(files, results):
                handle_result(path, result)
    else:
        for path, mp in work:
            handle_result(path, process_file(path, mp))

    if not args.no_report:
        report_path = Path(args.report) if args.report else default_report_path(target)
        write_report(all_reports, report_path)
        print(f"Resumen ISO años: {report_path}", flush=True)

    print(
        f"\nFinalizado: {done:,} procesados, {errors:,} errores. "
        f"Reparados: {total_fixed:,}. Nuevos: {total_added:,}. "
        f"Sin vecinos: {total_unresolved:,}."
    )
    return 0 if errors == 0 else 1


def _worker(args):
    path, min_present_days_pct = args
    return process_file(path, min_present_days_pct)


if __name__ == "__main__":
    sys.exit(main())
