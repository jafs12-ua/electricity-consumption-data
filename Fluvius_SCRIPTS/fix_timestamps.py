"""Repara timestamps inválidos y completa años ISO con malla de 15 minutos."""

# Ejemplo:
#   python3 fix_timestamps.py ../Fluvius/ordered_files -w 8 --limit-files 2
#   # ruta               : CSV o carpeta a procesar (por defecto: ../Fluvius/ordered_files)
#   # -w 8               : procesos en paralelo (por defecto: 8)
#   # --limit-files 2    : solo los primeros 2 archivos, para pruebas
#   # --min-days-pct     : % mínimo de días presentes (>= umbral) para completar años ISO (defecto: 75)
#   # --report RUTA      : CSV resumen de años ISO completos por archivo
#   # --no-report        : no generar el CSV resumen
#   # Siempre sobrescribe el archivo de entrada.
#
# Repara los timestamps no válidos por interpolación con sus vecinos y añade
# las filas que falten con paso de 15 minutos en el año ISO 2024 (siempre) y
# en cualquier otro año ISO presente en el archivo que tenga al menos un 75%
# de los días. Las filas nuevas quedan con imp=1 y los volúmenes vacíos
# (offtake_kwh, injection_kwh), para que un paso posterior de imputación
# (LOCF) los complete.
# Los indicadores (bomba de calor, vehículo eléctrico, PV) y la categoría de
# contrato se copian del primer registro del mismo id. También actualiza date,
# weekday, iso_week, iso_year, hora y minutos cuando existen, y genera un CSV
# resumen con los años ISO completos de cada archivo.
#
# Fluvius usa la hora local de Bélgica (Europe/Brussels) sin zona horaria. La
# malla de 15 minutos se construye con la hora local "de reloj": se añaden
# también los instantes que no existen al adelantar el reloj en primavera
# (2024-03-31 02:00–02:45) y se conservan las dos horas repetidas al atrasarlo
# en otoño (2024-10-27 02:00–02:45). El heatmap promedia después las filas que
# comparten el mismo timestamp local.

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "Fluvius" / "ordered_files"
)
ID_COL = "id"
TIME_COL = "timestamp"
DATE_COL = "date"
VALUE_COLUMNS = ("offtake_kwh", "injection_kwh")
FLAG_COL = "imp"
STEP_MINUTES = 15
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
ISO_YEAR = 2024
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
    """Convierte 'timestamp' a datetime, aceptando el sufijo Z de Fluvius."""
    text = series.astype("string").str.strip().str.replace("Z", "", regex=False)
    return pd.to_datetime(text, errors="coerce", utc=False)


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    """Posiciones de las filas de cada serie (por id)."""
    if ID_COL not in df.columns:
        return [np.arange(len(df))]
    return [
        np.asarray(positions, dtype=np.int64)
        for positions in df.groupby(ID_COL, sort=False, dropna=False).indices.values()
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
    """Momentos, claves formateadas y fechas esperadas para un año ISO.

    La malla usa la hora local de reloj, sin zona horaria: incluye tanto los
    instantes que no existen al adelantar el reloj en primavera como las horas
    repetidas al atrasarlo en otoño. El heatmap promedia después las filas que
    comparten el mismo timestamp local.
    """
    start, end = iso_year_bounds(year)
    moments = expected_timestamps(start, end)
    keys = moments.strftime(TS_FORMAT).tolist()
    days = set(pd.date_range(start, end, freq="D", inclusive="left").date)
    return moments, keys, set(keys), days


def update_temporal_columns(
    df: pd.DataFrame, positions: list[int] | np.ndarray, moments: pd.DatetimeIndex,
) -> None:
    """Actualiza date/weekday/iso_week/iso_year/hora/minutos para las filas dadas."""
    if len(positions) == 0:
        return
    iso = moments.isocalendar()
    updates = {
        DATE_COL: moments.strftime("%Y-%m-%d"),
        "weekday": iso["day"],
        "iso_week": iso["week"],
        "iso_year": iso["year"],
        "hora": moments.hour,
        "minutos": moments.minute,
    }
    for column, values in updates.items():
        if column in df.columns:
            df.iloc[positions, df.columns.get_loc(column)] = [
                str(int(value)) if column != DATE_COL else str(value)
                for value in values
            ]


def fix_timestamps(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int, pd.Series]:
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

        # Búsqueda vectorizada del válido anterior y posterior de cada hueco.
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

    # Normaliza también los timestamps válidos al formato estándar.
    normalized = parsed.dt.strftime(TS_FORMAT)
    values[~invalid] = normalized[~invalid].to_numpy(dtype=object)
    df[TIME_COL] = values

    if fixed_parts:
        fixed_positions = np.concatenate(fixed_parts)
        fixed_ns = np.concatenate(moment_parts)
        update_temporal_columns(df, fixed_positions, pd.DatetimeIndex(fixed_ns))
        parsed.iloc[fixed_positions] = pd.DatetimeIndex(fixed_ns)

    # Normaliza la columna date a partir del timestamp (solo filas válidas).
    valid_mask = parsed.notna().to_numpy()
    if DATE_COL in df.columns and valid_mask.any():
        dates = parsed.dt.strftime("%Y-%m-%d")
        date_values = df[DATE_COL].to_numpy(dtype=object).copy()
        date_values[valid_mask] = dates.to_numpy(dtype=object)[valid_mask]
        df[DATE_COL] = date_values

    # Siempre existe la columna imp: 0 en filas reales, 1 en reparadas.
    if FLAG_COL in df.columns:
        imp = (
            pd.to_numeric(df[FLAG_COL], errors="coerce")
            .fillna(0)
            .to_numpy(dtype="int8")
        )
    else:
        imp = np.zeros(len(df), dtype="int8")
    imp[fixed] = 1
    df[FLAG_COL] = imp
    return df, int(fixed.sum()), int(unresolved), parsed


def complete_timestamps(
    df: pd.DataFrame,
    min_present_days_pct: float = MIN_PRESENT_DAYS_PCT,
) -> tuple[pd.DataFrame, int, list[dict]]:
    """Añade las filas que falten en 2024 y en otros años ISO con >= umbral % de días."""
    if df.empty or TIME_COL not in df.columns:
        return df, 0, []

    parsed = parse_timestamps(df[TIME_COL])
    value_cols = [column for column in VALUE_COLUMNS if column in df.columns]
    columns = list(df.columns)

    existing_imp_counts: dict[int, int] = {}
    if FLAG_COL in df.columns:
        imp_flags = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy() != 0
        valid_imp = parsed.notna().to_numpy() & imp_flags
        if valid_imp.any():
            imp_years = parsed[valid_imp].dt.isocalendar()["year"].value_counts()
            existing_imp_counts = {
                int(year): int(count) for year, count in imp_years.items()
            }

    grids: dict[int, tuple[pd.DatetimeIndex, list[str], set[str], set[date]]] = {}
    coverage: dict[int, dict] = {}

    def get_grid(year: int) -> tuple[pd.DatetimeIndex, list[str], set[str], set[date]]:
        if year not in grids:
            grids[year] = year_grid(year)
        return grids[year]

    def get_coverage(year: int) -> dict:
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

    added_rows: list[dict] = []

    for positions in group_positions(df):
        group_parsed = parsed.iloc[positions].dropna()
        group_iso = group_parsed.dt.isocalendar() if len(group_parsed) else None
        group_years = (
            {int(year) for year in group_iso["year"].unique()}
            if group_iso is not None
            else set()
        )
        group_year_values = (
            group_iso["year"].to_numpy(dtype=np.int64)
            if group_iso is not None
            else np.empty(0, dtype=np.int64)
        )
        template = df.iloc[positions[0]].to_dict()

        for year in sorted(group_years | {ISO_YEAR}):
            moments, expected_keys, expected_keys_set, expected_days = get_grid(year)
            info = get_coverage(year)

            if len(group_parsed):
                year_ts = group_parsed.iloc[group_year_values == year]
                present_days = set(year_ts.dt.date) & expected_days
                present_keys = set(year_ts.dt.strftime(TS_FORMAT)) & expected_keys_set
            else:
                present_days = set()
                present_keys = set()

            info["present_days"].update(present_days)
            info["present_keys"].update(present_keys)

            should_fill = (year == ISO_YEAR) or (
                len(present_days) * 100.0 >= min_present_days_pct * len(expected_days)
            )

            if not should_fill:
                info["complete"] = info["complete"] and (
                    len(present_keys) == len(expected_keys_set)
                )
                continue

            missing = [
                moment
                for moment, stamp in zip(moments, expected_keys)
                if stamp not in present_keys
            ]
            if not missing:
                continue

            for moment in missing:
                row = dict(template)
                row[TIME_COL] = moment.strftime(TS_FORMAT)
                for column in value_cols:
                    row[column] = ""
                if FLAG_COL in row:
                    row[FLAG_COL] = "1"

                iso = moment.isocalendar()
                if DATE_COL in row:
                    row[DATE_COL] = moment.strftime("%Y-%m-%d")
                if "weekday" in row:
                    row["weekday"] = str(int(iso.weekday))
                if "iso_week" in row:
                    row["iso_week"] = str(int(iso.week))
                if "iso_year" in row:
                    row["iso_year"] = str(int(iso.year))
                if "hora" in row:
                    row["hora"] = str(int(moment.hour))
                if "minutos" in row:
                    row["minutos"] = str(int(moment.minute))
                added_rows.append(row)

            info["added_rows"] += len(missing)

    coverage_rows: list[dict] = []
    for year in sorted(coverage):
        info = coverage[year]
        expected_days_count = info["expected_days"]
        present_days_count = len(info["present_days"])
        present_days_pct = round((present_days_count / expected_days_count) * 100.0, 2)
        missing_days_count = expected_days_count - present_days_count
        missing_days_pct = round((missing_days_count / expected_days_count) * 100.0, 2)
        added_count = info["added_rows"]
        coverage_rows.append(
            {
                "iso_year": year,
                "complete": 1 if info["complete"] else 0,
                "expected_days": expected_days_count,
                "present_days": present_days_count,
                "present_days_pct": present_days_pct,
                "missing_days": missing_days_count,
                "missing_days_pct": missing_days_pct,
                "expected_rows": info["expected_rows"],
                "present_rows": len(info["present_keys"]),
                "added_rows": added_count,
                "imputed_rows": existing_imp_counts.get(year, 0) + added_count,
            }
        )

    if not added_rows:
        return df, 0, coverage_rows
    return (
        pd.concat([df, pd.DataFrame(added_rows, columns=columns)], ignore_index=True),
        len(added_rows),
        coverage_rows,
    )


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Escribe el CSV con pandas."""
    df.to_csv(path, index=False, lineterminator="\n")


def process_file(
    csv_path: Path,
    min_present_days_pct: float = MIN_PRESENT_DAYS_PCT,
) -> tuple[bool, str, int, int, int, list[dict]]:
    """Repara y completa un CSV sobrescribiéndolo."""
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed_df, fixed, unresolved, _ = fix_timestamps(df)
        fixed_df, added, coverage = complete_timestamps(
            fixed_df, min_present_days_pct
        )

        sort_columns = ["_sort_ts"]
        if ID_COL in fixed_df.columns:
            sort_columns.insert(0, ID_COL)
        fixed_df["_sort_ts"] = parse_timestamps(fixed_df[TIME_COL])
        fixed_df = (
            fixed_df.sort_values(
                sort_columns, kind="mergesort", na_position="last", ignore_index=True
            )
            .drop(columns="_sort_ts")
        )

        write_csv(fixed_df, temp_path)
        temp_path.replace(csv_path)

        complete_years = [str(row["iso_year"]) for row in coverage if row["complete"]]
        years_text = ", ".join(complete_years) if complete_years else "ninguno"
        detail = (
            f"{len(fixed_df):,} filas, {fixed:,} reparados, {added:,} nuevos, "
            f"años completos: {years_text}"
        )
        if unresolved:
            detail += f", {unresolved:,} sin vecinos"
        return True, f"OK ({detail})", fixed, unresolved, added, coverage
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return False, f"ERROR: {exc}", 0, 0, 0, []


def _worker(
    args: tuple[Path, float],
) -> tuple[bool, str, int, int, int, list[dict]]:
    csv_path, min_present_days_pct = args
    return process_file(csv_path, min_present_days_pct)


def default_report_path(target: Path) -> Path:
    """Ruta por defecto del CSV resumen de años ISO."""
    name = target.stem if target.is_file() else target.name
    return target.parent / f"{name}{REPORT_SUFFIX}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Repara timestamps, completa el año ISO 2024 y otros años ISO "
            "con al menos un porcentaje mínimo de días presentes"
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_PATH,
        help=f"CSV o directorio a procesar. Por defecto: {DEFAULT_PATH}",
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=8,
        help="Número de procesos en paralelo (por defecto: 8)",
    )
    parser.add_argument(
        "--limit-files", type=int, default=None,
        help="Procesar solo los primeros N archivos. Para pruebas",
    )
    parser.add_argument(
        "--min-days-pct", type=float, default=MIN_PRESENT_DAYS_PCT,
        help=(
            "Porcentaje mínimo (>=) de días presentes para completar "
            f"otros años ISO además de {ISO_YEAR} (por defecto: {MIN_PRESENT_DAYS_PCT:g})"
        ),
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help=(
            "CSV donde guardar el resumen de años ISO completos por archivo "
            f"(por defecto: <nombre>{REPORT_SUFFIX} junto a la entrada)"
        ),
    )
    parser.add_argument(
        "--no-report", action="store_true",
        help="No generar el CSV resumen de años ISO",
    )
    args = parser.parse_args()

    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
        return 1
    if not (0.0 <= args.min_days_pct <= 100.0):
        print("Error: --min-days-pct debe estar entre 0 y 100.")
        return 1
    if args.report is not None and args.no_report:
        print("Error: --report y --no-report son incompatibles.")
        return 1

    target = args.path.expanduser()
    if not target.exists():
        print(f"Error: la ruta '{target}' no existe.")
        return 1

    files = find_csv_files(target)
    if args.limit_files is not None:
        files = files[: args.limit_files]
    if not files:
        print(f"No se encontraron archivos .csv en '{target}'.")
        return 0

    input_root = target.parent if target.is_file() else target
    print(
        f"Archivos a procesar: {len(files):,}. Destino: en sitio. "
        f"Año fijo: {ISO_YEAR}; otros años si tienen >= {args.min_days_pct:g}% de días.",
        flush=True,
    )
    done = errors = total_fixed = total_unresolved = total_added = 0
    report_rows: list[dict] = []

    def record(
        index: int,
        path: Path,
        result: tuple[bool, str, int, int, int, list[dict]],
    ) -> None:
        nonlocal done, errors, total_fixed, total_unresolved, total_added
        ok, msg, fixed, unresolved, added, coverage = result
        print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
        done += ok
        errors += not ok
        total_fixed += fixed
        total_unresolved += unresolved
        total_added += added
        if ok:
            rel_name = str(path.relative_to(input_root))
            for row in coverage:
                report_rows.append({"file": rel_name, **row})

    if args.workers > 1 and len(files) > 1:
        tasks = [(path, args.min_days_pct) for path in files]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(_worker, tasks)
            for index, (path, result) in enumerate(zip(files, results), 1):
                record(index, path, result)
    else:
        for index, path in enumerate(files, 1):
            record(index, path, process_file(path, args.min_days_pct))

    print(
        f"\nFinalizado: {done:,} procesados, {errors:,} errores. "
        f"Reparados: {total_fixed:,}. Nuevos: {total_added:,}. "
        f"Sin vecinos: {total_unresolved:,}."
    )

    complete_counts: dict[int, int] = {}
    for row in report_rows:
        if row["complete"]:
            year = int(row["iso_year"])
            complete_counts[year] = complete_counts.get(year, 0) + 1
    if complete_counts:
        summary = ", ".join(
            f"{year} ({count:,} {'archivo' if count == 1 else 'archivos'})"
            for year, count in sorted(complete_counts.items())
        )
        print(f"Años ISO completos: {summary}.")

    if not args.no_report and report_rows:
        report_path = (
            args.report.expanduser()
            if args.report is not None
            else default_report_path(target)
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_df = pd.DataFrame(report_rows, columns=REPORT_COLUMNS)
        temp_report = report_path.with_suffix(report_path.suffix + ".tmp")
        try:
            write_csv(report_df, temp_report)
            temp_report.replace(report_path)
            print(f"Informe de años ISO: {report_path}")
        except Exception as exc:
            temp_report.unlink(missing_ok=True)
            print(f"Error al escribir el informe '{report_path}': {exc}", file=sys.stderr)
            return 1

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
