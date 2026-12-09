"""Repara timestamps inválidos y completa años ISO con malla de 30 minutos."""

# Ejemplo:
#   python3 fix_timestamps.py ../LLC/ordered_files -w 8 --limit-files 2
#   # ruta               : CSV o carpeta a procesar (por defecto: ../LLC/ordered_files)
#   # -w 8               : procesos en paralelo (por defecto: 8)
#   # --limit-files 2    : solo los primeros 2 archivos, para pruebas
#   # --min-days-pct     : % mínimo de días presentes (>= umbral) para completar años ISO (defecto: 75)
#   # --report RUTA      : CSV resumen de años ISO completos por archivo
#   # --no-report        : no generar el CSV resumen
#   # Siempre sobrescribe el archivo de entrada.
#
# Repara los timestamps no válidos por interpolación con sus vecinos y añade
# las filas que falten con paso de 30 minutos en cualquier año ISO presente
# en el archivo que tenga al menos un 75% de los días (o en todos los años
# presentes si --min-days-pct 0). Las filas nuevas quedan con imp=1 y los
# valores vacíos, para que apply_locf.py los complete después. También
# actualiza weekday, iso_week, iso_year, hora y minutos si existen, y genera
# un CSV resumen con los años ISO completos de cada archivo.

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from apply_locf import (
    FLAG_COL,
    ID_COL,
    STEP_MINUTES,
    TIME_COL,
    TS_FORMAT,
    find_csv_files,
    group_positions,
    parse_timestamps,
    value_columns,
    write_csv,
)


DEFAULT_PATH = Path(__file__).resolve().parent.parent / "LLC" / "ordered_files"
STEP = pd.Timedelta(minutes=STEP_MINUTES)
ISO_YEAR = None  # sin año forzado; se completan los que cumplan el umbral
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


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Límites [inicio, fin) del año ISO."""
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Momentos cada 30 min en [start, end)."""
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
    """Ruta por defecto del CSV resumen de años ISO."""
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


def fix_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Repara timestamps inválidos y devuelve (df, reparados, sin reparar)."""
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")

    parsed = parse_timestamps(df[TIME_COL])
    invalid = parsed.isna().to_numpy()
    times = parsed.to_numpy(dtype="datetime64[ns]")
    values = df[TIME_COL].to_numpy(dtype=object).copy()
    fixed = np.zeros(len(df), dtype=bool)
    unresolved = 0
    fixed_positions: list[int] = []
    fixed_moments: list[pd.Timestamp] = []

    for positions in group_positions(df):
        missing = positions[invalid[positions]]
        if missing.size == 0:
            continue
        valid = positions[~invalid[positions]]
        if valid.size == 0:
            unresolved += missing.size
            continue

        for row in missing:
            before = valid[valid < row]
            after = valid[valid > row]
            if before.size and after.size:
                start = pd.Timestamp(times[before[-1]])
                end = pd.Timestamp(times[after[0]])
                if end > start:
                    fraction = (row - before[-1]) / (after[0] - before[-1])
                    new_time = start + (end - start) * fraction
                else:
                    new_time = start + STEP * (row - before[-1])
            elif before.size:
                new_time = pd.Timestamp(times[before[-1]]) + STEP * (row - before[-1])
            else:
                new_time = pd.Timestamp(times[after[0]]) - STEP * (after[0] - row)

            values[row] = new_time.strftime(TS_FORMAT)
            fixed[row] = True
            fixed_positions.append(int(row))
            fixed_moments.append(new_time)

    # Normaliza también los timestamps válidos al formato estándar.
    normalized = parsed.dt.strftime(TS_FORMAT)
    values[~invalid] = normalized[~invalid].to_numpy(dtype=object)
    df[TIME_COL] = values
    update_temporal_columns(df, fixed_positions, pd.DatetimeIndex(fixed_moments))

    imp = (
        pd.to_numeric(df[FLAG_COL], errors="coerce")
        .fillna(0)
        .to_numpy(dtype="int8")
        if FLAG_COL in df.columns
        else np.zeros(len(df), dtype="int8")
    )
    imp[fixed] = 1
    df[FLAG_COL] = imp
    return df, int(fixed.sum()), int(unresolved)


def complete_timestamps(
    df: pd.DataFrame,
    min_present_days_pct: float = MIN_PRESENT_DAYS_PCT,
) -> tuple[pd.DataFrame, int, list[dict]]:
    """Añade las filas que falten en años ISO con >= umbral % de días presentes."""
    if df.empty or TIME_COL not in df.columns:
        return df, 0, []

    parsed = parse_timestamps(df[TIME_COL])
    cols = value_columns(df)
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

        forced = {ISO_YEAR} if ISO_YEAR is not None else set()
        for year in sorted(group_years | forced):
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
                for column in cols:
                    row[column] = ""
                if FLAG_COL in row:
                    row[FLAG_COL] = "1"

                iso = moment.isocalendar()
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


def process_file(
    csv_path: Path,
    min_present_days_pct: float = MIN_PRESENT_DAYS_PCT,
) -> tuple[bool, str, int, int, int, list[dict]]:
    """Repara y completa un CSV sobrescribiéndolo."""
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed_df, fixed, unresolved = fix_timestamps(df)
        fixed_df, added, coverage = complete_timestamps(fixed_df, min_present_days_pct)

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
            detail += f", {unresolved:,} sin reparar"
        return True, detail, fixed, added, unresolved, coverage
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        return False, f"ERROR: {exc}", 0, 0, 0, []


def process_job(
    job: tuple[Path, float],
) -> tuple[bool, str, int, int, int, list[dict], str]:
    """Ejecuta process_file y añade el nombre del archivo al resultado."""
    csv_path, min_present_days_pct = job
    ok, detail, fixed, added, unresolved, coverage = process_file(
        csv_path, min_present_days_pct
    )
    return ok, detail, fixed, added, unresolved, coverage, csv_path.name


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Repara timestamps y completa años ISO con al menos un porcentaje "
            "mínimo de días presentes"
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
        "-w",
        "--workers",
        type=int,
        default=8,
        help="Número de procesos en paralelo (por defecto: 8)",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Procesar solo los primeros N archivos. Para pruebas",
    )
    parser.add_argument(
        "--min-days-pct",
        type=float,
        default=MIN_PRESENT_DAYS_PCT,
        help=(
            "Porcentaje mínimo (>=) de días presentes para completar años ISO "
            f"(por defecto: {MIN_PRESENT_DAYS_PCT:g})"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "CSV donde guardar el resumen de años ISO completos por archivo "
            f"(por defecto: <nombre>{REPORT_SUFFIX} junto a la entrada)"
        ),
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="No generar el CSV resumen de años ISO",
    )
    args = parser.parse_args()

    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
        return 1
    if not (0 <= args.min_days_pct <= 100):
        print("Error: --min-days-pct debe estar entre 0 y 100.")
        return 1
    if args.report is not None and args.no_report:
        print("Error: --report y --no-report son incompatibles.")
        return 1

    target = args.path.expanduser()
    if not target.exists():
        print(f"Error: no existe {target}")
        return 1

    csv_files = find_csv_files(target)
    if args.limit_files is not None:
        csv_files = csv_files[: args.limit_files]
    if not csv_files:
        print(f"No se encontraron CSV en {target}")
        return 1

    print(
        f"Archivos a procesar: {len(csv_files)}. Destino: en sitio. "
        f"Años ISO si tienen >= {args.min_days_pct:g}% de días.",
        flush=True,
    )
    jobs = [(csv_path, args.min_days_pct) for csv_path in csv_files]
    if args.workers == 1 or len(jobs) == 1:
        results = (process_job(job) for job in jobs)
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        results = executor.map(process_job, jobs, chunksize=1)

    ok = errors = fixed = added = unresolved = 0
    report_rows: list[dict] = []
    complete_counts: dict[int, int] = {}
    try:
        for index, (
            success,
            detail,
            file_fixed,
            file_added,
            file_unresolved,
            coverage,
            name,
        ) in enumerate(results, start=1):
            print(f"[{index}/{len(csv_files)}] {name} ... {'OK' if success else ''} ({detail})", flush=True)
            if success:
                ok += 1
                fixed += file_fixed
                added += file_added
                unresolved += file_unresolved
                rel_name = (
                    str((target / name).relative_to(target.parent))
                    if target.is_dir()
                    else name
                )
                for row in coverage:
                    report_rows.append({"file": rel_name, **row})
                    if row["complete"]:
                        year = int(row["iso_year"])
                        complete_counts[year] = complete_counts.get(year, 0) + 1
            else:
                errors += 1
    finally:
        if isinstance(results, map):
            results.close()
        if "executor" in locals():
            executor.shutdown(wait=True, cancel_futures=False)

    if complete_counts:
        years_summary = ", ".join(
            f"{year} ({count:,} archivo{'s' if count != 1 else ''})"
            for year, count in sorted(complete_counts.items())
        )
    else:
        years_summary = "ninguno"

    print(
        f"\nFinalizado: {ok:,} procesados, {errors:,} errores. "
        f"Reparados: {fixed:,}. Nuevos: {added:,}. Sin reparar: {unresolved:,}.",
        flush=True,
    )
    print(f"Años ISO completos: {years_summary}.", flush=True)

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

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
