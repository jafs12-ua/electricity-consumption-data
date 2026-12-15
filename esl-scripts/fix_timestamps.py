"""Repara timestamps y completa años ISO con malla de 15 minutos."""

# Ejemplo:
#   python3 fix_timestamps.py ../Eslovaquia-dataset/csv_output -w 8 --limit-files 2
#   # ruta               : CSV o carpeta a procesar (por defecto: ../Eslovaquia-dataset/csv_output)
#   # -w 8               : procesos en paralelo (por defecto: 8)
#   # --limit-files 2    : solo los primeros 2 archivos, para pruebas
#   # --min-days-pct     : % mínimo de días presentes (>= umbral) para completar años ISO (defecto: 75)
#   # Siempre sobrescribe cada archivo de entrada, uno a uno, sin fusionarlos.
#
# Repara los timestamps no válidos por interpolación con sus vecinos y añade
# las filas que falten con paso de 15 minutos (4 timestamps por hora, 96 por
# día) en cualquier año ISO presente en el archivo que tenga al menos un 75%
# de los días (o en todos los años presentes si --min-days-pct 0). Para saber
# si faltan timestamps se calcula la malla completa del año ISO (nº de días
# del año ISO * 96 intervalos). Las filas nuevas quedan con los valores de
# intervalo vacíos y con imp=1. Crea la columna imp si no existe (0 en filas
# reales, 1 en reparadas/añadidas) y actualiza weekday, iso_week, iso_year,
# hora y minutos cuando existen. apply_locf.py completa consumption_kwh después.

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
    natural_sort_key,
    parse_timestamps,
    value_columns,
    write_csv,
)


DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "Eslovaquia-dataset" / "csv_output"
)
STEP = pd.Timedelta(minutes=STEP_MINUTES)
ISO_YEAR = None  # sin año forzado; se completan los que cumplan el umbral
MIN_PRESENT_DAYS_PCT = 75.0

# Columnas de totales diarios: se dejan vacías en filas sintéticas (no se imputan).
DAILY_SUM_COLUMNS = (
    "lowConsumptionSum_kwh",
    "highConsumptionSum_kwh",
    "maxConsumption_kw",
    "laggingReactivePowerSum_kvarh",
    "leadingReactivePowerSum_kvarh",
)


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Límites [inicio, fin) del año ISO."""
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Momentos cada 15 min en [start, end): 4 por hora, 96 por día."""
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


def update_temporal_columns(
    df: pd.DataFrame, positions: list[int] | np.ndarray, moments: pd.DatetimeIndex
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


def fix_timestamps(
    df: pd.DataFrame,
    parsed: pd.Series | None = None,
    groups: list[np.ndarray] | None = None,
) -> tuple[pd.DataFrame, int, int, pd.Series]:
    """Repara timestamps inválidos y devuelve (df, reparados, sin reparar, parsed)."""
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")

    if parsed is None:
        parsed = parse_timestamps(df[TIME_COL])
    invalid = parsed.isna().to_numpy()
    times = parsed.to_numpy(dtype="datetime64[ns]")
    values = df[TIME_COL].to_numpy(dtype=object).copy()
    fixed = np.zeros(len(df), dtype=bool)
    unresolved = 0
    fixed_parts: list[np.ndarray] = []
    moment_parts: list[np.ndarray] = []
    step_ns = STEP.value

    if groups is None:
        groups = group_positions(df)

    for positions in groups:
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
    parsed: pd.Series | None = None,
    groups: list[np.ndarray] | None = None,
) -> tuple[pd.DataFrame, int, list[dict]]:
    """Añade las filas que falten en años ISO con >= umbral % de días presentes."""
    if df.empty or TIME_COL not in df.columns:
        return df, 0, []

    if parsed is None:
        parsed = parse_timestamps(df[TIME_COL])
    if groups is None:
        groups = group_positions(df)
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

    for positions in groups:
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
                for column in DAILY_SUM_COLUMNS:
                    if column in row:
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
        groups = group_positions(df)
        fixed_df, fixed, unresolved, parsed = fix_timestamps(df, groups=groups)
        fixed_df, added, coverage = complete_timestamps(
            fixed_df, min_present_days_pct, parsed=parsed, groups=groups
        )

        sort_columns = ["_sort_ts"]
        if ID_COL in fixed_df.columns:
            sort_columns.insert(0, ID_COL)
        fixed_df["_sort_ts"] = pd.to_datetime(
            fixed_df[TIME_COL], format=TS_FORMAT, errors="coerce"
        )
        fixed_df = fixed_df.sort_values(sort_columns, kind="mergesort").drop(
            columns=["_sort_ts"]
        )
        write_csv(fixed_df, temp_path)
        temp_path.replace(csv_path)

        detail = f"{len(fixed_df):,} filas, {fixed:,} reparados, {added:,} nuevos"
        if unresolved:
            detail += f", {unresolved:,} sin vecinos"
        return True, f"OK ({detail})", fixed, unresolved, added, coverage
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return False, f"ERROR: {exc}", 0, 0, 0, []


def _worker(args: tuple[Path, float]) -> tuple[bool, str, int, int, int, list[dict]]:
    csv_path, min_present_days_pct = args
    return process_file(csv_path, min_present_days_pct)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PATH),
        help=f"CSV o directorio a procesar. Por defecto: {DEFAULT_PATH}",
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=8, help="Procesos en paralelo (defecto: 8)"
    )
    parser.add_argument(
        "--limit-files", type=int, default=None,
        help="Procesar solo los primeros N archivos. Para pruebas",
    )
    parser.add_argument(
        "--min-days-pct",
        type=float,
        default=MIN_PRESENT_DAYS_PCT,
        help=(
            "Porcentaje mínimo de días presentes (>= umbral) para completar un "
            "año ISO distinto de 2024 (defecto: 75)"
        ),
    )
    args = parser.parse_args()

    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if not (0.0 <= args.min_days_pct <= 100.0):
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

    print(
        f"Archivos a procesar: {len(files):,}. Destino: en sitio. "
        f"min_days_pct={args.min_days_pct:g}%",
        flush=True,
    )
    done = errors = total_fixed = total_unresolved = total_added = 0
    coverage_by_year: dict[int, dict] = {}
    jobs = [(path, args.min_days_pct) for path in files]

    def consume(
        index: int, path: Path, result: tuple[bool, str, int, int, int, list[dict]]
    ) -> None:
        nonlocal done, errors, total_fixed, total_unresolved, total_added
        ok, msg, fixed, unresolved, added, coverage = result
        print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
        done += ok
        errors += not ok
        total_fixed += fixed
        total_unresolved += unresolved
        total_added += added
        for row in coverage:
            year = int(row["iso_year"])
            acc = coverage_by_year.setdefault(
                year,
                {
                    "complete": True,
                    "expected_days": row["expected_days"],
                    "present_days": 0,
                    "missing_days": 0,
                    "expected_rows": row["expected_rows"],
                    "present_rows": 0,
                    "added_rows": 0,
                    "imputed_rows": 0,
                },
            )
            acc["complete"] = acc["complete"] and bool(row["complete"])
            acc["present_days"] += row["present_days"]
            acc["missing_days"] += row["missing_days"]
            acc["present_rows"] += row["present_rows"]
            acc["added_rows"] += row["added_rows"]
            acc["imputed_rows"] += row["imputed_rows"]

    if args.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, (path, result) in enumerate(zip(files, executor.map(_worker, jobs)), 1):
                consume(index, path, result)
    else:
        for index, (path, job) in enumerate(zip(files, jobs), 1):
            consume(index, path, _worker(job))

    print(
        f"\nFinalizado: {done:,} procesados, {errors:,} errores. "
        f"Reparados: {total_fixed:,}. Nuevos: {total_added:,}. "
        f"Sin vecinos: {total_unresolved:,}."
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
