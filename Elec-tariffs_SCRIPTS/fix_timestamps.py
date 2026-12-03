"""Repara timestamps inválidos y completa el año ISO 2024 con malla de 30 minutos."""

# Ejemplo:
#   python3 fix_timestamps.py ../Elec-tariffs.ie/ordered_files -w 8 --limit-files 2
#   # ruta            : CSV o carpeta a procesar (por defecto: ../Elec-tariffs.ie/ordered_files)
#   # -w 8            : procesos en paralelo (por defecto: 8)
#   # --limit-files 2 : solo los primeros 2 archivos, para pruebas
#   # Siempre sobrescribe el archivo de entrada.
#
# Repara los timestamps no válidos por interpolación con sus vecinos y añade
# todas las filas que falten en el año ISO 2024 (del 01-01-2024 al 29-12-2024),
# con paso de 30 minutos. Las filas nuevas quedan con imp=1 y los valores
# vacíos, para que apply_locf.py los complete después. También actualiza
# weekday, iso_week, iso_year, hora y minutos si existen.

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from apply_locf import (
    FLAG_COL,
    ID_COL,
    READ_TYPE_COL,
    STEP_MINUTES,
    TIME_COL,
    TS_FORMAT,
    find_csv_files,
    group_positions,
    parse_timestamps,
    value_columns,
    write_csv,
)


DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "Elec-tariffs.ie" / "ordered_files"
)
STEP = pd.Timedelta(minutes=STEP_MINUTES)
ISO_YEAR = 2024


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Límites [inicio, fin) del año ISO."""
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Momentos cada 30 min en [start, end)."""
    return pd.date_range(start, end, freq=STEP, inclusive="left")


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

    # Normaliza también los timestamps válidos (guiones y año de 4 dígitos).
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


def complete_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Añade las filas que falten en el año ISO 2024."""
    if df.empty or TIME_COL not in df.columns:
        return df, 0

    parsed = parse_timestamps(df[TIME_COL])
    value_cols = value_columns(df)
    columns = list(df.columns)
    expected = expected_timestamps(*iso_year_bounds(ISO_YEAR))
    expected_keys = expected.strftime(TS_FORMAT)
    added_rows: list[dict] = []

    for positions in group_positions(df):
        have = set(parsed.iloc[positions].dropna().dt.strftime(TS_FORMAT))
        missing = [
            moment
            for moment, stamp in zip(expected, expected_keys)
            if stamp not in have
        ]
        if not missing:
            continue

        template = df.iloc[positions[0]].to_dict()
        for moment in missing:
            row = dict(template)
            row[TIME_COL] = moment.strftime(TS_FORMAT)
            for column in value_cols:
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

    if not added_rows:
        return df, 0
    return pd.concat(
        [df, pd.DataFrame(added_rows, columns=columns)], ignore_index=True
    ), len(added_rows)


def process_file(csv_path: Path) -> tuple[bool, str, int, int, int]:
    """Repara y completa un CSV sobrescribiéndolo."""
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed_df, fixed, unresolved = fix_timestamps(df)
        fixed_df, added = complete_timestamps(fixed_df)

        sort_columns = ["_sort_ts"]
        if ID_COL in fixed_df.columns:
            sort_columns.insert(0, ID_COL)
        if READ_TYPE_COL in fixed_df.columns:
            sort_columns.append(READ_TYPE_COL)
        fixed_df["_sort_ts"] = parse_timestamps(fixed_df[TIME_COL])
        fixed_df = (
            fixed_df.sort_values(
                sort_columns, kind="mergesort", na_position="last", ignore_index=True
            )
            .drop(columns="_sort_ts")
        )

        write_csv(fixed_df, temp_path)
        temp_path.replace(csv_path)

        detail = f"{len(fixed_df):,} filas, {fixed:,} reparados, {added:,} nuevos"
        if unresolved:
            detail += f", {unresolved:,} sin vecinos"
        return True, f"OK ({detail})", fixed, unresolved, added
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return False, f"ERROR: {exc}", 0, 0, 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repara timestamps y completa el año ISO 2024"
    )
    parser.add_argument(
        "path", nargs="?", type=Path, default=DEFAULT_PATH,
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
    args = parser.parse_args()

    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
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

    print(f"Archivos a procesar: {len(files):,}. Destino: en sitio", flush=True)
    done = errors = total_fixed = total_unresolved = total_added = 0

    from concurrent.futures import ProcessPoolExecutor

    if args.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(process_file, files)
            for index, (path, (ok, msg, fixed, unresolved, added)) in enumerate(
                zip(files, results), 1
            ):
                print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
                done += ok
                errors += not ok
                total_fixed += fixed
                total_unresolved += unresolved
                total_added += added
    else:
        for index, path in enumerate(files, 1):
            ok, msg, fixed, unresolved, added = process_file(path)
            print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
            done += ok
            errors += not ok
            total_fixed += fixed
            total_unresolved += unresolved
            total_added += added

    print(
        f"\nFinalizado: {done:,} procesados, {errors:,} errores. "
        f"Reparados: {total_fixed:,}. Nuevos: {total_added:,}. "
        f"Sin vecinos: {total_unresolved:,}."
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
