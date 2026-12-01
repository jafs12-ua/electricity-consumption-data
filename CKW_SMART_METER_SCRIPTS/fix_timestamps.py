"""Repara timestamps y completa los años ISO 2021 y 2022."""

# Ejemplo:
#   python3 fix_timestamps.py ordered_files -w 8
#   # ordered_files : CSV o carpeta a procesar (por defecto: ordered_files)
#   # -w 8          : procesos en paralelo (por defecto: 8)
#   # Siempre sobrescribe el archivo y completa los años ISO 2021 y 2022.

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from apply_locf import group_positions, natural_sort_key, write_csv


TIMESTAMP_COL = "timestamp"
VALUE_COL = "value_kwh"
FLAG_COL = "imp"
STEP_MINUTES = 15
YEARS = (2021, 2022)
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def fix_timestamps(df: pd.DataFrame):
    """Repara timestamps inválidos y devuelve (df, reparados, sin reparar)."""
    if TIMESTAMP_COL not in df.columns:
        raise ValueError("Falta la columna 'timestamp'")

    parsed = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    invalid = parsed.isna().to_numpy()
    times = parsed.to_numpy(dtype="datetime64[ns]")
    step = pd.Timedelta(minutes=STEP_MINUTES)
    values = df[TIMESTAMP_COL].to_numpy(dtype=object).copy()
    fixed = np.zeros(len(df), dtype=bool)

    for positions in group_positions(df):
        missing = positions[invalid[positions]]
        if missing.size == 0:
            continue
        valid = positions[~invalid[positions]]
        if valid.size == 0:
            continue

        for row in missing:
            before = valid[valid < row]
            after = valid[valid > row]
            if before.size and after.size:
                start, end = pd.Timestamp(times[before[-1]]), pd.Timestamp(times[after[0]])
                if end > start:
                    fraction = (row - before[-1]) / (after[0] - before[-1])
                    new_time = start + (end - start) * fraction
                else:
                    new_time = start + step * (row - before[-1])
            elif before.size:
                new_time = pd.Timestamp(times[before[-1]]) + step * (row - before[-1])
            else:
                new_time = pd.Timestamp(times[after[0]]) - step * (after[0] - row)

            values[row] = new_time.strftime(TS_FORMAT)
            fixed[row] = True

    if FLAG_COL in df.columns:
        imp = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy(dtype="int8").copy()
    else:
        imp = np.zeros(len(df), dtype="int8")
    imp[fixed] = 1

    df[TIMESTAMP_COL] = values
    df[FLAG_COL] = imp
    return df, int(fixed.sum()), int((invalid & ~fixed).sum())


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Límites [inicio, fin) del año ISO."""
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Timestamps cada 15 min en [start, end): 96 por día."""
    grid = pd.date_range(
        start, end, freq=pd.Timedelta(minutes=STEP_MINUTES), inclusive="left"
    )
    return grid.strftime(TS_FORMAT).tolist()


def complete_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Añade las filas que falten en los años ISO 2021 y 2022."""
    if df.empty or TIMESTAMP_COL not in df.columns:
        return df, 0

    parsed = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    cache = {
        year: Counter(expected_timestamps(*iso_year_bounds(year)))
        for year in YEARS
    }
    expected = Counter()
    for stamps in cache.values():
        expected.update(stamps)

    added_rows: list[dict] = []
    columns = list(df.columns)

    for positions in group_positions(df):
        have = Counter(parsed.loc[positions].dropna().dt.strftime(TS_FORMAT))
        missing = [
            stamp
            for stamp, count in expected.items()
            for _ in range(count - have.get(stamp, 0))
        ]
        if not missing:
            continue

        template = df.loc[positions[0]].to_dict()
        for stamp in missing:
            row = dict(template)
            row[TIMESTAMP_COL] = stamp
            if VALUE_COL in row:
                row[VALUE_COL] = ""
            moment = pd.Timestamp(stamp)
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
            if FLAG_COL in row:
                row[FLAG_COL] = "1"
            if "inputed" in row:
                row["inputed"] = "1"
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
        sort_cols = ["id", TIMESTAMP_COL] if "id" in fixed_df.columns else [TIMESTAMP_COL]
        fixed_df = fixed_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", default="ordered_files",
        help="CSV o directorio a procesar. Por defecto: ordered_files",
    )
    parser.add_argument("-w", "--workers", type=int, default=8)
    args = parser.parse_args()

    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1

    target = Path(args.path)
    if not target.exists():
        print(f"Error: la ruta '{target}' no existe.")
        return 1

    if target.is_file():
        files = [target]
    else:
        files = sorted(
            (p for p in target.rglob("*.csv") if not p.name.endswith((".tmp", ".bak"))),
            key=natural_sort_key,
        )
    if not files:
        print(f"No se encontraron archivos .csv en '{target}'.")
        return 0

    print(f"Archivos a procesar: {len(files):,}. Destino: en sitio", flush=True)
    done = errors = total_fixed = total_unresolved = total_added = 0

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
