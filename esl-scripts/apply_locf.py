"""Rellena los huecos de consumption_kwh con la media de vecinos del mismo weekday/hora.

# Ejemplo:
#   python3 apply_locf.py csv_output -o locf_files -w 8 -f
#   # ruta            : CSV o carpeta de entrada (por defecto: csv_output)
#   # -o locf_files   : directorio de salida (por defecto: locf_files junto a la entrada dada)
#   # --in-place      : alternativa a -o para sobrescribir la entrada
#   # -w 8            : procesos en paralelo (por defecto: 8)
#   # --limit-files 2 : solo los primeros 2 archivos, para pruebas
#   # -f              : rehacer salidas existentes
#
# La columna de valor imputada es 'consumption_kwh' (medición de intervalo de 15 min).
# Las demás columnas (reactiva, totales diarios) se dejan intactas.
# La columna 'imp' queda a 1 en las filas donde se imputó consumption_kwh;
# si no existe, se crea. El contador de imputaciones incluye solo las celdas
# vacías rellenadas en esta ejecución; las filas que ya tenían imp=1 se cuentan
# aparte como 'ya imputadas'.
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = Path("csv_output")
DEFAULT_OUTPUT_NAME = "locf_files"

ID_COL = "meterID"
TIME_COL = "timestamp"
VALUE_COLUMNS = ("consumption_kwh",)
FLAG_COL = "imp"

STEP_MINUTES = 15
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def to_float(value: object) -> float:
    """Convierte a float; devuelve nan si el texto no es un número."""
    try:
        if value is None:
            return np.nan
        text = str(value).strip()
        if text == "" or text.lower() == "null":
            return np.nan
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def format_imputed(value: float) -> str:
    """Escribe la media sin ceros sobrantes ni artefactos de coma flotante."""
    return format(value, ".12g")


def same_slot_estimate(
    numbers: np.ndarray,
    real: np.ndarray,
    missing: np.ndarray,
    times_sorted: np.ndarray,
) -> np.ndarray:
    """Rellena cada hueco con la media de los vecinos del mismo weekday y hora.

    Para cada celda vacía busca, dentro de la serie ordenada por tiempo:
      - el valor real anterior más cercano con mismo weekday + hora + minuto
      - el valor real posterior más cercano con mismo weekday + hora + minuto
    Si existen ambos, devuelve la media. Si solo existe uno, usa ese.
    Si no existe ninguno, devuelve NaN (queda sin imputar).
    """
    estimate = np.full(missing.size, np.nan, dtype=float)
    if missing.size == 0 or real.size == 0:
        return estimate

    moments = pd.DatetimeIndex(times_sorted.astype("datetime64[ns]"))
    weekday = moments.isocalendar().day.to_numpy(dtype=np.int64)
    hour = moments.hour.to_numpy(dtype=np.int64)
    minute = moments.minute.to_numpy(dtype=np.int64)

    buckets: dict[tuple[int, int, int], list[int]] = {}
    for position in real:
        key = (int(weekday[position]), int(hour[position]), int(minute[position]))
        buckets.setdefault(key, []).append(int(position))
    table = {key: np.asarray(values, dtype=np.int64) for key, values in buckets.items()}

    for index, position in enumerate(missing):
        pos = int(position)
        key = (int(weekday[pos]), int(hour[pos]), int(minute[pos]))
        candidates = table.get(key)
        if candidates is None:
            continue
        right_idx = int(np.searchsorted(candidates, pos, side="right"))
        left_val = np.nan
        right_val = np.nan
        if right_idx > 0:
            left_val = float(numbers[candidates[right_idx - 1]])
        if right_idx < candidates.size:
            right_val = float(numbers[candidates[right_idx]])
        if np.isfinite(left_val) and np.isfinite(right_val):
            estimate[index] = (left_val + right_val) / 2.0
        elif np.isfinite(left_val):
            estimate[index] = left_val
        elif np.isfinite(right_val):
            estimate[index] = right_val
    return estimate


def natural_sort_key(path: Path) -> list[int | str]:
    """Ordena números de forma natural: 1, 2, 10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Convierte 'timestamp' a datetime (formato %Y-%m-%d %H:%M:%S)."""
    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, format=TS_FORMAT, errors="coerce")
    missing = parsed.isna() & text.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(text[missing], errors="coerce")
    return parsed


def value_columns(df: pd.DataFrame) -> list[str]:
    """Columnas de valor a imputar."""
    return [column for column in VALUE_COLUMNS if column in df.columns]


def series_columns(df: pd.DataFrame) -> list[str]:
    """Columnas que identifican una serie independiente dentro del CSV."""
    if ID_COL in df.columns:
        return [ID_COL]
    return []


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    """Posiciones de las filas de cada serie (por meterID)."""
    columns = series_columns(df)
    if not columns:
        return [np.arange(len(df))]
    return [
        np.asarray(positions, dtype=np.int64)
        for positions in df.groupby(columns, sort=False, dropna=False).indices.values()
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rellena los huecos de consumption_kwh / reactive power con la media "
            "de sus vecinos del mismo weekday/hora y marca la columna imp"
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_INPUT_DIR),
        help=f"CSV o directorio a procesar. Por defecto {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help=(
            "Directorio de destino. Por defecto crea 'locf_files' al mismo nivel "
            "que el CSV o directorio de entrada"
        ),
    )
    parser.add_argument(
        "--in-place", action="store_true", help="Sobrescribe los CSV de entrada"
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
        "-f",
        "--force",
        action="store_true",
        help="Rehacer archivos de salida existentes",
    )
    return parser.parse_args(argv)


def apply_locf(
    df: pd.DataFrame, previous_flags: np.ndarray | None = None
) -> tuple[pd.DataFrame, int, int, int, int]:
    """Devuelve DataFrame, celdas nuevas, filas previas, celdas sin imputar y no válidos."""
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")
    cols = value_columns(df)
    if not cols:
        raise ValueError(
            "No hay columnas de valor: "
            + ", ".join(f"'{column}'" for column in VALUE_COLUMNS)
        )

    timestamps = parse_timestamps(df[TIME_COL])
    valid_timestamps = timestamps.notna().to_numpy()
    invalid = int((~valid_timestamps).sum())
    times = timestamps.to_numpy(dtype="datetime64[ns]").astype("int64")
    imputed_mask = np.zeros(len(df), dtype=bool)
    new_imputed = 0
    unfilled = 0

    for column in cols:
        values = df[column].to_numpy(dtype=object).copy()

        for positions in group_positions(df):
            # Las filas sin timestamp válido se dejan intactas.
            positions = positions[valid_timestamps[positions]]
            if positions.size == 0:
                continue

            # Orden estable por timestamp: los duplicados mantienen su orden.
            order = np.argsort(times[positions], kind="stable")
            positions = positions[order]
            series = np.array(
                [str(value) if value is not None else "" for value in values[positions]],
                dtype=object,
            )
            numbers = np.fromiter(
                (to_float(value) for value in series), dtype=float, count=series.size
            )
            has_value = np.isfinite(numbers) & np.array(
                [str(value).strip() != "" for value in series], dtype=bool
            )
            real = np.flatnonzero(has_value)
            missing = np.flatnonzero(~has_value)
            if missing.size == 0:
                continue
            if real.size == 0:
                unfilled += missing.size
                continue

            # Cualquier hueco: media de vecinos con mismo weekday/hora/minuto.
            estimate = same_slot_estimate(numbers, real, missing, times[positions])

            filled_text = np.array(
                [format_imputed(x) if np.isfinite(x) else "" for x in estimate],
                dtype=object,
            )
            has_estimate = filled_text != ""
            series[missing] = filled_text
            imputed_mask[positions[missing]] |= has_estimate
            new_imputed += int(has_estimate.sum())
            unfilled += int((~has_estimate).sum())
            values[positions] = series

        df[column] = values

    previous_imputed = (
        int(np.count_nonzero(previous_flags)) if previous_flags is not None else 0
    )
    if previous_flags is not None:
        imputed_mask |= previous_flags

    df[FLAG_COL] = imputed_mask.astype("int8")
    return df, new_imputed, previous_imputed, unfilled, invalid


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Escribe el CSV con pandas."""
    df.to_csv(path, index=False, lineterminator="\n")


def process_file(
    csv_path: Path,
    input_root: Path,
    output_dir: Path | None,
    force: bool,
    in_place: bool,
) -> tuple[str, int, int, int, int, int]:
    """Lee un CSV, aplica LOCF y devuelve estadísticas."""
    if in_place:
        output_path = csv_path
    else:
        relative = csv_path.relative_to(input_root) if input_root.is_dir() else Path(csv_path.name)
        output_path = output_dir / relative

    if output_path.exists() and not force and not in_place:
        return "skip", 0, 0, 0, 0, 0

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    previous_flags = None
    if FLAG_COL in df.columns:
        previous_flags = (
            pd.to_numeric(df[FLAG_COL], errors="coerce")
            .fillna(0)
            .to_numpy(dtype="int8")
            != 0
        )
    filled_df, new_imputed, prev_imputed, unfilled, invalid = apply_locf(
        df, previous_flags
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    write_csv(filled_df, temp_path)
    temp_path.replace(output_path)
    return "ok", new_imputed, prev_imputed, unfilled, invalid, len(filled_df)


def process_job(
    job: tuple[Path, Path, Path | None, bool, bool]
) -> tuple[str, str, int, int, int, int, int, Exception | None]:
    """Ejecuta process_file y añade el nombre del archivo al resultado."""
    csv_path, input_root, output_dir, force, in_place = job
    try:
        status, *stats = process_file(csv_path, input_root, output_dir, force, in_place)
        return (status, csv_path.name, *stats, None)
    except Exception as exc:
        return ("error", csv_path.name, 0, 0, 0, 0, 0, exc)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    target = Path(args.path)
    if not target.exists():
        print(f"Error: la ruta '{target}' no existe.")
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
        return 1
    if args.in_place and args.output_dir:
        print("Error: --in-place y -o/--output-dir son incompatibles.")
        return 1

    files = find_csv_files(target)
    input_root = target.parent if target.is_file() else target

    output_dir = None
    if not args.in_place:
        output_dir = (
            Path(args.output_dir)
            if args.output_dir is not None
            else target.parent / DEFAULT_OUTPUT_NAME
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        if target.is_dir():
            out_resolved = output_dir.resolve()
            files = [path for path in files if out_resolved not in path.resolve().parents]

    if args.limit_files is not None:
        files = files[: args.limit_files]

    if not files:
        print("No se encontraron archivos CSV para procesar.")
        return 1

    jobs = [(csv_path, input_root, output_dir, args.force, args.in_place) for csv_path in files]
    max_workers = min(args.workers, len(jobs))

    processed = 0
    skipped = 0
    errors = 0
    total_new = 0
    total_prev = 0
    total_unfilled = 0
    total_invalid = 0
    total_rows = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for index, result in enumerate(executor.map(process_job, jobs), start=1):
            status, name, new_imp, prev_imp, unfilled, invalid, rows, exc = result
            if status == "skip":
                skipped += 1
                print(f"[{index}/{len(jobs)}] SKIP {name} (ya existe; usa -f)")
                continue
            if status == "error":
                errors += 1
                print(f"[{index}/{len(jobs)}] ERROR {name}: {exc}")
                continue

            processed += 1
            total_new += new_imp
            total_prev += prev_imp
            total_unfilled += unfilled
            total_invalid += invalid
            total_rows += rows
            detail = f"{rows:,} filas, {new_imp:,} nuevas imputadas"
            if prev_imp:
                detail += f", {prev_imp:,} ya imputadas"
            if unfilled:
                detail += f", {unfilled:,} sin imputar"
            if invalid:
                detail += f", {invalid:,} timestamps no válidos"
            print(f"[{index}/{len(jobs)}] OK {name} ({detail})")

    target_label = "en sitio" if args.in_place else str(output_dir)
    print(
        f"\nResumen: {processed} procesados, {skipped} omitidos, {errors} errores, "
        f"{total_rows:,} filas, {total_new:,} celdas nuevas imputadas, "
        f"{total_prev:,} filas ya imputadas, {total_unfilled:,} celdas sin imputar, "
        f"{total_invalid:,} timestamps no válidos. Destino: {target_label}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
