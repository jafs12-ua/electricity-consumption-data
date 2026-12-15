"""Rellena los huecos de value_kwh con la media de sus vecinos del mismo weekday/hora."""

# Ejemplo:
#   python3 apply_locf.py ../LLC/ordered_files -o ../LLC/locf_files -w 8 -f
#   # ruta            : CSV o carpeta de entrada (por defecto: ../LLC/ordered_files)
#   # -o locf_files   : directorio de salida (por defecto: locf_files junto a la entrada)
#   # --in-place      : alternativa a -o para sobrescribir la entrada
#   # -w 8            : procesos en paralelo (por defecto: 8)
#   # --limit-files 2 : solo los primeros 2 archivos, para pruebas
#   # -f              : rehacer salidas existentes
#
# La columna de valor es 'value_kwh'. La columna 'imp' queda a 1 en las filas
# imputadas o añadidas por fix_timestamps.py. El contador de imputaciones
# incluye solo las celdas vacías rellenadas en esta ejecución; las filas que
# ya tenían imp=1 se cuentan aparte como 'ya imputadas'.

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = Path(__file__).resolve().parent.parent / "LLC" / "ordered_files"
DEFAULT_OUTPUT_NAME = "locf_files"

ID_COL = "id"
TIME_COL = "timestamp"
VALUE_COL = "value_kwh"
FLAG_COL = "imp"

STEP_MINUTES = 30
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
DATE_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M")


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
    """Convierte 'timestamp' a datetime probando formatos solo donde hace falta."""
    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, format=DATE_FORMATS[0], errors="coerce")
    missing = parsed.isna() & text.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            text[missing], format=DATE_FORMATS[1], errors="coerce"
        )
        missing = parsed.isna() & text.notna()
        if missing.any():
            parsed.loc[missing] = pd.to_datetime(text[missing], errors="coerce")
    return parsed


def value_columns(df: pd.DataFrame) -> list[str]:
    """Columnas de valor a imputar."""
    if VALUE_COL in df.columns:
        return [VALUE_COL]
    return []


def series_columns(df: pd.DataFrame) -> list[str]:
    """Columnas que identifican una serie independiente dentro del CSV."""
    if ID_COL in df.columns:
        return [ID_COL]
    return []


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    """Posiciones de las filas de cada serie."""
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
            "Rellena los huecos de value_kwh con la media de sus vecinos del "
            "mismo weekday/hora y marca la columna imp"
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
        raise ValueError(f"No hay columnas de valor: '{VALUE_COL}'")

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
            has_value = np.array(
                [np.isfinite(to_float(value)) and str(value).strip() != "" for value in series],
                dtype=bool,
            )
            real = np.flatnonzero(has_value)
            missing = np.flatnonzero(~has_value)
            if missing.size == 0:
                continue
            if real.size == 0:
                unfilled += missing.size
                continue

            numbers = np.fromiter(
                (to_float(value) for value in series), dtype=float, count=series.size
            )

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
    """Escribe el CSV con pandas (mucho más rápido que recorrer filas)."""
    df.to_csv(path, index=False, lineterminator="\n")


def process_file(
    csv_path: Path, output_dir: Path | None, in_place: bool, force: bool
) -> tuple[str, int, int, int, int, int]:
    """Lee un CSV, aplica LOCF y devuelve estadísticas."""
    output_path = csv_path if in_place else output_dir / csv_path.name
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

    if not in_place:
        output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    write_csv(filled_df, temp_path)
    temp_path.replace(output_path)
    return "ok", new_imputed, prev_imputed, unfilled, invalid, len(filled_df)


def process_job(job: tuple[Path, Path | None, bool, bool]) -> tuple:
    """Ejecuta process_file y añade el nombre del archivo al resultado."""
    csv_path, output_dir, in_place, force = job
    try:
        status, *stats = process_file(csv_path, output_dir, in_place, force)
        return (status, csv_path.name, *stats, None)
    except Exception as exc:
        return ("error", csv_path.name, 0, 0, 0, 0, 0, exc)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"Error: no existe {target}")
        return 1
    if args.in_place and args.output_dir is not None:
        print("Error: --in-place y --output-dir son incompatibles.")
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
        return 1

    csv_files = find_csv_files(target)
    if args.limit_files is not None:
        csv_files = csv_files[: args.limit_files]
    if not csv_files:
        print(f"No se encontraron CSV en {target}")
        return 1

    output_dir = None
    if not args.in_place:
        output_dir = (
            Path(args.output_dir).expanduser()
            if args.output_dir is not None
            else (
                target / DEFAULT_OUTPUT_NAME
                if target.is_dir()
                else target.parent / DEFAULT_OUTPUT_NAME
            )
        )
        output_dir.mkdir(parents=True, exist_ok=True)

    destination = "en sitio" if args.in_place else output_dir
    print(
        f"Archivos a procesar: {len(csv_files)}. "
        f"Destino: {destination}",
        flush=True,
    )

    jobs = [(csv_path, output_dir, args.in_place, args.force) for csv_path in csv_files]
    if args.workers == 1 or len(jobs) == 1:
        results = (process_job(job) for job in jobs)
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        results = executor.map(process_job, jobs, chunksize=1)

    ok = errors = total_new = total_prev = total_unfilled = total_invalid = 0
    try:
        for index, (status, name, new, prev, unfilled, invalid, rows, exc) in enumerate(
            results, start=1
        ):
            if status == "skip":
                print(f"[{index}/{len(csv_files)}] {name} ... omitido (ya existe)", flush=True)
                continue
            if status == "error":
                print(f"[{index}/{len(csv_files)}] {name} ... ERROR: {exc}", flush=True)
                errors += 1
                continue

            ok += 1
            total_new += new
            total_prev += prev
            total_unfilled += unfilled
            total_invalid += invalid
            print(
                f"[{index}/{len(csv_files)}] {name} ... "
                f"OK ({rows:,} filas, {new:,} celdas imputadas, "
                f"{prev:,} ya imputadas)",
                flush=True,
            )
    finally:
        if isinstance(results, map):
            results.close()
        if "executor" in locals():
            executor.shutdown(wait=True, cancel_futures=False)

    print(
        f"\nFinalizado: {ok:,} procesados/omitidos con éxito, {errors:,} errores. "
        f"Celdas imputadas: {total_new:,}. Ya imputadas: {total_prev:,}. "
        f"Sin imputar: {total_unfilled:,}. Timestamps no válidos: {total_invalid:,}.",
        flush=True,
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
