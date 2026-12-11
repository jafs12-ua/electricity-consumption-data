"""Rellena los huecos de valor con la media de sus vecinos del mismo weekday/hora."""

# Ejemplo:
#   python3 apply_locf.py ../Elec-tariffs.ie/ordered_files \
#       -o ../Elec-tariffs.ie/locf_files -w 8 --limit-files 2 -f
#   # ruta            : CSV o carpeta de entrada (por defecto: ../Elec-tariffs.ie/ordered_files)
#   # -o locf_files   : directorio de salida (por defecto: locf_files junto a la entrada)
#   # --in-place      : alternativa a -o para sobrescribir la entrada
#   # -w 8            : procesos en paralelo (por defecto: 8)
#   # --limit-files 2 : solo los primeros 2 archivos, para pruebas
#   # -f              : rehacer salidas existentes
#
# Las columnas de valor pueden ser 'Active Import (kW)' / 'Active Export (kW)'
# (tras merge_read_types.py) o 'Read Value' (CSV originales, separando por
# 'Read Type'). La columna 'imp' queda a 1 en las filas imputadas o añadidas
# por fix_timestamps.py. El contador de imputaciones incluye solo las celdas
# vacías rellenadas en esta ejecución; las filas que ya tenían imp=1 se
# cuentan aparte como 'ya imputadas'.

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = (
    Path(__file__).resolve().parent.parent / "Elec-tariffs.ie" / "ordered_files"
)
DEFAULT_OUTPUT_NAME = "locf_files"

ID_COL = "MPRN_Anon"
TIME_COL = "Read Date and End Time"
READ_TYPE_COL = "Read Type"
RAW_VALUE_COL = "Read Value"
IMPORT_COL = "Active Import (kW)"
EXPORT_COL = "Active Export (kW)"
FLAG_COL = "imp"

STEP_MINUTES = 30
TS_FORMAT = "%d-%m-%Y %H:%M"
DATE_FORMATS = ("%d-%m-%Y %H:%M", "%d-%m-%y %H:%M")


def to_float(value: object) -> float:
    """Convierte a float; devuelve nan si el texto no es un número."""
    try:
        return float(value)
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
    """Convierte 'Read Date and End Time' a datetime, aceptando - y /."""
    text = series.astype("string").str.strip().str.replace("/", "-", regex=False)
    parsed = pd.to_datetime(text, format=DATE_FORMATS[0], errors="coerce")
    parsed = parsed.fillna(
        pd.to_datetime(text, format=DATE_FORMATS[1], errors="coerce")
    )
    return parsed.fillna(pd.to_datetime(text, errors="coerce", dayfirst=True))


def value_columns(df: pd.DataFrame) -> list[str]:
    """Columnas de valor a imputar, en formato fusionado o en formato original."""
    merged = [col for col in (IMPORT_COL, EXPORT_COL) if col in df.columns]
    if merged:
        return merged
    if RAW_VALUE_COL in df.columns:
        return [RAW_VALUE_COL]
    return []


def series_columns(df: pd.DataFrame) -> list[str]:
    """Columnas que identifican una serie independiente dentro del CSV."""
    columns = [ID_COL] if ID_COL in df.columns else []
    if RAW_VALUE_COL in value_columns(df) and READ_TYPE_COL in df.columns:
        columns.append(READ_TYPE_COL)
    return columns


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    """Posiciones de las filas de cada serie (por MPRN y tipo de lectura)."""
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
            path for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak", ".iso_years.csv"))
            and "__MACOSX" not in path.parts
        ),
        key=natural_sort_key,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rellena los huecos de Active Import/Export (o Read Value) con la "
            "media de sus vecinos del mismo weekday/hora y marca la columna imp"
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_INPUT_DIR),
        help=f"CSV o directorio a procesar. Por defecto {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help=(
            "Directorio de destino. Por defecto crea 'locf_files' al mismo nivel "
            "que el CSV o directorio de entrada"
        ),
    )
    parser.add_argument(
        "--in-place", action="store_true", help="Sobrescribe los CSV de entrada",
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
        "-f", "--force", action="store_true",
        help="Rehacer archivos de salida existentes",
    )
    return parser.parse_args(argv)


def apply_locf(
    df: pd.DataFrame, previous_flags: np.ndarray | None = None
) -> tuple[pd.DataFrame, int, int, int, int]:
    """Devuelve DataFrame, celdas nuevas, filas previas, celdas sin imputar y no válidos."""
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")
    value_cols = value_columns(df)
    if not value_cols:
        raise ValueError(
            f"No hay columnas de valor: '{IMPORT_COL}', '{EXPORT_COL}' "
            f"o '{RAW_VALUE_COL}'"
        )

    timestamps = parse_timestamps(df[TIME_COL])
    valid_timestamps = timestamps.notna().to_numpy()
    invalid = int((~valid_timestamps).sum())
    times = timestamps.to_numpy(dtype="datetime64[ns]").astype("int64")
    imputed_mask = np.zeros(len(df), dtype=bool)
    new_imputed = 0
    unfilled = 0

    for column in value_cols:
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
            has_value = np.array([value.strip() != "" for value in series], dtype=bool)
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
    """Escribe el CSV con join directo y csv.writer solo si hace falta."""
    header = list(df.columns)
    separators = len(header) - 1
    with open(path, "w", newline="", encoding="utf-8") as fp:
        fp.write(",".join(header) + "\n")
        for row in df.to_numpy(dtype=object):
            line = ",".join(map(str, row))
            if (
                line.count(",") == separators
                and '"' not in line and "\n" not in line and "\r" not in line
            ):
                fp.write(line)
                fp.write("\n")
            else:
                writer = csv.writer(fp, lineterminator="\n")
                writer.writerow(row)


def process_file(
    csv_path: Path,
    input_root: Path,
    output_dir: Path | None,
    force: bool,
) -> tuple[bool, str, int, int, int, int, str | None]:
    """Lee un CSV, imputa los huecos y lo escribe en output_dir."""
    if output_dir:
        relative = (
            csv_path.relative_to(input_root) if input_root.is_dir() else csv_path.name
        )
        out_path = output_dir / relative
    else:
        out_path = csv_path

    if output_dir is not None and out_path.exists() and not force:
        return True, "Ya procesado (omitido)", 0, 0, 0, 0, None

    temp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

        previous_flags = None
        if FLAG_COL in df.columns:
            previous_flags = (
                pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy() != 0
            )
            df = df.drop(columns=[FLAG_COL])

        filled, new_imputed, previous_imputed, unfilled, invalid = apply_locf(
            df, previous_flags
        )
        write_csv(filled, temp_path)
        temp_path.replace(out_path)

        detail = f"{len(filled):,} filas, {new_imputed:,} celdas imputadas"
        if previous_imputed:
            detail += f", {previous_imputed:,} ya imputadas"
        if unfilled:
            detail += f", {unfilled:,} sin imputar (sin valores reales)"
        if invalid:
            detail += f", {invalid:,} timestamps no válidos (sin imputar)"
        invalid_file = csv_path.name if invalid else None
        return (
            True, f"OK ({detail})", new_imputed, previous_imputed,
            unfilled, invalid, invalid_file,
        )
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return False, f"ERROR: {exc}", 0, 0, 0, 0, None


def _worker(
    args: tuple[Path, Path, Path | None, bool],
) -> tuple[bool, str, int, int, int, int, str | None]:
    csv_path, input_root, output_dir, force = args
    return process_file(csv_path, input_root, output_dir, force)


def main() -> int:
    args = parse_args()

    target = Path(args.path).expanduser()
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

    default_output_dir = target.parent / DEFAULT_OUTPUT_NAME
    output_dir = None if args.in_place else (
        Path(args.output_dir).expanduser() if args.output_dir else default_output_dir
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if target.is_dir():
            output_resolved = output_dir.resolve()
            files = [
                path for path in files
                if output_resolved not in path.resolve().parents
            ]

    if args.limit_files is not None:
        files = files[: args.limit_files]
    if not files:
        print(f"No se encontraron archivos .csv en '{target}'.")
        return 0

    destination = "en sitio" if output_dir is None else str(output_dir)
    print(f"Archivos a procesar: {len(files):,}. Destino: {destination}", flush=True)

    tasks = [(path, input_root, output_dir, args.force) for path in files]
    done = errors = total_new = total_previous = total_unfilled = total_invalid = 0
    invalid_files: list[str] = []

    if args.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(_worker, tasks)
            for index, (
                path,
                (success, msg, new_imputed, previous_imputed,
                 unfilled, invalid, invalid_file),
            ) in enumerate(zip(files, results), 1):
                print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
                if success:
                    done += 1
                else:
                    errors += 1
                total_new += new_imputed
                total_previous += previous_imputed
                total_unfilled += unfilled
                total_invalid += invalid
                if invalid_file:
                    invalid_files.append(invalid_file)
    else:
        for index, path in enumerate(files, 1):
            success, msg, new_imputed, previous_imputed, unfilled, invalid, invalid_file = (
                process_file(path, input_root, output_dir, args.force)
            )
            print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
            if success:
                done += 1
            else:
                errors += 1
            total_new += new_imputed
            total_previous += previous_imputed
            total_unfilled += unfilled
            total_invalid += invalid
            if invalid_file:
                invalid_files.append(invalid_file)

    print(
        f"\nFinalizado: {done:,} procesados/omitidos con éxito, {errors:,} errores. "
        f"Celdas imputadas: {total_new:,}. Ya imputadas: {total_previous:,}. "
        f"Sin imputar: {total_unfilled:,}. "
        f"Timestamps no válidos: {total_invalid:,}.",
        flush=True,
    )
    if invalid_files:
        print(
            f"\nArchivos con timestamps no válidos ({len(invalid_files):,}):",
            flush=True,
        )
        for name in invalid_files:
            print(f"  - {name}", flush=True)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
