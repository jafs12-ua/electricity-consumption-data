"""Rellena huecos de value_kwh con la media de vecinos del mismo weekday/hora (HEAPO).

Ejemplo:
  python3 apply_locf.py ../heapo/smart_meter_data/15min -o ../heapo/smart_meter_data/15min/locf_files -w 8 -f
  # ruta            : CSV o carpeta de entrada (por defecto: ../heapo/smart_meter_data/15min)
  # -o locf_files   : directorio de salida (por defecto: locf_files junto a la entrada)
  # --in-place      : alternativa a -o para sobrescribir la entrada
  # -w 8            : procesos en paralelo (por defecto: 8)
  # --limit-files 2 : solo los primeros 2 archivos, para pruebas
  # -f              : rehacer salidas existentes

Imputa la columna `value_kwh` (consumo total en kWh por intervalo de 15 min).
Cuando `value_kwh` falta pero existen componentes, se usa la suma de
`heat_pump_kwh` y `other_kwh` como valor real (no imputado). Solo se imputan
los huecos donde no hay ni total ni componentes utilizables.

La columna `imp` queda a 1 en filas donde se imputó value_kwh (o ya venían
marcadas). El contador de imputaciones incluye solo las celdas vacías
rellenadas en esta ejecución; las que ya tenían imp=1 se cuentan aparte como
"ya imputadas".
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = (
    Path(__file__).resolve().parent.parent / "heapo" / "smart_meter_data" / "15min"
)
DEFAULT_OUTPUT_NAME = "locf_files"

ID_COL = "id"
TIME_COL = "timestamp"
VALUE_COL = "value_kwh"
HP_COL = "heat_pump_kwh"
OTHER_COL = "other_kwh"
FLAG_COL = "imp"
STEP_MINUTES = 15
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
EXCLUDED_DIRS = {"ordered_files", "locf_files", "fixed_timestamps", "summary", "__MACOSX", "__pycache__"}


def to_float(value: object) -> float:
    try:
        if value is None:
            return np.nan
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "none", "null"}:
            return np.nan
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def format_imputed(value: float) -> str:
    return format(value, ".12g")


def parse_timestamps(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.replace("Z", "+00:00", regex=False)
    text = text.str.replace(r"([+-]\d{2}:\d{2})$", "", regex=True)
    return pd.to_datetime(text, errors="coerce", utc=False)


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(path))]


def find_csv_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        (
            path
            for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak", ".iso_years.csv"))
            and not any(part in EXCLUDED_DIRS for part in path.parts)
        ),
        key=natural_sort_key,
    )


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    if ID_COL not in df.columns:
        return [np.arange(len(df), dtype=np.int64)]
    return [
        np.asarray(positions, dtype=np.int64)
        for positions in df.groupby(ID_COL, sort=False, dropna=False).indices.values()
    ]


def same_slot_estimate(
    numbers: np.ndarray,
    real: np.ndarray,
    missing: np.ndarray,
    times_sorted: np.ndarray,
) -> np.ndarray:
    """Media de vecinos real anterior/posterior con mismo weekday+hora+minuto."""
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


def resolve_value_column(df: pd.DataFrame) -> pd.Series:
    """Valor real: total si existe; si no, suma de componentes disponibles."""
    total = df[VALUE_COL].map(to_float) if VALUE_COL in df.columns else pd.Series(np.nan, index=df.index, dtype=float)
    hp = df[HP_COL].map(to_float) if HP_COL in df.columns else pd.Series(np.nan, index=df.index, dtype=float)
    other = df[OTHER_COL].map(to_float) if OTHER_COL in df.columns else pd.Series(np.nan, index=df.index, dtype=float)

    has_component = np.isfinite(hp.to_numpy(dtype=float)) | np.isfinite(other.to_numpy(dtype=float))
    comp_sum = np.where(np.isfinite(hp.to_numpy(dtype=float)), hp.to_numpy(dtype=float), 0.0) + \
               np.where(np.isfinite(other.to_numpy(dtype=float)), other.to_numpy(dtype=float), 0.0)
    comp = pd.Series(np.where(has_component, comp_sum, np.nan), index=df.index, dtype=float)
    return total.where(np.isfinite(total.to_numpy(dtype=float)), comp)


def apply_locf(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int, int]:
    """Devuelve (df, nuevas, previas, sin_imputar, timestamps_invalidos)."""
    missing = {TIME_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")

    if FLAG_COL in df.columns:
        raw_flags = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).astype(int).to_numpy()
        previous_flags = (raw_flags == 1)
    else:
        previous_flags = np.zeros(len(df), dtype=bool)

    # Asegurar columnas base.
    if VALUE_COL not in df.columns:
        df[VALUE_COL] = ""
    if HP_COL not in df.columns:
        df[HP_COL] = ""
    if OTHER_COL not in df.columns:
        df[OTHER_COL] = ""

    out = df.copy()
    values = out[VALUE_COL].astype("string").fillna("").to_numpy(dtype=object).copy()
    times = parse_timestamps(out[TIME_COL])
    numbers = np.array(resolve_value_column(out).to_numpy(dtype=float), dtype=float, copy=True)

    imputed = np.zeros(len(out), dtype=bool)
    invalid_time_rows = 0

    for positions in group_positions(out):
        pos = np.asarray(positions, dtype=np.int64)
        group_times = times.iloc[pos]
        valid_time = group_times.notna().to_numpy()
        invalid_time_rows += int((~valid_time).sum())
        if not valid_time.any():
            continue

        # ordenar por tiempo dentro del grupo
        order = np.argsort(group_times.loc[valid_time].to_numpy(dtype="datetime64[ns]"), kind="mergesort")
        ordered = pos[valid_time][order]
        ordered_times = group_times.loc[valid_time].to_numpy(dtype="datetime64[ns]")[order]
        ordered_numbers = numbers[ordered]
        missing_mask = ~np.isfinite(ordered_numbers)
        missing_positions = np.flatnonzero(missing_mask)
        real_positions = np.flatnonzero(~missing_mask)
        estimates = same_slot_estimate(ordered_numbers, real_positions, missing_positions, ordered_times)

        for idx, estimate in zip(missing_positions, estimates):
            if not np.isfinite(estimate):
                continue
            row = int(ordered[idx])
            values[row] = format_imputed(float(estimate))
            numbers[row] = float(estimate)
            imputed[row] = True

    imputed = imputed & np.isfinite(numbers)
    new_imputed = imputed & ~previous_flags
    previously_imputed = previous_flags & np.isfinite(numbers)

    out[VALUE_COL] = values
    out[FLAG_COL] = np.where(imputed | previous_flags, 1, 0).astype("int8")

    unresolved = int((~np.isfinite(numbers)).sum())
    return out, int(new_imputed.sum()), int(previously_imputed.sum()), unresolved, invalid_time_rows


def process_file(csv_path: Path, output_dir: Path | None, in_place: bool, force: bool) -> tuple[bool, str]:
    out_path = csv_path if in_place else (output_dir / csv_path.name)  # type: ignore[operator]
    if not in_place:
        output_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
    if out_path.exists() and not in_place and not force:
        return True, "Ya existe (omite, usa -f para rehacer)"

    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed, new_count, prev_count, unresolved, invalid_ts = apply_locf(df)

        sort_cols = [ID_COL, TIME_COL] if ID_COL in fixed.columns else [TIME_COL]
        fixed = fixed.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        fixed.to_csv(tmp_out, index=False)
        tmp_out.replace(out_path)

        msg = (
            f"nuevas={new_count:,}, ya_imputadas={prev_count:,}, "
            f"sin_imputar={unresolved:,}"
        )
        if invalid_ts:
            msg += f", timestamps_invalidos={invalid_ts:,}"
        return True, msg
    except Exception as e:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False, f"ERROR: {e}"


def _worker(args: tuple[Path, Path | None, bool, bool]) -> tuple[bool, str]:
    csv_path, output_dir, in_place, force = args
    return process_file(csv_path, output_dir, in_place, force)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_INPUT_DIR),
        help=f"Archivo .csv o carpeta a procesar (por defecto: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Directorio de destino")
    parser.add_argument("--in-place", action="store_true", help="Sobrescribir archivos de entrada")
    parser.add_argument("-w", "--workers", type=int, default=8, help="Procesos en paralelo (por defecto: 8)")
    parser.add_argument("--limit-files", type=int, default=None, help="Procesar solo los primeros N archivos. Para pruebas")
    parser.add_argument("-f", "--force", action="store_true", help="Rehacer salidas existentes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.path)
    if not target.exists():
        print(f"Error: no existe {target}", file=sys.stderr)
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.", file=sys.stderr)
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.", file=sys.stderr)
        return 1
    if args.in_place and args.output_dir is not None:
        print("Error: usa --in-place o -o/--output-dir, no ambos.", file=sys.stderr)
        return 1

    in_place = args.in_place
    if args.output_dir is not None:
        output_dir = args.output_dir
    elif target.is_file():
        output_dir = target.parent / DEFAULT_OUTPUT_NAME
    else:
        output_dir = target / DEFAULT_OUTPUT_NAME

    csv_files = find_csv_files(target)
    # evitar reprocesar salidas si se corre sobre una carpeta que ya contiene locf_files
    if target.is_dir() and not in_place:
        csv_files = [p for p in csv_files if output_dir.resolve() not in p.resolve().parents and p.resolve().parent != output_dir.resolve()]
    if args.limit_files is not None:
        csv_files = csv_files[: args.limit_files]
    if not csv_files:
        print(f"No se encontraron archivos .csv en {target}")
        return 0

    print(f"Procesando {len(csv_files)} archivo(s) con {args.workers} proceso(s)...", flush=True)
    if in_place:
        print("Salida: en sitio (--in-place)", flush=True)
    else:
        print(f"Salida: {output_dir}", flush=True)

    ok_count = 0
    fail_count = 0
    tasks = [(path, None if in_place else output_dir, in_place, args.force) for path in csv_files]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, (csv_file, (success, msg)) in enumerate(zip(csv_files, executor.map(_worker, tasks)), 1):
            status = "OK" if success else "FAIL"
            print(f"[{i}/{len(csv_files)}] {status} {csv_file.name}: {msg}", flush=True)
            if success:
                ok_count += 1
            else:
                fail_count += 1

    print(f"\nCompletado: {ok_count} OK, {fail_count} errores")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
