#!/usr/bin/env python3
"""Añade weekday, iso_week, iso_year, hora y minutos al CSV de SAVE.

Por defecto usa la columna `timestamp_local` (hora local UK: GMT/BST) generada
por `add_timestamp_local.py`, porque ahí ya se corrigió UTC -> hora local.
Si no se indica, el script intentará detectar `timestamp_local` y, en su
ausencia, usará `recorded_timestamp` (interpretándolo como UTC) solo si se
pide explícitamente.

Ejemplo:
  python3 add_iso_columns.py ../SAVE/save/csv -o salida -w 8 -f
  python3 add_iso_columns.py archivo.csv --time-col timestamp_local
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd


DEFAULT_TIME_COL = "timestamp_local"
FALLBACK_TIME_COL = "recorded_timestamp"
NEW_COLUMNS = ["weekday", "iso_week", "iso_year", "hora", "minutos"]


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(path))]


def detect_unit(series: pd.Series) -> str:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return "s"
    sample = float(s.iloc[0])
    return "ms" if abs(sample) >= 10**12 else "s"


def parse_time_column(df: pd.DataFrame, time_col: str) -> pd.Series:
    if time_col not in df.columns:
        raise ValueError(f"No se encontró la columna '{time_col}'")

    series = df[time_col]
    # Si la columna es epoch numérico (p.ej. recorded_timestamp), convertir.
    if pd.api.types.is_numeric_dtype(series):
        raw = pd.to_numeric(series, errors="coerce")
        unit = detect_unit(raw)
        # Los timestamps epoch del SAVE están en UTC.
        dt = pd.to_datetime(raw, unit=unit, utc=True, errors="coerce")
        # Mantener hora UTC (sin tz) para extraer componentes; se recomienda usar timestamp_local.
        return dt.dt.tz_convert("UTC").dt.tz_localize(None)

    # Si viene como string, puede ser epoch o datetime local ya formateado.
    as_str = series.astype("string").str.strip()
    numeric = pd.to_numeric(as_str, errors="coerce")
    # Heurística: si la mayoría parece epoch numérico, tratar como epoch UTC.
    if numeric.notna().mean() > 0.9:
        unit = detect_unit(numeric)
        dt = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
        return dt.dt.tz_convert("UTC").dt.tz_localize(None)

    # Datetime local ya legible (ej. timestamp_local: YYYY-MM-DD HH:MM:SS)
    return pd.to_datetime(as_str, errors="coerce", utc=False)


def add_temporal_columns(df: pd.DataFrame, time_col: str = DEFAULT_TIME_COL) -> pd.DataFrame:
    dt = parse_time_column(df, time_col)

    valid_mask = dt.notna()
    if not valid_mask.all():
        df = df.loc[valid_mask].copy()
        dt = dt.loc[valid_mask]
    else:
        df = df.copy()

    iso = dt.dt.isocalendar()
    df["weekday"] = iso["day"].astype("int64")
    df["iso_week"] = iso["week"].astype("int64")
    df["iso_year"] = iso["year"].astype("int64")
    df["hora"] = dt.dt.hour.astype("int64")
    df["minutos"] = dt.dt.minute.astype("int64")
    return df


def read_header(path: Path) -> str:
    if path.suffix.lower() == ".gz":
        import gzip

        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fp:
            return fp.readline()
    with open(path, "r", encoding="utf-8", errors="ignore") as fp:
        return fp.readline()


def iter_csv_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".gz"}]
    files = [p for p in files if not p.name.endswith(".tmp")]
    return sorted(files, key=natural_sort_key)


def resolve_time_col(header: str, requested: str | None) -> str | None:
    if requested:
        return requested if requested in header else None
    if DEFAULT_TIME_COL in header:
        return DEFAULT_TIME_COL
    if FALLBACK_TIME_COL in header:
        # Solo como fallback cuando no existe timestamp_local.
        return FALLBACK_TIME_COL
    return None


def process_file(
    csv_path: Path,
    output_dir: Path | None = None,
    force: bool = False,
    requested_time_col: str | None = None,
) -> tuple[bool, str]:
    if output_dir:
        out_path = output_dir / csv_path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = csv_path

    try:
        header = read_header(csv_path)
        time_col = resolve_time_col(header, requested_time_col)
        if not time_col:
            wanted = requested_time_col or f"{DEFAULT_TIME_COL} (o {FALLBACK_TIME_COL})"
            return False, f"Omitido (sin columna '{wanted}')"

        if all(col in header for col in NEW_COLUMNS) and not force and out_path == csv_path:
            return True, f"Ya procesado (omitido, {time_col})"

        compression = "gzip" if csv_path.suffix.lower() == ".gz" else None
        out_compression = "gzip" if out_path.suffix.lower() == ".gz" else None
        chunk_size = 250000
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        first_chunk = True
        total_rows = 0

        for chunk in pd.read_csv(csv_path, chunksize=chunk_size, compression=compression):
            chunk = add_temporal_columns(chunk, time_col=time_col)
            if chunk.empty:
                continue
            total_rows += len(chunk)
            chunk.to_csv(
                tmp_out,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
                compression=out_compression,
            )
            first_chunk = False

        if tmp_out.exists():
            tmp_out.replace(out_path)
            return True, f"OK ({total_rows:,} filas, time_col={time_col})"
        return False, "Omitido (sin filas válidas)"
    except Exception as e:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False, f"ERROR: {e}"


def _worker(args: tuple[Path, Path | None, bool, str | None]) -> tuple[Path, bool, str]:
    csv_path, output_dir, force, time_col = args
    ok, msg = process_file(csv_path, output_dir, force, time_col)
    return csv_path, ok, msg


def main() -> None:
    parser = argparse.ArgumentParser(description="Añade columnas temporales e ISO a archivos CSV de SAVE")
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Ruta al archivo .csv/.csv.gz o directorio a procesar",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Directorio de destino",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="Número de procesos en paralelo (por defecto: 4).",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Forzar reprocesamiento aunque el archivo ya tenga las columnas añadidas.",
    )
    parser.add_argument(
        "--time-col",
        type=str,
        default=None,
        help=(
            "Columna temporal a usar. Por defecto: timestamp_local; "
            "si no existe, usa recorded_timestamp como fallback."
        ),
    )
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"Error: no existe la ruta: {path}", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else None
    files = iter_csv_files(path)
    if not files:
        print("No se encontraron archivos .csv/.csv.gz para procesar.")
        return

    work = [(f, output_dir, args.force, args.time_col) for f in files]
    workers = max(1, args.workers)

    ok_count = 0
    err_count = 0
    if workers == 1 or len(work) == 1:
        results = (_worker(item) for item in work)
    else:
        ex = ProcessPoolExecutor(max_workers=workers)
        results = ex.map(_worker, work)

    for csv_path, ok, msg in results:
        status = "OK" if ok else "ERR"
        if not ok:
            err_count += 1
        else:
            ok_count += 1
        print(f"[{status}] {csv_path}: {msg}")

    if workers != 1 and len(work) != 1:
        ex.shutdown(wait=True)

    print(f"\nResumen: {ok_count} OK, {err_count} con error/omitidos problemáticos.")


if __name__ == "__main__":
    main()
