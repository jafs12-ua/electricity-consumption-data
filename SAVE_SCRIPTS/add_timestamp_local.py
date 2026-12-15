#!/usr/bin/env python3
"""Añade una columna timestamp_local al CSV de SAVE (consumo 15 min).

Convierte un timestamp Unix en UTC (por defecto: recorded_timestamp) a la hora
local del Reino Unido (Europe/London), aplicando automáticamente GMT/BST según
la fecha. El formato de salida es: YYYY-MM-DD HH:MM:SS.

La columna timestamp_local es la conversión de la columna origen (intervalo en
hora local UK). No se crean columnas extra.

Ejemplo:
  python3 add_timestamp_local.py ../SAVE/save/csv/.../nax-2018-01-07.csv -o salida
  python3 add_timestamp_local.py ../SAVE/save/csv -o salida -w 8
  python3 add_timestamp_local.py archivo.csv --source recorded_timestamp
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd


DEFAULT_SOURCE = "recorded_timestamp"
DEFAULT_TZ = "Europe/London"  # UK local time: GMT in winter, BST in summer
NEW_COLUMN = "timestamp_local"


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(path))]


def detect_unit(series: pd.Series) -> str:
    """Detecta si el epoch viene en segundos o milisegundos."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return "s"
    # Epoch en ms (año ~2001+) tiene 13 dígitos; en segundos tiene 10.
    sample = float(s.iloc[0])
    return "ms" if abs(sample) >= 10**12 else "s"


def add_timestamp_local(
    df: pd.DataFrame,
    source_col: str = DEFAULT_SOURCE,
    tz_name: str = DEFAULT_TZ,
    out_col: str = NEW_COLUMN,
) -> pd.DataFrame:
    if source_col not in df.columns:
        raise ValueError(f"No se encontró la columna '{source_col}'")

    raw = pd.to_numeric(df[source_col], errors="coerce")
    unit = detect_unit(raw)
    dt_utc = pd.to_datetime(raw, unit=unit, utc=True, errors="coerce")

    # Convertir de UTC a hora local UK (GMT/BST según estación)
    dt_local = dt_utc.dt.tz_convert(tz_name)

    # Formato solicitado (sin zona horaria, como otros timestamps del repo)
    df[out_col] = dt_local.dt.strftime("%Y-%m-%d %H:%M:%S")
    df.loc[dt_utc.isna(), out_col] = pd.NA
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


def process_file(
    csv_path: Path,
    output_dir: Path | None = None,
    force: bool = False,
    source_col: str = DEFAULT_SOURCE,
    tz_name: str = DEFAULT_TZ,
) -> tuple[bool, str]:
    if output_dir:
        out_path = output_dir / csv_path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = csv_path

    try:
        header = read_header(csv_path)
        if source_col not in header:
            return False, f"Omitido (sin columna '{source_col}')"
        if NEW_COLUMN in header and not force and out_path == csv_path:
            return True, "Ya procesado (omitido)"

        compression = "gzip" if csv_path.suffix.lower() == ".gz" else None
        out_compression = "gzip" if out_path.suffix.lower() == ".gz" else None
        chunk_size = 250000
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        first_chunk = True
        total_rows = 0

        for chunk in pd.read_csv(csv_path, chunksize=chunk_size, compression=compression):
            chunk = add_timestamp_local(chunk, source_col=source_col, tz_name=tz_name)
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
            return True, f"OK ({total_rows:,} filas, {source_col} UTC -> {tz_name})"
        return False, "Omitido (sin filas válidas)"
    except Exception as e:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False, f"ERROR: {e}"


def _worker(args: tuple[Path, Path | None, bool, str, str]) -> tuple[Path, bool, str]:
    csv_path, output_dir, force, source_col, tz_name = args
    ok, msg = process_file(csv_path, output_dir, force, source_col, tz_name)
    return csv_path, ok, msg


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Añade columna timestamp_local convirtiendo un timestamp Unix UTC a hora local UK (GMT/BST)."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Ruta a un archivo CSV/CSV.GZ o a un directorio (procesa recursivamente).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Directorio de destino. Por defecto modifica en sitio.",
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
        help="Reprocesar aunque ya exista la columna timestamp_local.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_SOURCE,
        help=f"Columna timestamp origen en UTC (por defecto: {DEFAULT_SOURCE}).",
    )
    parser.add_argument(
        "--tz",
        type=str,
        default=DEFAULT_TZ,
        help=f"Zona horaria IANA destino (por defecto: {DEFAULT_TZ}).",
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

    work = [(f, output_dir, args.force, args.source, args.tz) for f in files]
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
