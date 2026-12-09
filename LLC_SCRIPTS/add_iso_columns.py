"""Normaliza el CSV de London Low Carbon (LLC/LCL) y añade columnas ISO/temporales.

Mantiene el DateTime original (hora natural), limpia KWH/hh, renombra
columnas al esquema estándar y añade weekday, iso_week, iso_year, hora y minutos.

Ejemplo:
  python3 add_iso_columns.py ../LLC/CC_LCL-FullData.csv -o salida -w 8 -f
  # ruta        : CSV o carpeta a procesar (por defecto: ../LLC)
  # -o salida   : directorio de destino (por defecto: en sitio)
  # -w 8        : procesos en paralelo (por defecto: 4)
  # -f          : reprocesar aunque ya tenga las columnas
"""

import argparse
import re
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

RAW_TIME_COL = "DateTime"
RAW_ID_COL = "LCLid"
RAW_VALUE_COL = "KWH/hh (per half hour) "
RAW_TOU_COL = "stdorToU"

OUT_COLUMNS = [
    "id",
    "timestamp",
    "value_kwh",
    "stdorToU",
    "weekday",
    "iso_week",
    "iso_year",
    "hora",
    "minutos",
]
NEW_COLUMNS = ["weekday", "iso_week", "iso_year", "hora", "minutos"]


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(path))]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # El CSV real puede traer espacios en el nombre de la columna de valor.
    rename = {}
    for col in df.columns:
        stripped = col.strip()
        if stripped == "LCLid":
            rename[col] = "id"
        elif stripped == "DateTime":
            rename[col] = "timestamp"
        elif stripped.lower().startswith("kwh/hh"):
            rename[col] = "value_kwh"
        elif stripped == "stdorToU":
            rename[col] = "stdorToU"
    df = df.rename(columns=rename)
    return df


def parse_local_timestamp(series: pd.Series) -> pd.Series:
    """Parsea timestamps del LLC manteniendo la hora original (hora natural)."""
    return pd.to_datetime(series.astype("string").str.strip(), errors="coerce", utc=False)


def add_temporal_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)

    required = {"id", "timestamp", "value_kwh"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")

    dt_local = parse_local_timestamp(df["timestamp"])

    # Limpiar valor: el CSV trae espacios y el literal 'Null'.
    value = df["value_kwh"].astype("string").str.strip()
    value = value.replace({"Null": pd.NA, "NULL": pd.NA, "null": pd.NA, "": pd.NA})
    value_kwh = pd.to_numeric(value, errors="coerce")

    valid = dt_local.notna() & value_kwh.notna() & df["id"].notna()
    if not valid.all():
        df = df.loc[valid].copy()
        dt_local = dt_local.loc[valid]
        value_kwh = value_kwh.loc[valid]
    else:
        df = df.copy()

    # Guardar timestamp en formato estándar sin tz para compatibilidad con el resto del pipeline.
    df["timestamp"] = dt_local.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["value_kwh"] = value_kwh.astype(float)

    iso = dt_local.dt.isocalendar()
    df["weekday"] = iso["day"].astype("int64")
    df["iso_week"] = iso["week"].astype("int64")
    df["iso_year"] = iso["year"].astype("int64")
    df["hora"] = dt_local.dt.hour.astype("int64")
    df["minutos"] = dt_local.dt.minute.astype("int64")

    # Conservar stdorToU si existe; añadirlo vacío si no.
    if "stdorToU" not in df.columns:
        df["stdorToU"] = pd.NA

    # Orden de columnas estándar; conservar extras al final.
    ordered = [c for c in OUT_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    return df[ordered + extras]


def process_file(
    csv_path: Path,
    output_dir: Path | None = None,
    force: bool = False,
) -> tuple[bool, str]:
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / csv_path.name
    else:
        out_path = csv_path

    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fp:
            header = fp.readline()

        if RAW_TIME_COL not in header and "timestamp" not in header:
            return False, "Omitido (sin columna DateTime/timestamp)"

        if all(col in header for col in NEW_COLUMNS) and "value_kwh" in header and not force and output_dir is None:
            return True, "Ya procesado (omitido)"

        chunk_size = 250_000
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        first_chunk = True
        total_rows = 0
        bad_rows = 0

        for chunk in pd.read_csv(csv_path, chunksize=chunk_size, dtype=str, keep_default_na=False):
            before = len(chunk)
            chunk = add_temporal_columns(chunk)
            bad_rows += before - len(chunk)
            if chunk.empty:
                continue
            total_rows += len(chunk)
            chunk.to_csv(
                tmp_out,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )
            first_chunk = False

        if tmp_out.exists():
            tmp_out.replace(out_path)
            msg = f"OK ({total_rows:,} filas"
            if bad_rows:
                msg += f", {bad_rows:,} descartadas"
            msg += ")"
            return True, msg
        return False, "Omitido (sin filas válidas)"
    except Exception as e:
        if "tmp_out" in locals() and tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False, f"ERROR: {e}"


def _worker(args: tuple[Path, Path | None, bool]) -> tuple[bool, str]:
    csv_path, output_dir, force = args
    return process_file(csv_path, output_dir, force=force)


def main():
    parser = argparse.ArgumentParser(
        description="Normaliza LLC/LCL y añade columnas temporales e ISO"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent / "LLC"),
        help="Ruta al archivo .csv o directorio a procesar (por defecto: ../LLC)",
    )
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="Directorio de destino")
    parser.add_argument("-w", "--workers", type=int, default=4, help="Procesos en paralelo (por defecto: 4)")
    parser.add_argument("-f", "--force", action="store_true", help="Forzar reprocesamiento")

    args = parser.parse_args()
    target_path = Path(args.path)
    output_dir = Path(args.output_dir) if args.output_dir else None

    if not target_path.exists():
        print(f"Error: La ruta '{target_path}' no existe.")
        sys.exit(1)

    if target_path.is_file():
        files = [target_path]
    else:
        files = sorted(
            [
                f for f in target_path.rglob("*.csv")
                if not f.name.endswith(".tmp")
                and not f.name.endswith(".bak")
                and not f.name.startswith("._")
            ],
            key=natural_sort_key,
        )

    if not files:
        print(f"No se encontraron archivos .csv en '{target_path}'.")
        sys.exit(0)

    print(f"Se encontraron {len(files)} archivo(s) CSV para procesar.\n")

    converted = 0
    errors = 0

    if args.workers > 1 and len(files) > 1:
        tasks = [(f, output_dir, args.force) for f in files]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for idx, (f, (success, msg)) in enumerate(zip(files, executor.map(_worker, tasks)), 1):
                print(f"[{idx}/{len(files)}] Procesando: {f.name} ... {msg}", flush=True)
                if success:
                    converted += 1
                else:
                    errors += 1
    else:
        for idx, f in enumerate(files, 1):
            print(f"[{idx}/{len(files)}] Procesando: {f.name} ... ", end="", flush=True)
            success, msg = process_file(f, output_dir, force=args.force)
            print(msg, flush=True)
            if success:
                converted += 1
            else:
                errors += 1

    print(f"\nFinalizado: {converted} procesados con éxito, {errors} errores/omitidos.")


if __name__ == "__main__":
    main()
