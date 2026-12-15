"""Añade columnas ISO/temporales a los CSV de Eslovaquia generados por json_to_csv.py.

Cada CSV de entrada (`meters_<id>.csv`) contiene un único usuario (`meterID`) y
una fila por intervalo de 15 minutos. Este script añade `weekday`, `iso_week`,
`iso_year`, `hora` y `minutos` a partir de `timestamp`, conservando todas las
demás columnas (consumo, reactivos, etc.) y comprobando que cada archivo tenga
efectivamente un solo usuario.

Ejemplo:
  python3 add_iso_columns.py ../Eslovaquia-dataset/csv_output -o salida -w 8 -f
  # ruta        : CSV o carpeta a procesar (por defecto: ../Eslovaquia-dataset/csv_output)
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

TIME_COL = "timestamp"
USER_COL = "meterID"
NEW_COLUMNS = ["weekday", "iso_week", "iso_year", "hora", "minutos"]
CHUNK_SIZE = 250_000
DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "Eslovaquia-dataset" / "csv_output"
)


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(path))]


def add_temporal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Añade las columnas ISO/temporales; descarta filas con timestamp inválido."""
    if TIME_COL not in df.columns:
        raise ValueError(f"No se encontró la columna '{TIME_COL}'")

    dt = pd.to_datetime(df[TIME_COL], errors="coerce")
    valid = dt.notna()
    if not valid.all():
        df = df.loc[valid].copy()
        dt = dt.loc[valid]
    else:
        df = df.copy()

    iso = dt.dt.isocalendar()
    df["weekday"] = iso["day"].astype("int64")
    df["iso_week"] = iso["week"].astype("int64")
    df["iso_year"] = iso["year"].astype("int64")
    df["hora"] = dt.dt.hour.astype("int64")
    df["minutos"] = dt.dt.minute.astype("int64")
    return df


def process_file(
    csv_path: Path,
    output_dir: Path | None = None,
    force: bool = False,
) -> tuple[bool, str]:
    """Lee el CSV por bloques, añade las columnas y guarda el resultado.

    Modifica el archivo en sitio usando un temporal para no dejarlo a medias si
    falla. Los archivos que ya tienen las columnas se omiten salvo con --force.
    """
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / csv_path.name
    else:
        out_path = csv_path

    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fp:
            header = fp.readline()

        if TIME_COL not in header:
            return False, "Omitido (sin columna 'timestamp')"

        if all(col in header for col in NEW_COLUMNS) and not force and output_dir is None:
            return True, "Ya procesado (omitido)"

        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        first_chunk = True
        total_rows = 0
        bad_rows = 0
        user_ids: set[str] = set()

        for chunk in pd.read_csv(
            csv_path, chunksize=CHUNK_SIZE, dtype=str, keep_default_na=False
        ):
            before = len(chunk)
            if USER_COL in chunk.columns:
                user_ids.update(str(v) for v in chunk[USER_COL].dropna().unique())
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

        if not tmp_out.exists():
            return False, "Omitido (sin filas válidas)"

        tmp_out.replace(out_path)

        msg = f"OK ({total_rows:,} filas"
        if bad_rows:
            msg += f", {bad_rows:,} descartadas"
        if USER_COL in header:
            if len(user_ids) == 1:
                msg += f", usuario {next(iter(user_ids))}"
            else:
                muestra = ", ".join(sorted(user_ids)[:5])
                msg += f", AVISO: {len(user_ids)} usuarios ({muestra})"
        msg += ")"
        return True, msg
    except Exception as e:
        if "tmp_out" in locals() and tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False, f"ERROR: {e}"


def _worker(args: tuple[Path, Path | None, bool]) -> tuple[bool, str]:
    csv_path, output_dir, force = args
    return process_file(csv_path, output_dir, force)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Añade columnas ISO y temporales a los CSV de Eslovaquia"
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_PATH,
        help=(
            "Archivo .csv o carpeta a procesar "
            f"(por defecto: {DEFAULT_PATH})"
        ),
    )
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Directorio de destino")
    parser.add_argument("-w", "--workers", type=int, default=4, help="Procesos en paralelo (por defecto: 4)")
    parser.add_argument("-f", "--force", action="store_true", help="Forzar reprocesamiento")
    args = parser.parse_args()

    target_path = args.path
    output_dir = args.output_dir

    if not target_path.exists():
        print(f"Error: La ruta '{target_path}' no existe.")
        return 1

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
        return 0

    print(f"Se encontraron {len(files)} archivo(s) CSV para procesar.\n")

    converted = 0
    errors = 0
    warnings = 0

    if args.workers > 1 and len(files) > 1:
        tasks = [(f, output_dir, args.force) for f in files]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(_worker, tasks)
            for idx, (f, (success, msg)) in enumerate(zip(files, results), 1):
                print(f"[{idx}/{len(files)}] Procesando: {f.name} ... {msg}", flush=True)
                converted += success
                errors += not success
                warnings += "AVISO" in msg
    else:
        for idx, f in enumerate(files, 1):
            print(f"[{idx}/{len(files)}] Procesando: {f.name} ... ", end="", flush=True)
            success, msg = process_file(f, output_dir, force=args.force)
            print(msg, flush=True)
            converted += success
            errors += not success
            warnings += "AVISO" in msg

    print(f"\nFinalizado: {converted} procesados con éxito, {errors} errores/omitidos.")
    if warnings:
        print(f"AVISO: {warnings} archivo(s) contienen más de un usuario.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
