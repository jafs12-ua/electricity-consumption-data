"""Combina filas por timestamp, separando importación y exportación en columnas."""

# Ejemplo:
#   python3 merge_read_types.py tarifas -o salida -f
#   # tarifas  : CSV o carpeta (por defecto: ../Elec-tariffs.ie)
#   # -o salida : directorio de destino (por defecto: en sitio)
#   # -f        : reprocesar aunque ya tenga las columnas

import argparse
from pathlib import Path

import pandas as pd

TIME_COL = "Read Date and End Time"
TYPE_COL = "Read Type"
VALUE_COL = "Read Value"
IMPORT_TYPE = "Active Import Interval (kW)"
EXPORT_TYPE = "Active Export Interval (kW)"
IMPORT_COL = "Active Import (kW)"
EXPORT_COL = "Active Export (kW)"
OUT_COLUMNS_ORDER = None  # se calcula por archivo


def merge_read_types(df: pd.DataFrame) -> pd.DataFrame:
    if TYPE_COL not in df.columns or VALUE_COL not in df.columns:
        raise ValueError(f"Faltan columnas requeridas: '{TYPE_COL}' o '{VALUE_COL}'")

    # Columnas a mantener tal cual (todo menos tipo y valor)
    key_cols = [c for c in df.columns if c not in (TYPE_COL, VALUE_COL)]
    if TIME_COL not in key_cols:
        raise ValueError(f"Falta la columna de tiempo '{TIME_COL}'")

    # Normalizar tipo por si hay variantes menores
    read_type = df[TYPE_COL].astype(str).str.strip()

    work = df[key_cols].copy()
    work[IMPORT_COL] = pd.to_numeric(
        df.loc[read_type == IMPORT_TYPE, VALUE_COL], errors="coerce"
    ).reindex(df.index)
    work[EXPORT_COL] = pd.to_numeric(
        df.loc[read_type == EXPORT_TYPE, VALUE_COL], errors="coerce"
    ).reindex(df.index)

    # Para filas con tipos desconocidos, no se asignan a import/export;
    # se preservan como 0 al agrupar si no hay otro valor.
    grouped = (
        work.groupby(key_cols, dropna=False, sort=False, as_index=False)[
            [IMPORT_COL, EXPORT_COL]
        ]
        .sum(min_count=1)
    )

    grouped[IMPORT_COL] = grouped[IMPORT_COL].fillna(0.0)
    grouped[EXPORT_COL] = grouped[EXPORT_COL].fillna(0.0)

    # Orden de columnas: claves originales, reemplazando la posición lógica
    # de Read Value/Read Type por las dos nuevas columnas cerca del inicio.
    original = list(df.columns)
    out_cols = []
    inserted = False
    for col in original:
        if col in (TYPE_COL, VALUE_COL):
            if not inserted:
                out_cols.extend([IMPORT_COL, EXPORT_COL])
                inserted = True
            continue
        out_cols.append(col)
    if not inserted:
        out_cols.extend([IMPORT_COL, EXPORT_COL])

    # Evitar duplicados manteniendo orden
    seen = set()
    final_cols = []
    for col in out_cols:
        if col not in seen:
            final_cols.append(col)
            seen.add(col)

    return grouped[final_cols]


def process_file(csv_path: Path, output_dir: Path | None, force: bool) -> tuple[bool, str]:
    out_path = output_dir / csv_path.name if output_dir else csv_path

    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        header = f.readline()

    if TYPE_COL not in header or VALUE_COL not in header:
        return False, "Omitido (sin columnas Read Type/Read Value)"

    if not force and output_dir is None and IMPORT_COL in header and EXPORT_COL in header:
        return True, "Ya procesado (omitido)"

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = pd.read_csv(csv_path)
        merged = merge_read_types(df)

        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        try:
            merged.to_csv(tmp_out, index=False)
            tmp_out.replace(out_path)
        except Exception:
            tmp_out.unlink(missing_ok=True)
            raise

        return True, f"OK ({len(df):,} filas -> {len(merged):,} filas)"
    except Exception as e:
        return False, f"ERROR: {e}"


def main() -> None:
    default_path = Path(__file__).resolve().parent.parent / "Elec-tariffs.ie"

    parser = argparse.ArgumentParser(
        description="Combina timestamps repetidos separando Active Import/Export"
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=default_path,
        help="archivo .csv o carpeta a procesar (por defecto: ../Elec-tariffs.ie)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="directorio de salida (por defecto: modificar en sitio)",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="reprocesar archivos que ya tienen las columnas",
    )
    args = parser.parse_args()

    if not args.path.exists():
        parser.error(f"No existe la ruta '{args.path}'")

    if args.path.is_file():
        files = [args.path]
    else:
        files = sorted(f for f in args.path.rglob("*.csv") if not f.name.startswith("._"))

    if not files:
        print(f"No se encontraron archivos .csv en '{args.path}'.")
        return

    print(f"Se encontraron {len(files)} archivo(s) CSV.\n")
    ok = errors = 0
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name} ... ", end="", flush=True)
        success, msg = process_file(path, args.output_dir, args.force)
        print(msg, flush=True)
        ok += success
        errors += not success

    print(f"\nFinalizado: {ok} procesados con éxito, {errors} omitidos/con errores.")


if __name__ == "__main__":
    main()
