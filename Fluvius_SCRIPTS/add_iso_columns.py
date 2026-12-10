"""Traduce el CSV de Fluvius al inglés y añade columnas ISO/temporales.

El dataset original (https://opendata.fluvius.be) está en neerlandés. Este
script renombra las columnas al inglés, traduce los valores categóricos
conocidos (por ejemplo ``Residentieel`` -> ``Residential``) y añade
``weekday``, ``iso_week``, ``iso_year``, ``hora`` y ``minutos`` a partir de
``Datum_Startuur`` (la hora de inicio del intervalo de 15 minutos).

Equivalencias de columnas:
    EAN_ID                          -> id
    Datum                           -> date
    Datum_Startuur                  -> timestamp
    Volume_Afname_KWh               -> offtake_kwh      (consumo de la red)
    Volume_Injectie_KWh             -> injection_kwh    (inyección a la red)
    Warmtepomp_Indicator            -> heat_pump_indicator
    Elektrisch_Voertuig_Indicator   -> electric_vehicle_indicator
    PV_Installatie_Indicator        -> pv_installation_indicator
    Contract_Categorie              -> contract_category

Ejemplo:
  python3 add_iso_columns.py ../Fluvius -o salida -w 8 -f
  # ruta        : CSV o carpeta a procesar (por defecto: ../Fluvius)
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

RAW_TIME_COL = "Datum_Startuur"
RAW_ID_COL = "EAN_ID"
RAW_OFFTAKE_COL = "Volume_Afname_KWh"
RAW_INJECTION_COL = "Volume_Injectie_KWh"
RAW_CATEGORY_COL = "Contract_Categorie"

# Columnas neerlandesas -> columnas inglesas.
COLUMN_MAP = {
    "EAN_ID": "id",
    "Datum": "date",
    "Datum_Startuur": "timestamp",
    "Volume_Afname_KWh": "offtake_kwh",
    "Volume_Injectie_KWh": "injection_kwh",
    "Warmtepomp_Indicator": "heat_pump_indicator",
    "Elektrisch_Voertuig_Indicator": "electric_vehicle_indicator",
    "PV_Installatie_Indicator": "pv_installation_indicator",
    "Contract_Categorie": "contract_category",
}
COLUMN_MAP_CI = {key.lower(): value for key, value in COLUMN_MAP.items()}

# Valores neerlandeses -> valores ingleses (solo para columnas categóricas).
VALUE_MAP = {
    "contract_category": {
        "Residentieel": "Residential",
        "Niet-residentieel": "Non-residential",
        "Niet residentieel": "Non-residential",
        "Professioneel": "Professional",
        "Kleinverbruik": "Small consumption",
        "Klein verbruik": "Small consumption",
    },
}

OUT_COLUMNS = [
    "id",
    "date",
    "timestamp",
    "offtake_kwh",
    "injection_kwh",
    "heat_pump_indicator",
    "electric_vehicle_indicator",
    "pv_installation_indicator",
    "contract_category",
    "weekday",
    "iso_week",
    "iso_year",
    "hora",
    "minutos",
]
NEW_COLUMNS = ["weekday", "iso_week", "iso_year", "hora", "minutos"]


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(path))]


def translate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renombra las columnas neerlandesas (sin distinguir mayúsculas)."""
    rename = {}
    for col in df.columns:
        stripped = col.strip()
        rename[col] = COLUMN_MAP_CI.get(stripped.lower(), stripped)
    return df.rename(columns=rename)


def translate_values(df: pd.DataFrame) -> pd.DataFrame:
    """Traduce los valores categóricos neerlandeses que conozcamos."""
    for column, mapping in VALUE_MAP.items():
        if column in df.columns:
            values = df[column].astype("string").str.strip()
            df[column] = values.replace(mapping)
    return df


def parse_timestamp(series: pd.Series) -> pd.Series:
    """Parsea la hora de inicio manteniendo la hora natural (sin cambiar de TZ).

    El CSV trae valores como ``2024-01-01T00:00:00.000Z``. Se elimina la ``Z``
    para no desplazar la hora al convertirla a hora local.
    """
    raw = series.astype("string").str.strip().str.replace("Z", "", regex=False)
    return pd.to_datetime(raw, errors="coerce", utc=False)


def add_temporal_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = translate_columns(df)
    df = translate_values(df)

    if "timestamp" not in df.columns:
        raise ValueError(f"No se encontró la columna '{RAW_TIME_COL}/timestamp'")

    dt_local = parse_timestamp(df["timestamp"])

    # Normalizar los volúmenes (pueden venir como '0E-8' o vacíos).
    for column in ("offtake_kwh", "injection_kwh"):
        if column in df.columns:
            value = df[column].astype("string").str.strip()
            value = value.replace({"": pd.NA, "Null": pd.NA, "NULL": pd.NA, "null": pd.NA})
            df[column] = pd.to_numeric(value, errors="coerce")

    valid = dt_local.notna()
    if not valid.all():
        df = df.loc[valid].copy()
        dt_local = dt_local.loc[valid]
    else:
        df = df.copy()

    # Timestamp estándar sin zona horaria, como en el resto del pipeline.
    df["timestamp"] = dt_local.dt.strftime("%Y-%m-%d %H:%M:%S")

    iso = dt_local.dt.isocalendar()
    df["weekday"] = iso["day"].astype("int64")
    df["iso_week"] = iso["week"].astype("int64")
    df["iso_year"] = iso["year"].astype("int64")
    df["hora"] = dt_local.dt.hour.astype("int64")
    df["minutos"] = dt_local.dt.minute.astype("int64")

    # Orden estándar de columnas; conservar extras al final.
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

        if RAW_TIME_COL not in header and "timestamp" not in header.lower():
            return False, "Omitido (sin columna Datum_Startuur/timestamp)"

        already_processed = (
            all(col in header for col in NEW_COLUMNS)
            and "timestamp" in header.lower()
            and "offtake_kwh" in header.lower()
            and "injection_kwh" in header.lower()
        )
        if already_processed and not force and output_dir is None:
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
        description="Traduce Fluvius al inglés y añade columnas temporales e ISO"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent / "Fluvius"),
        help="Ruta al archivo .csv o directorio a procesar (por defecto: ../Fluvius)",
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
