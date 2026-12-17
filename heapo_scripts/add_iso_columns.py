"""Normaliza los CSV de HEAPO (15 min) y añade columnas ISO/temporales.

El dataset original (HEAPO smart_meter_data/15min) viene en CSV separado por
`;` con columnas:
    Household_ID, AffectsTimePoint, Group, Timestamp,
    kWh_received_Total, kWh_received_HeatPump, kWh_received_Other

Este script:
  - renombra columnas al esquema común del pipeline,
  - convierte ``Timestamp`` (UTC, con ``+00:00``) a ``timestamp`` naive
    (``YYYY-MM-DD HH:MM:SS``) conservando la hora UTC,
  - calcula ``value_kwh``: usa ``kWh_received_Total`` cuando existe; si falta
    pero hay componentes, usa la suma de ``kWh_received_HeatPump`` y/o
    ``kWh_received_Other`` (tratando el componente ausente como 0),
  - añade ``weekday``, ``iso_week``, ``iso_year``, ``hora`` y ``minutos``,
  - conserva las columnas originales útiles (group, affects_timepoint,
    heat_pump_kwh, other_kwh) y comprueba que cada archivo tenga un solo id.

Ejemplo:
  python3 add_iso_columns.py ../heapo/smart_meter_data/15min -o salida -w 8 -f
  # ruta      : CSV o carpeta a procesar (por defecto: ../heapo/smart_meter_data/15min)
  # -o salida : directorio de destino (por defecto: en sitio)
  # -w 8      : procesos en paralelo (por defecto: 4)
  # -f        : reprocesar aunque ya tenga las columnas
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

RAW_ID_COL = "Household_ID"
RAW_TIME_COL = "Timestamp"
RAW_TOTAL_COL = "kWh_received_Total"
RAW_HP_COL = "kWh_received_HeatPump"
RAW_OTHER_COL = "kWh_received_Other"
RAW_GROUP_COL = "Group"
RAW_AFFECTS_COL = "AffectsTimePoint"

ID_COL = "id"
TIME_COL = "timestamp"
VALUE_COL = "value_kwh"
HP_COL = "heat_pump_kwh"
OTHER_COL = "other_kwh"
GROUP_COL = "group"
AFFECTS_COL = "affects_timepoint"

NEW_COLUMNS = ["weekday", "iso_week", "iso_year", "hora", "minutos"]
CHUNK_SIZE = 250_000
DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "heapo" / "smart_meter_data" / "15min"
)


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(path))]


def parse_timestamp(series: pd.Series) -> pd.Series:
    """Parsea timestamps UTC (+00:00) conservando la hora UTC como naive."""
    raw = series.astype("string").str.strip().str.replace("Z", "+00:00", regex=False)
    # Quitar offset UTC para quedarnos con la hora de reloj UTC.
    raw = raw.str.replace(r"([+-]\d{2}:\d{2})$", "", regex=True)
    return pd.to_datetime(raw, errors="coerce", utc=False)


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        RAW_ID_COL: ID_COL,
        RAW_TIME_COL: TIME_COL,
        RAW_TOTAL_COL: VALUE_COL,
        RAW_HP_COL: HP_COL,
        RAW_OTHER_COL: OTHER_COL,
        RAW_GROUP_COL: GROUP_COL,
        RAW_AFFECTS_COL: AFFECTS_COL,
    }
    out = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    # Normalizar también si vienen ya en minúsculas/variantes.
    lower_map = {c.lower(): c for c in out.columns}
    aliases = {
        "household_id": ID_COL,
        "timestamp": TIME_COL,
        "kwh_received_total": VALUE_COL,
        "kwh_received_heatpump": HP_COL,
        "kwh_received_other": OTHER_COL,
        "group": GROUP_COL,
        "affectstimepoint": AFFECTS_COL,
    }
    for src, dst in aliases.items():
        if dst not in out.columns and src in lower_map:
            out = out.rename(columns={lower_map[src]: dst})
    return out


def compute_value_kwh(df: pd.DataFrame) -> pd.Series:
    """Total si existe; si no, suma de componentes disponibles."""
    total = to_numeric(df[VALUE_COL]) if VALUE_COL in df.columns else pd.Series(pd.NA, index=df.index, dtype="Float64")
    hp = to_numeric(df[HP_COL]) if HP_COL in df.columns else pd.Series(pd.NA, index=df.index, dtype="Float64")
    other = to_numeric(df[OTHER_COL]) if OTHER_COL in df.columns else pd.Series(pd.NA, index=df.index, dtype="Float64")

    # Suma de componentes: solo cuando hay al menos un componente presente.
    has_component = hp.notna() | other.notna()
    component_sum = hp.fillna(0) + other.fillna(0)
    component_sum = component_sum.where(has_component)

    value = total.where(total.notna(), component_sum)
    return value


def add_temporal_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    if TIME_COL not in df.columns:
        raise ValueError(f"No se encontró la columna '{TIME_COL}' (ni '{RAW_TIME_COL}')")

    ts = parse_timestamp(df[TIME_COL])
    valid = ts.notna()
    if not valid.all():
        df = df.loc[valid].copy()
        ts = ts.loc[valid]
    else:
        df = df.copy()

    df[TIME_COL] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")

    # Asegurar columnas numéricas de componentes.
    for col in (HP_COL, OTHER_COL):
        if col in df.columns:
            df[col] = to_numeric(df[col])
        else:
            df[col] = pd.Series(pd.NA, index=df.index, dtype="Float64")

    df[VALUE_COL] = compute_value_kwh(df)

    iso = ts.dt.isocalendar()
    df["weekday"] = iso["day"].astype("int64")
    df["iso_week"] = iso["week"].astype("int64")
    df["iso_year"] = iso["year"].astype("int64")
    df["hora"] = ts.dt.hour.astype("int64")
    df["minutos"] = ts.dt.minute.astype("int64")

    # Orden de columnas: esquema común + extras + temporales.
    preferred = [ID_COL, TIME_COL, VALUE_COL, HP_COL, OTHER_COL, GROUP_COL, AFFECTS_COL]
    ordered = [c for c in preferred if c in df.columns]
    ordered += [c for c in df.columns if c not in ordered and c not in NEW_COLUMNS]
    ordered += [c for c in NEW_COLUMNS if c in df.columns]
    return df[ordered]


def process_file(csv_path: Path, output_dir: Path | None = None, force: bool = False) -> tuple[bool, str]:
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / csv_path.name
    else:
        out_path = csv_path

    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fp:
            header = fp.readline()

        if RAW_TIME_COL not in header and TIME_COL not in header and "timestamp" not in header.lower():
            return False, "Omitido (sin columna de timestamp)"

        if all(col in header for col in NEW_COLUMNS) and VALUE_COL in header and not force and output_dir is None:
            return True, "Ya procesado (omitido)"

        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        first_chunk = True
        total_rows = 0
        bad_rows = 0
        user_ids: set[str] = set()

        for chunk in pd.read_csv(
            csv_path,
            sep=";",
            chunksize=CHUNK_SIZE,
            dtype=str,
            keep_default_na=False,
        ):
            before = len(chunk)
            chunk = normalize_columns(chunk)
            if ID_COL in chunk.columns:
                user_ids.update(str(v).strip() for v in chunk[ID_COL].dropna().unique() if str(v).strip())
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
        if user_ids:
            if len(user_ids) == 1:
                msg += f", id {next(iter(user_ids))}"
            else:
                muestra = ", ".join(sorted(user_ids)[:5])
                msg += f", AVISO: {len(user_ids)} ids ({muestra})"
        msg += ")"
        return True, msg
    except Exception as e:
        if "tmp_out" in locals() and tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False, f"ERROR: {e}"


def _worker(args: tuple[Path, Path | None, bool]) -> tuple[bool, str]:
    csv_path, output_dir, force = args
    return process_file(csv_path, output_dir, force)


def find_csv_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        (
            path
            for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak"))
            and "__MACOSX" not in path.parts
        ),
        key=natural_sort_key,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normaliza CSV de HEAPO y añade columnas ISO/temporales"
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_PATH,
        help=f"Archivo .csv o carpeta a procesar (por defecto: {DEFAULT_PATH})",
    )
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Directorio de destino")
    parser.add_argument("-w", "--workers", type=int, default=4, help="Procesos en paralelo (por defecto: 4)")
    parser.add_argument("-f", "--force", action="store_true", help="Forzar reprocesamiento")
    args = parser.parse_args()

    target_path = args.path
    output_dir = args.output_dir

    if not target_path.exists():
        print(f"Error: no existe {target_path}", file=sys.stderr)
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.", file=sys.stderr)
        return 1

    if target_path.is_file():
        csv_files = [target_path]
    elif target_path.is_dir():
        csv_files = find_csv_files(target_path)
        if not csv_files:
            print(f"No se encontraron archivos .csv en {target_path}")
            return 0
    else:
        print(f"Error: ruta no válida: {target_path}", file=sys.stderr)
        return 1

    print(
        f"Procesando {len(csv_files)} archivo(s) con {args.workers} proceso(s)...",
        flush=True,
    )
    if output_dir:
        print(f"Salida: {output_dir}", flush=True)

    ok_count = 0
    fail_count = 0
    tasks = [(f, output_dir, args.force) for f in csv_files]

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, (csv_file, (success, msg)) in enumerate(
            zip(csv_files, executor.map(_worker, tasks)), 1
        ):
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
