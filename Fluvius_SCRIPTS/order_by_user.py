"""Agrupa los CSV de Fluvius en un fichero por EAN (id).

Los CSV de Fluvius traen las columnas en neerlandés. Este script las traduce
al inglés antes de agrupar, de modo que los ficheros de ``ordered_files`` ya
tienen el esquema estándar (``id``, ``timestamp``, ``offtake_kwh``, etc.).
También acepta CSV que ya estén en inglés (por ejemplo, si ya se ejecutó
``add_iso_columns.py``).

Fluvius usa la hora local de Bélgica: al atrasar el reloj en otoño hay dos
filas con el mismo timestamp local. Se conservan ambas y el orden estable
mantiene primero la hora de verano (CEST) y después la de invierno (CET).

Equivalencias de columnas:
    EAN_ID                          -> id
    Datum                           -> date
    Datum_Startuur                  -> timestamp
    Volume_Afname_KWh               -> offtake_kwh
    Volume_Injectie_KWh             -> injection_kwh
    Warmtepomp_Indicator            -> heat_pump_indicator
    Elektrisch_Voertuig_Indicator   -> electric_vehicle_indicator
    PV_Installatie_Indicator        -> pv_installation_indicator
    Contract_Categorie              -> contract_category

Ejemplo:
  python3 order_by_user.py ../Fluvius -o ordered_files --force
  # ruta        : CSV o carpeta a procesar (por defecto: ../Fluvius)
  # -o salida   : carpeta de salida (por defecto: <ruta>/ordered_files)
  # --limit-files N : solo los primeros N ficheros, para pruebas
  # --user-id X : regenerar solo este id
  # -f, --force : rehacer ficheros existentes
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


DEFAULT_PATH = Path(__file__).resolve().parent.parent / "Fluvius"
OUTPUT_DIR_NAME = "ordered_files"
ID_COL = "id"
TIME_COL = "timestamp"
CHUNK_ROWS = 250_000
EXCLUDED_DIRS = {
    "ordered_files",
    "locf_files",
    "fixed_timestamps",
    "summary",
    "__MACOSX",
    "__pycache__",
}
SAFE_ID = re.compile(r"[A-Za-z0-9_.-]+")
STALE_TMP = re.compile(r"\.[A-Za-z0-9_.-]+\.\d+\.(?:s\.)?tmp")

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


def natural_sort_key(path: Path) -> list[int | str]:
    """Ordena números de forma natural: 1, 2, 10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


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


def normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Traduce columnas/valores y limpia los campos clave."""
    chunk = translate_columns(chunk)
    chunk = translate_values(chunk)
    if ID_COL not in chunk.columns:
        raise ValueError(f"La columna '{ID_COL}' no está en el CSV")
    chunk[ID_COL] = chunk[ID_COL].astype("string").str.strip()
    if TIME_COL in chunk.columns:
        chunk[TIME_COL] = chunk[TIME_COL].astype("string").str.strip()
    return chunk


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parsea la hora de inicio manteniendo la hora natural (sin cambiar de TZ)."""
    text = series.astype("string").str.strip().str.replace("Z", "", regex=False)
    return pd.to_datetime(text, errors="coerce", utc=False)


def find_csv_files(
    target: Path, output_dir: Path, limit: int | None = None,
) -> list[Path]:
    """Devuelve los CSV reales, sin temporales, ocultos ni carpetas de salida."""
    output_resolved = output_dir.resolve()
    candidates = [target] if target.is_file() else list(target.rglob("*.csv"))
    files = []
    for path in candidates:
        if path.suffix.lower() != ".csv":
            continue
        if path.name.startswith(("._", ".")):
            continue
        if path.name.endswith((".tmp", ".bak", ".iso_years.csv")):
            continue
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if output_resolved in path.resolve().parents:
            continue
        files.append(path)
    files.sort(key=lambda p: natural_sort_key(str(p)))
    return files[:limit] if limit is not None else files


def consecutive_user_groups(
    chunk: pd.DataFrame,
) -> Iterator[tuple[str, int, int]]:
    """Devuelve (id, inicio, fin) de cada bloque consecutivo de filas."""
    ids = chunk[ID_COL].to_numpy(dtype=object)
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(ids)]
    for start, end in zip(starts, ends):
        yield str(ids[start]), int(start), int(end)


def sort_temp_to(temp_path: Path, final_path: Path) -> None:
    """Ordena un temporal por timestamp y lo publica como fichero final."""
    df = pd.read_csv(temp_path, dtype=str, keep_default_na=False)
    if TIME_COL in df.columns:
        parsed = parse_timestamps(df[TIME_COL])
        df = (
            df.assign(_sort_ts=parsed)
            .sort_values("_sort_ts", kind="mergesort", na_position="last")
            .drop(columns="_sort_ts")
        )
    sorted_tmp = temp_path.with_name(temp_path.stem + ".s.tmp")
    try:
        df.to_csv(sorted_tmp, index=False, lineterminator="\n")
        sorted_tmp.replace(final_path)
    except BaseException:
        sorted_tmp.unlink(missing_ok=True)
        raise


class UserWriters:
    """Escribe un temporal por id y los publica ordenados al final."""

    def __init__(self, output_dir: Path, pid: int, skip_users: set[str]):
        self.output_dir = output_dir
        self.pid = pid
        self.skip_users = skip_users
        self.header: list[str] | None = None
        self.written_users: set[str] = set()
        self.skipped_users: set[str] = set()
        self.invalid_users: set[str] = set()

    def _temp_path(self, user_id: str) -> Path:
        return self.output_dir / f".{user_id}.{self.pid}.tmp"

    def write_group(self, user_id: str, group: pd.DataFrame) -> None:
        if not SAFE_ID.fullmatch(user_id):
            self.invalid_users.add(user_id)
            return
        if user_id in self.skip_users:
            self.skipped_users.add(user_id)
            return

        path = self._temp_path(user_id)
        if user_id in self.written_users:
            group.to_csv(
                path, mode="a", header=False, index=False, lineterminator="\n"
            )
        else:
            group.to_csv(
                path, mode="w", header=True, index=False, lineterminator="\n"
            )
            self.written_users.add(user_id)

    def commit(self) -> None:
        """Cierra y publica los temporales ordenados por timestamp."""
        for user_id in self.written_users:
            temp = self._temp_path(user_id)
            final = self.output_dir / f"{user_id}.csv"
            try:
                sort_temp_to(temp, final)
            finally:
                temp.unlink(missing_ok=True)

    def abort(self) -> None:
        """Borra los temporales si falla la ejecución."""
        for user_id in self.written_users:
            self._temp_path(user_id).unlink(missing_ok=True)


def process_file(path: Path, writers: UserWriters, chunk_rows: int) -> int:
    """Lee un CSV por bloques y reparte las filas por id."""
    rows_read = 0
    for chunk in pd.read_csv(
        path,
        chunksize=chunk_rows,
        dtype=str,
        keep_default_na=False,
        memory_map=True,
    ):
        rows_read += len(chunk)
        chunk = normalize_chunk(chunk)
        if writers.header is None:
            writers.header = list(chunk.columns)
            for column in (ID_COL, TIME_COL):
                if column not in writers.header:
                    raise ValueError(
                        f"La columna '{column}' no está en '{path}' (tras traducir)"
                    )
        # Alinear columnas al header establecido.
        for column in writers.header:
            if column not in chunk.columns:
                chunk[column] = ""
        extra = [column for column in chunk.columns if column not in writers.header]
        if extra:
            writers.header.extend(extra)
        chunk = chunk[writers.header]

        for user_id, start, end in consecutive_user_groups(chunk):
            writers.write_group(user_id, chunk.iloc[start:end])
    return rows_read


def prepare_output(
    output_dir: Path, force: bool, regenerate_user: str | None = None,
) -> tuple[int, set[str]]:
    """Prepara la salida y devuelve el pid y los usuarios a omitir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    stale = [p for p in output_dir.glob(".*.tmp") if STALE_TMP.fullmatch(p.name)]
    for path in stale:
        path.unlink(missing_ok=True)

    pid = os.getpid()
    skip_users = set() if force else {p.stem for p in output_dir.glob("*.csv")}
    if regenerate_user:
        skip_users.discard(regenerate_user)
    if skip_users and not regenerate_user:
        word = "fichero" if len(skip_users) == 1 else "ficheros"
        print(
            f"Aviso: {len(skip_users):,} {word} de usuario ya existen y se omitirán. "
            "Usa --force para rehacerlos.",
            flush=True,
        )
    return pid, skip_users


def candidate_files_for_user(files: list[Path], user_id: str) -> list[Path]:
    """Ficheros que contienen al id, usando grep para no leerlos enteros."""
    pattern = "^" + re.escape(user_id) + ","
    found = []
    for path in files:
        result = subprocess.run(
            ["grep", "-q", "-E", pattern, str(path)],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            found.append(path)
    return found


def regenerate_user(
    files: list[Path], output_dir: Path, user_id: str, chunk_rows: int, pid: int,
) -> int:
    """Rehace solo el fichero de un usuario a partir de los CSV de entrada."""
    candidates = candidate_files_for_user(files, user_id)
    if not candidates:
        print(f"Error: el usuario {user_id} no aparece en los CSV de entrada.")
        return 1

    temp = output_dir / f".{user_id}.{pid}.tmp"
    header: list[str] | None = None
    rows = 0
    started = time.monotonic()

    try:
        for path in candidates:
            for chunk in pd.read_csv(
                path,
                chunksize=chunk_rows,
                dtype=str,
                keep_default_na=False,
                memory_map=True,
            ):
                chunk = normalize_chunk(chunk)
                if header is None:
                    header = list(chunk.columns)
                for column in header:
                    if column not in chunk.columns:
                        chunk[column] = ""
                chunk = chunk[chunk[ID_COL] == user_id][header]
                if chunk.empty:
                    continue
                chunk.to_csv(
                    temp,
                    mode="w" if rows == 0 else "a",
                    header=rows == 0,
                    index=False,
                    lineterminator="\n",
                )
                rows += len(chunk)

        if rows == 0:
            temp.unlink(missing_ok=True)
            print(f"Error: el usuario {user_id} no tiene filas válidas.")
            return 1

        sort_temp_to(temp, output_dir / f"{user_id}.csv")
        temp.unlink(missing_ok=True)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise

    print(
        f"\nFinalizado: {user_id}.csv en '{output_dir}', {rows:,} filas de "
        f"{len(candidates)} fichero(s), {time.monotonic() - started:.0f}s."
    )
    return 0


def run(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"Error: la ruta de entrada '{target}' no existe.")
        return 1
    if args.chunk_rows < 1:
        print("Error: --chunk-rows debe ser mayor que 0.")
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.")
        return 1
    if args.user_id is not None and not SAFE_ID.fullmatch(args.user_id):
        print(f"Error: el id '{args.user_id}' no es válido.")
        return 1

    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else (target if target.is_dir() else target.parent) / OUTPUT_DIR_NAME
    )
    files = find_csv_files(target, output_dir, args.limit_files)
    if not files:
        print(f"No se encontraron ficheros .csv en '{target}'.")
        return 1

    pid, skip_users = prepare_output(output_dir, args.force, args.user_id)
    print(f"Ficheros CSV a procesar: {len(files):,} desde '{target}'.", flush=True)

    if args.user_id:
        print(f"Regenerando solo el usuario {args.user_id}.", flush=True)
        return regenerate_user(files, output_dir, args.user_id, args.chunk_rows, pid)

    writers = UserWriters(output_dir, pid, skip_users)
    total_rows = 0
    started = time.monotonic()

    try:
        for index, path in enumerate(files, 1):
            total_rows += process_file(path, writers, args.chunk_rows)
            elapsed = time.monotonic() - started
            print(
                f"[{index}/{len(files)}] {path.name} | {total_rows:,} filas leídas | "
                f"{len(writers.written_users):,} usuarios | {elapsed:.0f}s",
                flush=True,
            )
        writers.commit()
    except BaseException:
        writers.abort()
        raise

    files_word = "fichero" if len(files) == 1 else "ficheros"
    users_word = "fichero" if len(writers.written_users) == 1 else "ficheros"
    print(
        f"\nFinalizado: {len(writers.written_users):,} {users_word} de usuario en "
        f"'{output_dir}', {total_rows:,} filas de {len(files):,} {files_word}. "
        f"{len(writers.skipped_users):,} usuarios ya existentes omitidos, "
        f"{len(writers.invalid_users):,} ids no válidos, "
        f"{time.monotonic() - started:.0f}s."
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agrupa los CSV de Fluvius en un CSV por EAN (id)"
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_PATH,
        help=f"CSV o carpeta a procesar (por defecto: {DEFAULT_PATH})",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="Carpeta de salida (por defecto: <ruta>/ordered_files)",
    )
    parser.add_argument(
        "--chunk-rows", type=int, default=CHUNK_ROWS,
        help=f"Filas por bloque (por defecto: {CHUNK_ROWS:,})",
    )
    parser.add_argument(
        "--limit-files", type=int, default=None,
        help="Procesar solo los primeros N ficheros. Para pruebas",
    )
    parser.add_argument(
        "--user-id", default=None,
        help="Regenerar solo este id",
    )
    parser.add_argument(
        "-f", "--force", action="store_true",
        help="Rehacer ficheros de usuario existentes",
    )
    return parser.parse_args(argv)


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
