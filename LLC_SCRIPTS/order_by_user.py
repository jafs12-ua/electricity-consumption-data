"""Agrupa el CSV de London Low Carbon (LLC/LCL) en un fichero por id."""

# Ejemplo:
#   python3 order_by_user.py ../LLC/CC_LCL-FullData.csv -o ordered_files --force
#   # ruta        : CSV o carpeta a procesar (por defecto: ../LLC)
#   # -o salida   : carpeta de salida (por defecto: <ruta>/ordered_files)
#   # --limit-files N : solo los primeros N ficheros, para pruebas
#   # --user-id X : regenerar solo este id
#   # -f, --force : rehacer ficheros existentes

import argparse
import csv
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "LLC"
ID_COL = "id"
TIME_COL = "timestamp"
CHUNK_ROWS = 500_000
MAX_OPEN = 128
EXCLUDED_DIRS = {"ordered_files", "locf_files", "summary", "__pycache__", "__MACOSX"}
SAFE_ID = re.compile(r"[A-Za-z0-9_.-]+")
STALE_TMP = re.compile(r"\.[A-Za-z0-9_.-]+\.\d+\.(?:s\.)?tmp")


def natural_key(value: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(value))]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agrupa los CSV de LLC en un CSV por id")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH, help="CSV o carpeta a procesar")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Carpeta de salida")
    parser.add_argument("--limit-files", type=int, default=None, help="Procesar solo los primeros N ficheros")
    parser.add_argument("--user-id", default=None, help="Regenerar solo este id")
    parser.add_argument("-f", "--force", action="store_true", help="Rehacer ficheros existentes")
    return parser.parse_args(argv)


def find_csv_files(target: Path, output_dir: Path, limit: int | None = None) -> list[Path]:
    output_dir = output_dir.resolve()
    candidates = [target] if target.is_file() else list(target.rglob("*.csv"))
    files = []
    for path in candidates:
        if path.suffix.lower() != ".csv":
            continue
        if path.name.startswith(("._", ".")):
            continue
        if path.name.endswith((".tmp", ".bak")):
            continue
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if output_dir in path.resolve().parents:
            continue
        files.append(path)
    files.sort(key=lambda p: natural_key(str(p)))
    return files[:limit] if limit is not None else files


def read_header(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8", errors="ignore") as fp:
        return next(csv.reader(fp), []) or []


def normalize_header(header: list[str]) -> list[str]:
    out = []
    for col in header:
        s = col.strip()
        if s == "LCLid":
            out.append("id")
        elif s == "DateTime":
            out.append("timestamp")
        elif s.lower().startswith("kwh/hh"):
            out.append("value_kwh")
        else:
            out.append(s)
    return out


def consecutive_user_groups(chunk: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    ids = chunk[ID_COL].to_numpy(dtype=object)
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(ids)]
    rows = chunk.to_numpy(dtype=object)
    for start, end in zip(starts, ends):
        yield str(ids[start]), rows[start:end]


def sort_by_timestamp(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    timestamps = df[TIME_COL].astype("string").str.strip()
    parsed = pd.to_datetime(timestamps, errors="coerce")
    invalid_dates = int(parsed.isna().sum() - timestamps.eq("").sum())
    invalid_dates = max(invalid_dates, 0)
    df = df.assign(_sort_timestamp=parsed).sort_values(
        "_sort_timestamp", kind="mergesort", na_position="last"
    )
    return df.drop(columns="_sort_timestamp"), invalid_dates


class UserWriters:
    def __init__(self, output_dir: Path, pid: int, skip_users: set[str]):
        self.output_dir = output_dir
        self.pid = pid
        self.skip_users = skip_users
        self.header: list[str] | None = None
        self.handles: OrderedDict[str, object] = OrderedDict()
        self.csv_writers: dict[str, csv.writer] = {}
        self.written_users: set[str] = set()
        self.skipped_users: set[str] = set()
        self.invalid_users: set[str] = set()
        self.max_open = MAX_OPEN

    def _temp_path(self, user_id: str) -> Path:
        return self.output_dir / f".{user_id}.{self.pid}.tmp"

    def _sorted_path(self, user_id: str) -> Path:
        return self.output_dir / f".{user_id}.{self.pid}.s.tmp"

    def _open(self, user_id: str):
        path = self._temp_path(user_id)
        if user_id in self.written_users:
            fp = open(path, "a", newline="", encoding="utf-8")
        else:
            fp = open(path, "w", newline="", encoding="utf-8")
            fp.write(",".join(self.header or []) + "\n")
            self.written_users.add(user_id)
        self.handles[user_id] = fp
        return fp

    def write_group(self, user_id: str, rows: np.ndarray) -> None:
        if not SAFE_ID.fullmatch(user_id):
            self.invalid_users.add(user_id)
            return
        if user_id in self.skip_users:
            self.skipped_users.add(user_id)
            return
        fp = self.handles.get(user_id)
        if fp is None:
            if len(self.handles) >= self.max_open:
                evicted, old_fp = self.handles.popitem(last=False)
                old_fp.close()
                self.csv_writers.pop(evicted, None)
            fp = self._open(user_id)
        else:
            self.handles.move_to_end(user_id)

        separators = len(self.header or []) - 1
        for row in rows:
            line = ",".join(row)
            if line.count(",") == separators and '"' not in line and "\n" not in line and "\r" not in line:
                fp.write(line)
                fp.write("\n")
            else:
                writer = self.csv_writers.get(user_id)
                if writer is None:
                    writer = csv.writer(fp, lineterminator="\n")
                    self.csv_writers[user_id] = writer
                writer.writerow(row)

    def close_handles(self) -> None:
        for fp in self.handles.values():
            fp.close()
        self.handles.clear()
        self.csv_writers.clear()

    def commit(self) -> int:
        self.close_handles()
        total_bad_dates = 0
        for user_id in self.written_users:
            raw = self._temp_path(user_id)
            sorted_tmp = self._sorted_path(user_id)
            try:
                df = pd.read_csv(raw, dtype=str, keep_default_na=False)
                if TIME_COL in df.columns:
                    df, bad_dates = sort_by_timestamp(df)
                    total_bad_dates += bad_dates
                df.to_csv(sorted_tmp, index=False, lineterminator="\n")
                sorted_tmp.replace(self.output_dir / f"{user_id}.csv")
            except BaseException:
                sorted_tmp.unlink(missing_ok=True)
                raise
            finally:
                raw.unlink(missing_ok=True)
        return total_bad_dates

    def abort(self) -> None:
        self.close_handles()
        for user_id in self.written_users:
            self._temp_path(user_id).unlink(missing_ok=True)
            self._sorted_path(user_id).unlink(missing_ok=True)


def normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.rename(columns={c: normalize_header([c])[0] for c in chunk.columns})
    if ID_COL not in chunk.columns:
        raise ValueError(f"La columna '{ID_COL}' no está en el CSV")
    # Limpieza mínima para valor si viene raw
    if "value_kwh" in chunk.columns:
        v = chunk["value_kwh"].astype("string").str.strip()
        v = v.replace({"Null": "", "NULL": "", "null": ""})
        chunk["value_kwh"] = v
    if TIME_COL in chunk.columns:
        chunk[TIME_COL] = chunk[TIME_COL].astype("string").str.strip()
    chunk[ID_COL] = chunk[ID_COL].astype("string").str.strip()
    return chunk


def process_file(path: Path, writers: UserWriters, only_user: str | None) -> int:
    rows_read = 0
    for chunk in pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_ROWS,
        memory_map=True,
    ):
        chunk = normalize_chunk(chunk)
        rows_read += len(chunk)
        if writers.header is None:
            writers.header = list(chunk.columns)
        # Alinear columnas al header establecido
        for col in writers.header:
            if col not in chunk.columns:
                chunk[col] = ""
        extra = [c for c in chunk.columns if c not in writers.header]
        if extra:
            writers.header.extend(extra)
        chunk = chunk[writers.header]
        if only_user is not None:
            chunk = chunk[chunk[ID_COL] == only_user]
            if chunk.empty:
                continue
        for user_id, rows in consecutive_user_groups(chunk):
            writers.write_group(user_id, rows)
    return rows_read


def find_user_files(files: list[Path], user_id: str) -> list[Path]:
    found = []
    for path in files:
        for chunk in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS):
            chunk = normalize_chunk(chunk)
            if (chunk[ID_COL] == user_id).any():
                found.append(path)
                break
    return found


def prepare_output(output_dir: Path, force: bool, regenerate_user: str | None = None) -> tuple[int, set[str]]:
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
            f"Aviso: {len(skip_users):,} {word} de usuario ya existen y se omitirán. Usa --force para rehacerlos.",
            flush=True,
        )
    return pid, skip_users


def run(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"Error: la ruta de entrada '{target}' no existe.")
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
        else (target if target.is_dir() else target.parent) / "ordered_files"
    )
    files = find_csv_files(target, output_dir, args.limit_files)
    if not files:
        print(f"No se encontraron ficheros .csv en '{target}'.")
        return 1

    header = normalize_header(read_header(files[0]))
    for column in (ID_COL, TIME_COL):
        if column not in header:
            print(f"Error: la columna '{column}' no está en '{files[0]}' (tras normalizar).")
            return 1

    if args.user_id:
        files = find_user_files(files, args.user_id)
        if not files:
            print(f"Error: el usuario {args.user_id} no aparece en los CSV de entrada.")
            return 1
        print(f"Regenerando solo el usuario {args.user_id}.", flush=True)

    print(f"Ficheros CSV a procesar: {len(files):,} desde '{target}'.", flush=True)
    pid, skip_users = prepare_output(output_dir, args.force, args.user_id)
    writers = UserWriters(output_dir, pid, skip_users)
    total_rows = 0
    started = time.monotonic()

    try:
        for index, path in enumerate(files, 1):
            total_rows += process_file(path, writers, args.user_id)
            elapsed = time.monotonic() - started
            print(
                f"[{index}/{len(files)}] {path.name} | {total_rows:,} filas leídas | "
                f"{len(writers.written_users):,} usuarios | {elapsed:.0f}s",
                flush=True,
            )
        total_bad_dates = writers.commit()
    except BaseException:
        writers.abort()
        raise

    files_word = "fichero" if len(files) == 1 else "ficheros"
    users_word = "fichero" if len(writers.written_users) == 1 else "ficheros"
    print(
        f"\nFinalizado: {len(writers.written_users):,} {users_word} de usuario en '{output_dir}', "
        f"{total_rows:,} filas de {len(files):,} {files_word}. "
        f"{len(writers.skipped_users):,} usuarios ya existentes omitidos, "
        f"{len(writers.invalid_users):,} ids no válidos, "
        f"{total_bad_dates:,} fechas no válidas (colocadas al final), "
        f"{time.monotonic() - started:.0f}s."
    )
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
