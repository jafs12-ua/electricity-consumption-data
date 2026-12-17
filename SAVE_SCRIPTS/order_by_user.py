"""Agrupa los CSV de consumo de SAVE en un fichero por bmg_id (id).

Los ficheros de SAVE vienen como nax-YYYY-MM-DD.csv con varios usuarios
mezclados. Este script los agrupa por hogar/medidor (bmg_id) y genera un CSV
por id en la carpeta de salida, ordenado por timestamp_local.

Columnas originales:
    bmg_id, received_timestamp, recorded_timestamp, energy, timestamp_local

Salida (columnas normalizadas):
    id, received_timestamp, recorded_timestamp, energy, timestamp_local

Ejemplo:
  python3 order_by_user.py ../SAVE/save/csv -o ordered_files --force
  # ruta        : CSV, carpeta de consumo o raíz csv/ de SAVE (por defecto: ../SAVE/save/csv)
  # -o salida   : carpeta de salida (por defecto: <ruta>/ordered_files)
  # --limit-files N : solo los primeros N ficheros, para pruebas
  # --user-id X : regenerar solo este id
  # -f, --force : rehacer ficheros existentes
"""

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


DEFAULT_PATH = Path(__file__).resolve().parent.parent / "SAVE" / "save" / "csv"
ID_COL = "id"
TIME_COL = "timestamp_local"
TIEBREAKER_COL = "recorded_timestamp"
CHUNK_ROWS = 500_000
MAX_OPEN = 128
EXCLUDED_DIRS = {"ordered_files", "locf_files", "summary", "__pycache__", "__MACOSX", "mrdoc"}
SAFE_ID = re.compile(r"[A-Za-z0-9_.-]+")
STALE_TMP = re.compile(r"\.[A-Za-z0-9_.-]+\.\d+\.(?:s\.)?tmp")


def natural_key(value: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(value))]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agrupa los CSV de SAVE en un CSV por id")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH, help="CSV o carpeta a procesar")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Carpeta de salida")
    parser.add_argument("--limit-files", type=int, default=None, help="Procesar solo los primeros N ficheros")
    parser.add_argument("--user-id", default=None, help="Regenerar solo este id")
    parser.add_argument("-f", "--force", action="store_true", help="Rehacer ficheros existentes")
    parser.add_argument(
        "--max-open", type=int, default=MAX_OPEN,
        help=f"Máximo de ficheros de usuario abiertos a la vez. Por defecto {MAX_OPEN}",
    )
    parser.add_argument(
        "--chunk-rows", type=int, default=CHUNK_ROWS,
        help=f"Filas por bloque. Por defecto {CHUNK_ROWS}",
    )
    return parser.parse_args(argv)


def find_csv_files(target: Path, output_dir: Path, limit: int | None = None) -> list[Path]:
    """Devuelve los CSV de consumo (nax-*.csv), ignorando metadatos/encuestas."""
    output_dir = output_dir.resolve()
    if target.is_file():
        candidates = [target]
    else:
        # Priorizar ficheros de consumo nax-*.csv; si no hay, caer a cualquier csv.
        nax = list(target.rglob("nax-*.csv"))
        candidates = nax if nax else list(target.rglob("*.csv"))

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
        # Ignorar encuestas/metadatos aunque estén dentro de csv/.
        name_lower = path.name.lower()
        if "survey" in name_lower or "response" in name_lower or "time_use" in name_lower:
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
        if s.lower() == "bmg_id":
            out.append("id")
        else:
            out.append(s)
    return out


def normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    # Normalize headers (usually small)
    new_cols = {}
    for c in chunk.columns:
        norm = "id" if str(c).strip().lower() == "bmg_id" else str(c).strip()
        if norm != c:
            new_cols[c] = norm
    if new_cols:
        chunk = chunk.rename(columns=new_cols)
    if ID_COL not in chunk.columns:
        raise ValueError(f"La columna '{ID_COL}' no está en el CSV")
    chunk[ID_COL] = chunk[ID_COL].astype("string").str.strip()
    for col in (TIME_COL, TIEBREAKER_COL, "energy", "received_timestamp"):
        if col in chunk.columns:
            chunk[col] = chunk[col].astype("string").str.strip()
    if "energy" in chunk.columns:
        # Fast path: replace only if present
        chunk["energy"] = chunk["energy"].replace({"Null": "", "NULL": "", "null": "", "nan": ""})
    return chunk


def consecutive_user_groups(chunk: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    """Devuelve bloques consecutivos del mismo id (el CSV puede no venir agrupado)."""
    ids = chunk[ID_COL].to_numpy(dtype=object)
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(ids)]
    rows = chunk.to_numpy(dtype=object)
    for start, end in zip(starts, ends):
        yield str(ids[start]), rows[start:end]


def sort_by_timestamp(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Ordena por timestamp_local (y recorded_timestamp como desempate)."""
    sort_cols = []
    if TIME_COL in df.columns:
        ts = df[TIME_COL].astype("string").str.strip()
        # Faster parse when possible
        try:
            parsed = pd.to_datetime(ts, errors="coerce", utc=False, format="ISO8601")
        except Exception:
            parsed = pd.to_datetime(ts, errors="coerce", utc=False)
        invalid_dates = int((parsed.isna() & ts.ne("") & ts.ne("nan")).sum())
        df = df.copy()
        df["__sort_ts__"] = parsed
        sort_cols.append("__sort_ts__")
    else:
        invalid_dates = 0

    if TIEBREAKER_COL in df.columns:
        tie = pd.to_numeric(df[TIEBREAKER_COL], errors="coerce")
        if "__sort_ts__" not in df.columns and TIME_COL not in df.columns:
            df = df.copy()
        df["__sort_tie__"] = tie
        sort_cols.append("__sort_tie__")

    if sort_cols:
        df = df.sort_values(sort_cols, kind="mergesort", na_position="last")
        drop_cols = [c for c in ("__sort_ts__", "__sort_tie__") if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
    return df, invalid_dates


class UserWriters:
    """Temporales por usuario con límite de ficheros abiertos (LRU)."""

    def __init__(self, output_dir: Path, pid: int, skip_users: set[str], max_open: int):
        self.output_dir = output_dir
        self.pid = pid
        self.skip_users = skip_users
        self.header: list[str] | None = None
        self.handles: OrderedDict[str, object] = OrderedDict()
        self.csv_writers: dict[str, csv.writer] = {}
        self.written_users: set[str] = set()
        self.skipped_users: set[str] = set()
        self.invalid_users: set[str] = set()
        self.max_open = max(1, max_open)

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

        writer = self.csv_writers.get(user_id)
        if writer is None:
            writer = csv.writer(fp, lineterminator="\n")
            self.csv_writers[user_id] = writer
        writer.writerows(rows.tolist())

    def close_handles(self) -> None:
        for fp in self.handles.values():
            fp.close()
        self.handles.clear()
        self.csv_writers.clear()

    def commit(self) -> int:
        """Ordena por timestamp y publica los ficheros finales."""
        self.close_handles()
        total_bad_dates = 0
        for user_id in self.written_users:
            raw = self._temp_path(user_id)
            sorted_tmp = self._sorted_path(user_id)
            try:
                df = pd.read_csv(raw, dtype=str, keep_default_na=False, engine="c")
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


def process_file(path: Path, writers: UserWriters, only_user: str | None, chunk_rows: int) -> int:
    rows_read = 0
    for chunk in pd.read_csv(
        path,
        chunksize=chunk_rows,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        encoding_errors="ignore",
        low_memory=False,
    ):
        rows_read += len(chunk)
        chunk = normalize_chunk(chunk)
        if writers.header is None:
            writers.header = list(chunk.columns)
        # Alinear columnas al header establecido
        if list(chunk.columns) != writers.header:
            missing = [c for c in writers.header if c not in chunk.columns]
            if missing:
                for c in missing:
                    chunk[c] = ""
            extra = [c for c in chunk.columns if c not in writers.header]
            if extra:
                writers.header = writers.header + extra
                for c in extra:
                    if c not in chunk.columns:
                        chunk[c] = ""
            chunk = chunk.reindex(columns=writers.header, fill_value="")

        if only_user is not None:
            chunk = chunk[chunk[ID_COL] == only_user]
            if chunk.empty:
                continue

        for user_id, rows in consecutive_user_groups(chunk):
            writers.write_group(user_id, rows)
    return rows_read


def prepare_output(
    output_dir: Path, force: bool, regenerate_user: str | None = None,
) -> tuple[int, set[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Limpiar temporales huérfanos de ejecuciones interrumpidas.
    for p in output_dir.iterdir():
        if p.is_file() and STALE_TMP.fullmatch(p.name):
            try:
                p.unlink()
            except OSError:
                pass

    pid = os.getpid()
    skip_users: set[str] = set()
    if regenerate_user:
        # Regenerar solo un usuario: borrar su salida previa si existe.
        target = output_dir / f"{regenerate_user}.csv"
        if target.exists():
            if not force:
                # Con --user-id sin --force, igualmente regeneramos ese usuario.
                pass
            target.unlink()
        # Omitir todos los demás existentes.
        skip_users = {p.stem for p in output_dir.glob("*.csv") if p.stem != regenerate_user}
    elif not force:
        skip_users = {p.stem for p in output_dir.glob("*.csv")}
    return pid, skip_users


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = args.path.resolve()
    if not target.exists():
        print(f"Error: no existe '{target}'", file=sys.stderr)
        return 2

    output_dir = (args.output_dir or (target if target.is_dir() else target.parent) / "ordered_files").resolve()
    files = find_csv_files(target, output_dir, limit=args.limit_files)
    if not files:
        print("No se encontraron CSV de consumo (nax-*.csv) para procesar.", file=sys.stderr)
        return 1

    pid, skip_users = prepare_output(output_dir, args.force, args.user_id)
    writers = UserWriters(output_dir, pid, skip_users, max_open=args.max_open)

    print(f"Entrada : {target}")
    print(f"Salida  : {output_dir}")
    print(f"Ficheros: {len(files):,}")
    if args.user_id:
        print(f"Usuario : {args.user_id}")
    if args.limit_files:
        print(f"Limite  : {args.limit_files}")
    if skip_users and not args.user_id:
        print(f"Existentes a omitir: {len(skip_users):,} (usa --force para rehacer)")
    print()

    start = time.time()
    total_rows = 0
    processed_files = 0
    try:
        for i, path in enumerate(files, 1):
            file_start = time.time()
            rows = process_file(path, writers, args.user_id, args.chunk_rows)
            total_rows += rows
            processed_files += 1
            elapsed = time.time() - start
            rate = total_rows / elapsed if elapsed > 0 else 0
            remaining = len(files) - i
            eta = (elapsed / i) * remaining if i else 0
            print(
                f"[{i}/{len(files)}] {path.name} | filas: {rows:,} | "
                f"total: {total_rows:,} | usuarios: {len(writers.written_users):,} | "
                f"{rate:,.0f} filas/s | ETA: {fmt_duration(eta)} | "
                f"{time.time() - file_start:.1f}s",
                flush=True,
            )

        print("\nOrdenando y publicando ficheros por usuario...", flush=True)
        bad_dates = writers.commit()
    except BaseException:
        writers.abort()
        raise

    elapsed = time.time() - start
    print()
    print("Completado.")
    print(f"  Ficheros procesados : {processed_files:,}")
    print(f"  Filas leídas        : {total_rows:,}")
    print(f"  Usuarios escritos   : {len(writers.written_users):,}")
    if writers.skipped_users:
        print(f"  Usuarios omitidos   : {len(writers.skipped_users):,} (ya existían)")
    if writers.invalid_users:
        print(f"  IDs inválidos       : {len(writers.invalid_users):,}")
    if bad_dates:
        print(f"  Timestamps no parseables: {bad_dates:,}")
    print(f"  Salida              : {output_dir}")
    print(f"  Tiempo total        : {fmt_duration(elapsed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
