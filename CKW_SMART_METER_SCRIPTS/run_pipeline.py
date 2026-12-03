"""Ejecuta el flujo completo: parquet, ISO, orden, timestamps y LOCF."""

# EJECUCIÓN COMPLETA (desde el inicio hasta el final):
#
# El pipeline solo necesita saber dónde están los datos. La carpeta puede
# llamarse como sea y puede existir o no la carpeta CKW_SMART_METER: lo que
# importa es pasar en --data-dir la carpeta que sí exista.
#
# --data-dir acepta rutas relativas o absolutas:
#   - relativa: .   datos   ../datos
#   - absoluta: /home/usuario/datos
#   - con ~:    ~/datos
#
# Opción A: desde la carpeta de los datos
#   cd /ruta/a/los/datos
#   python3 /ruta/a/los/scripts/run_pipeline.py --force
#
# Opción B: desde la carpeta de los scripts
#   cd /ruta/a/los/scripts
#   python3 run_pipeline.py --data-dir /ruta/a/los/datos --force
#
# Ejemplos:
#   python3 run_pipeline.py --data-dir . --force
#   python3 run_pipeline.py --data-dir ../datos --force
#   python3 run_pipeline.py --data-dir ~/datos --force
#
# Si no se indica --data-dir, se usa la carpeta actual (.).
#
# Eso hace, en orden y automáticamente:
#     - convierte los .parquet que encuentre a CSV,
#     - añade las columnas ISO (weekday, iso_week, iso_year, hora, minutos),
#     - agrupa los días por usuario en ordered_files,
#     - repara y completa los timestamps,
#     - aplica LOCF y genera locf_files.
#
# Sin --force solo procesa lo que falte; con --force rehace todo.
#
# Parámetros:
#   --data-dir RUTA : carpeta con los días, relativa o absoluta (por defecto: .)
#   --years 2021 2022: años a procesar (por defecto: todos)
#   --workers 8      : procesos en paralelo (por defecto: 8)
#   --force          : rehacer salidas existentes (iso, order, locf)

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = Path(".")
SCRIPTS = {
    "parquet": BASE / "parquet_to_csv.py",
    "iso": BASE / "add_iso_columns.py",
    "order": BASE / "order_by_user.py",
    "fix": BASE / "fix_timestamps.py",
    "locf": BASE / "apply_locf.py",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=str(DATA), help="Carpeta con los días, relativa o absoluta (por defecto: .)")
    p.add_argument("--years", nargs="*", help="Años a procesar (por defecto: todos)")
    p.add_argument("--workers", type=int, default=8, help="Procesos en paralelo (por defecto: 8)")
    p.add_argument("--force", action="store_true", help="Rehacer salidas existentes (iso, order, locf)")
    return p.parse_args()


def year_dirs(data_dir, years):
    excluded = {"ordered_files", "locf_files", "fixed_timestamps", "summary", "__pycache__"}
    day_parents = {
        p.parent
        for pattern in ("*.csv", "*.parquet")
        for p in data_dir.rglob(pattern)
        if p.stem.isdigit() and p.is_file()
        and not any(part in excluded for part in p.parts)
    }
    if years:
        dirs = [
            d for d in day_parents
            if any(year == d.name or year in d.name for year in years)
        ]
        if not dirs:
            dirs = [data_dir / name for name in years]
    else:
        dirs = day_parents
    return sorted(d for d in dirs if d.is_dir())


def run(name, command):
    print(f"\n=== {name} ===\n{shlex.join(command)}", flush=True)
    started = time.monotonic()
    result = subprocess.run(command, check=False)
    if result.returncode:
        print(f"ERROR: {name} devolvió {result.returncode}.", file=sys.stderr)
        return False
    print(f"Completado en {time.monotonic() - started:.0f}s.", flush=True)
    return True


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser()
    ordered_dir = data_dir / "ordered_files"
    locf_dir = data_dir / "locf_files"
    dirs = year_dirs(data_dir, args.years)

    if not data_dir.is_dir() or not dirs:
        print(
            f"Error: no hay datos en {data_dir}. "
            "Indica la carpeta correcta con --data-dir.",
            file=sys.stderr,
        )
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.", file=sys.stderr)
        return 1
    for script in SCRIPTS.values():
        if not script.is_file():
            print(f"Error: falta {script}.", file=sys.stderr)
            return 1

    python = sys.executable
    started = time.monotonic()
    print(f"Datos: {data_dir}\nOrdenados: {ordered_dir}\nLOCF: {locf_dir}", flush=True)

    parquet_dirs = [d for d in dirs if any(d.rglob("*.parquet"))]
    if not parquet_dirs:
        print("\n=== parquet: no hay .parquet, se omite ===", flush=True)
    for d in parquet_dirs:
        if not run("parquet", [python, str(SCRIPTS["parquet"]), str(d)]):
            return 1

    for d in dirs:
        iso_command = [python, str(SCRIPTS["iso"]), str(d), "-w", str(args.workers)]
        if args.force:
            iso_command.append("-f")
        if not run("iso", iso_command):
            return 1

    command = [
        python, str(SCRIPTS["order"]),
        "--input-dir", str(data_dir),
        "--output-dir", str(ordered_dir),
    ]
    if args.years:
        command += ["--years", *args.years]
    if args.force:
        command.append("--force")
    if not run("order", command):
        return 1

    command = [python, str(SCRIPTS["fix"]), str(ordered_dir), "-w", str(args.workers)]
    if not run("fix", command):
        return 1

    command = [
        python, str(SCRIPTS["locf"]),
        str(ordered_dir), "-o", str(locf_dir),
        "-w", str(args.workers),
    ]
    if args.force:
        command.append("--force")
    if not run("locf", command):
        return 1

    print(f"\nFlujo completo en {time.monotonic() - started:.0f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
