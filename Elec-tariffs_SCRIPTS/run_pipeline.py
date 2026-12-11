"""Ejecuta el flujo completo de Elec-tariffs: orden, merge, ISO, timestamps y LOCF."""

# EJECUCIÓN:
#   cd Elec-tariffs_SCRIPTS
#   python3 run_pipeline.py
#
# No necesita argumentos: busca automáticamente los datos en
# ../Elec-tariffs.ie/SM Data 2.0 (o ../Elec-tariffs.ie) y usa 8 workers.
#
# Hace, en orden y automáticamente:
#   1. order_by_user.py    : agrupa los CSV de entrada en un fichero por MPRN
#                            (ordered_files/).
#   2. merge_read_types.py : separa Active Import/Export en columnas sobre
#                            ordered_files/.
#   3. add_iso_columns.py  : añade weekday, iso_week, iso_year, hora y minutos
#                            sobre ordered_files/.
#   4. fix_timestamps.py   : repara timestamps y completa la malla de 30 min.
#   5. apply_locf.py       : rellena huecos y genera locf_files/ (columna imp).
#
# El order va primero a propósito: así merge e ISO trabajan sobre los ficheros
# de ordered_files en vez de recorrer los CSV originales, y nunca se reprocesan
# las carpetas de salida. Solo se procesa lo que falte.

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_ROOT = BASE.parent / "Elec-tariffs.ie"
EXCLUDED_DIRS = {
    "ordered_files",
    "locf_files",
    "summary",
    "__MACOSX",
    "__pycache__",
}
SCRIPTS = {
    "order": BASE / "order_by_user.py",
    "merge": BASE / "merge_read_types.py",
    "iso": BASE / "add_iso_columns.py",
    "fix": BASE / "fix_timestamps.py",
    "locf": BASE / "apply_locf.py",
}


def default_data_dir() -> Path:
    """Busca la carpeta de datos habitual sin tener que pasarla a mano."""
    if DEFAULT_ROOT.is_dir():
        if any(DEFAULT_ROOT.glob("*.csv")):
            return DEFAULT_ROOT
        candidates = [
            d
            for d in sorted(DEFAULT_ROOT.iterdir())
            if d.is_dir()
            and d.name not in EXCLUDED_DIRS
            and not d.name.startswith(".")
            and any(d.glob("*.csv"))
        ]
        if len(candidates) == 1:
            return candidates[0]
        return DEFAULT_ROOT
    return Path(".")


def has_input_csv(data_dir: Path) -> bool:
    """Comprueba que hay CSV de entrada, ignorando las carpetas de salida."""
    for path in data_dir.rglob("*.csv"):
        if path.name.startswith(("._", ".")):
            continue
        if path.name.endswith((".tmp", ".bak", ".iso_years.csv")):
            continue
        relative = path.relative_to(data_dir)
        if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
            continue
        return True
    return False


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    return p.parse_args()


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
    parse_args()
    workers = 8
    data_dir = default_data_dir()
    ordered_dir = data_dir / "ordered_files"
    locf_dir = data_dir / "locf_files"

    if not data_dir.is_dir() or not has_input_csv(data_dir):
        print(
            f"Error: no hay CSV de entrada en {data_dir}.",
            file=sys.stderr,
        )
        return 1
    for script in SCRIPTS.values():
        if not script.is_file():
            print(f"Error: falta {script}.", file=sys.stderr)
            return 1

    python = sys.executable
    started = time.monotonic()
    print(
        f"Datos: {data_dir}\n"
        f"Ordenados: {ordered_dir}\n"
        f"LOCF: {locf_dir}",
        flush=True,
    )

    # 1. Agrupa los CSV de entrada en un fichero por MPRN.
    command = [
        python, str(SCRIPTS["order"]),
        str(data_dir),
        "--output-dir", str(ordered_dir),
    ]
    if not run("order", command):
        return 1

    # 2. Separa Active Import/Export sobre los ficheros ya agrupados.
    command = [python, str(SCRIPTS["merge"]), str(ordered_dir)]
    if not run("merge", command):
        return 1

    # 3. Añade las columnas ISO y temporales.
    command = [python, str(SCRIPTS["iso"]), str(ordered_dir)]
    if not run("iso", command):
        return 1

    # 4. Repara timestamps y completa la malla de 30 minutos.
    command = [python, str(SCRIPTS["fix"]), str(ordered_dir), "-w", str(workers)]
    if not run("fix", command):
        return 1

    # 5. Rellena huecos y genera locf_files.
    command = [
        python, str(SCRIPTS["locf"]),
        str(ordered_dir),
        "-o", str(locf_dir),
        "-w", str(workers),
    ]
    if not run("locf", command):
        return 1

    print(f"\nFlujo completo en {time.monotonic() - started:.0f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
