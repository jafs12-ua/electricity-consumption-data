"""Ejecuta el flujo completo de Elec-tariffs: orden, merge, ISO, timestamps y LOCF."""

# EJECUCIÓN COMPLETA (de principio a fin):
#
# El pipeline necesita saber dónde están los datos de entrada (los CSV diarios
# de Elec-tariffs). --data-dir acepta rutas relativas o absolutas:
#   - relativa: .   datos   ../datos
#   - absoluta: /home/usuario/datos
#   - con ~:    ~/datos
#
# Si no se indica --data-dir, se busca automáticamente:
#   1. ../Elec-tariffs.ie/SM Data 2.0 (si existe),
#   2. ../Elec-tariffs.ie (si tiene CSV),
#   3. la carpeta actual (.).
#
# Opción A: desde la carpeta de los scripts
#   cd /ruta/a/Elec-tariffs_SCRIPTS
#   python3 run_pipeline.py --force
#
# Opción B: indicando la carpeta de datos
#   python3 run_pipeline.py --data-dir "../Elec-tariffs.ie/SM Data 2.0" --force
#
# Eso hace, en orden y automáticamente:
#     1. order_by_user.py    : agrupa los CSV de entrada en un fichero por MPRN
#                              (ordered_files/),
#     2. merge_read_types.py : separa Active Import/Export en columnas sobre
#                              ordered_files/,
#     3. add_iso_columns.py  : añade weekday, iso_week, iso_year, hora y minutos
#                              sobre ordered_files/,
#     4. fix_timestamps.py   : repara los timestamps y completa la malla de
#                              30 minutos,
#     5. apply_locf.py       : rellena los huecos y marca la columna imp
#                              (locf_files/).
#
# El orden_by_user va primero a propósito: así merge e ISO trabajan sobre los
# ~3.000 ficheros de ordered_files en vez de recorrer los ~9.000 CSV originales,
# y nunca se vuelven a procesar las carpetas de salida.
#
# Sin --force solo se procesa lo que falte; con --force se rehace todo.
#
# Al final, con --heatmap, se genera además un mapa de calor de locf_files
# (o de la ruta indicada) en <data-dir>/heatmap.png sin abrir el visor.
#
# Parámetros:
#   --data-dir RUTA  : carpeta con los CSV de entrada (por defecto: automática)
#   --workers N      : procesos en paralelo (por defecto: 8)
#   --limit-files N  : procesar solo los primeros N ficheros (para pruebas)
#   --force          : rehacer salidas existentes (order, merge, iso, locf)
#   --heatmap [RUTA] : generar el mapa de calor al final (opcional)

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
    "heatmap": BASE / "heatmap_kwh.py",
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
    p.add_argument(
        "--data-dir",
        default=None,
        help="Carpeta con los CSV de entrada, relativa o absoluta (por defecto: automática)",
    )
    p.add_argument(
        "--workers", type=int, default=8, help="Procesos en paralelo (por defecto: 8)"
    )
    p.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Procesar solo los primeros N ficheros. Para pruebas",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Rehacer salidas existentes (order, merge, iso, locf)",
    )
    p.add_argument(
        "--heatmap",
        nargs="?",
        const="",
        default=None,
        metavar="RUTA",
        help=(
            "Generar un mapa de calor al final. Sin RUTA usa locf_files; "
            "se guarda en <data-dir>/heatmap.png"
        ),
    )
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
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else default_data_dir()
    ordered_dir = data_dir / "ordered_files"
    locf_dir = data_dir / "locf_files"

    if not data_dir.is_dir() or not has_input_csv(data_dir):
        print(
            f"Error: no hay CSV de entrada en {data_dir}. "
            "Indica la carpeta correcta con --data-dir.",
            file=sys.stderr,
        )
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.", file=sys.stderr)
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.", file=sys.stderr)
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
    if args.limit_files is not None:
        command += ["--limit-files", str(args.limit_files)]
    if args.force:
        command.append("--force")
    if not run("order", command):
        return 1

    # 2. Separa Active Import/Export sobre los ficheros ya agrupados.
    command = [python, str(SCRIPTS["merge"]), str(ordered_dir)]
    if args.force:
        command.append("-f")
    if not run("merge", command):
        return 1

    # 3. Añade las columnas ISO y temporales.
    command = [python, str(SCRIPTS["iso"]), str(ordered_dir)]
    if args.force:
        command.append("-f")
    if not run("iso", command):
        return 1

    # 4. Repara timestamps y completa la malla de 30 minutos.
    command = [
        python, str(SCRIPTS["fix"]),
        str(ordered_dir),
        "-w", str(args.workers),
    ]
    if args.limit_files is not None:
        command += ["--limit-files", str(args.limit_files)]
    if not run("fix", command):
        return 1

    # 5. Rellena huecos y genera locf_files.
    command = [
        python, str(SCRIPTS["locf"]),
        str(ordered_dir),
        "-o", str(locf_dir),
        "-w", str(args.workers),
    ]
    if args.limit_files is not None:
        command += ["--limit-files", str(args.limit_files)]
    if args.force:
        command.append("--force")
    if not run("locf", command):
        return 1

    # 6. Mapa de calor opcional (visualización, no procesamiento).
    if args.heatmap is not None:
        if args.heatmap:
            heatmap_target = Path(args.heatmap).expanduser()
        elif any(locf_dir.glob("*.csv")):
            heatmap_target = locf_dir
        else:
            heatmap_target = ordered_dir
        command = [
            python, str(SCRIPTS["heatmap"]),
            str(heatmap_target),
            "--save", str(data_dir / "heatmap.png"),
            "--no-show",
        ]
        if not run("heatmap", command):
            return 1

    print(f"\nFlujo completo en {time.monotonic() - started:.0f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
