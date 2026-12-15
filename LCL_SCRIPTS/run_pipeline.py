"""Ejecuta el flujo completo de LLC/LCL: orden, columnas ISO, timestamps, LOCF y heatmap."""

# EJECUCIÓN COMPLETA (de principio a fin):
#
# El pipeline parte del CSV original de London Low Carbon (LLC/LCL) o de una
# carpeta con CSV ya normalizados. --data-dir acepta rutas relativas o
# absolutas, y también un fichero .csv concreto:
#   - relativa: ../LLC   ../LLC/CC_LCL-FullData.csv
#   - absoluta: <ruta-absoluta>/LLC
#   - con ~:    ~/LLC
#
# Si no se indica --data-dir, se usa ../LLC/CC_LCL-FullData.csv si existe y,
# en su defecto, la carpeta ../LLC.
#
# Opción A: desde la carpeta de los scripts
#   cd <ruta-a-esta-carpeta>
#   python3 run_pipeline.py --force
#
# Opción B: indicando la carpeta o el CSV de datos
#   python3 run_pipeline.py --data-dir "../LLC/CC_LCL-FullData.csv" --force
#
# Eso hace, en orden y automáticamente:
#     1. order_by_user.py  : agrupa los CSV de entrada en un fichero por id
#                            (ordered_files/),
#     2. add_iso_columns.py: normaliza las columnas y añade weekday, iso_week,
#                            iso_year, hora y minutos (en sitio),
#     3. fix_timestamps.py : repara timestamps y completa los años ISO con la
#                            malla de 30 minutos (en sitio),
#     4. apply_locf.py     : rellena value_kwh con LOCF y marca imp
#                            (locf_files/),
#     5. heatmap_kwh.py    : mapa de calor de locf_files con slots de 30
#                            minutos (se puede omitir con --no-heatmap).
#
# El orden_by_user va primero a propósito: así el resto de pasos trabajan sobre
# un fichero por id en ordered_files en vez de recorrer el CSV completo.
#
# Si ordered_files ya tiene CSV y no se pasa --force, el paso 1 se omite para
# no releer el CSV original (usa --force o --skip-order para controlarlo).
#
# Sin --force solo se procesa lo que falte; con --force se rehace todo.
#
# Parámetros:
#   --data-dir RUTA    : CSV o carpeta de entrada (por defecto: automática)
#   --ordered-dir RUTA : carpeta de ficheros por id (por defecto: <raíz>/ordered_files)
#   --locf-dir RUTA    : carpeta de salida LOCF (por defecto: <raíz>/locf_files)
#   --workers N        : procesos en paralelo (por defecto: 8)
#   --min-days-pct PCT : % mínimo de días presentes para completar un año ISO
#                        (por defecto: 75)
#   --limit-files N    : procesar solo los primeros N ficheros (para pruebas)
#   --force            : rehacer salidas existentes (order, iso, locf)
#   --skip-order       : no ejecutar order_by_user
#   --heatmap [RUTA]   : ruta del mapa de calor (por defecto: locf_files)
#   --no-heatmap       : no generar el mapa de calor al final
#   --heatmap-html RUTA: guardar además el HTML interactivo del mapa de calor
#   --heatmap-id ID    : limitar el mapa de calor a un id de contador
#   --heatmap-year AÑO : año ISO a mostrar (por defecto: el de más datos)

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_ROOT = BASE.parent / "LLC"
DEFAULT_DATA_FILE = DEFAULT_ROOT / "CC_LCL-FullData.csv"
EXCLUDED_DIRS = {
    "ordered_files",
    "locf_files",
    "summary",
    "__MACOSX",
    "__pycache__",
}
SCRIPTS = {
    "order": BASE / "order_by_user.py",
    "iso": BASE / "add_iso_columns.py",
    "fix": BASE / "fix_timestamps.py",
    "locf": BASE / "apply_locf.py",
    "heatmap": BASE / "heatmap_kwh.py",
}


def default_data_target() -> Path:
    """Busca el CSV original o, en su defecto, la carpeta de datos."""
    if DEFAULT_DATA_FILE.is_file():
        return DEFAULT_DATA_FILE
    return DEFAULT_ROOT


def data_root(target: Path) -> Path:
    """Carpeta que contiene los CSV de entrada."""
    return target.parent if target.is_file() else target


def has_input_csv(target: Path) -> bool:
    """Comprueba que hay CSV de entrada, ignorando las carpetas de salida."""
    if target.is_file():
        return target.suffix.lower() == ".csv"
    for path in target.rglob("*.csv"):
        if path.name.startswith(("._", ".")):
            continue
        if path.name.endswith((".tmp", ".bak", ".iso_years.csv")):
            continue
        relative = path.relative_to(target)
        if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
            continue
        return True
    return False


def existing_csv(directory: Path) -> int:
    """Cuenta los CSV ya presentes en una carpeta de salida."""
    if not directory.is_dir():
        return 0
    return sum(1 for _ in directory.glob("*.csv"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        default=None,
        help="CSV o carpeta con los datos de entrada (por defecto: automática)",
    )
    p.add_argument(
        "--ordered-dir",
        default=None,
        help="Carpeta de ficheros por id (por defecto: <raíz>/ordered_files)",
    )
    p.add_argument(
        "--locf-dir",
        default=None,
        help="Carpeta de salida LOCF (por defecto: <raíz>/locf_files)",
    )
    p.add_argument(
        "--workers", type=int, default=8, help="Procesos en paralelo (por defecto: 8)"
    )
    p.add_argument(
        "--min-days-pct",
        type=float,
        default=75.0,
        help="Porcentaje mínimo de días para completar un año ISO (por defecto: 75)",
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
        help="Rehacer salidas existentes (order, iso, locf)",
    )
    p.add_argument(
        "--skip-order",
        action="store_true",
        help="No ejecutar order_by_user (usar ordered_files existente)",
    )
    p.add_argument(
        "--heatmap",
        nargs="?",
        const="",
        default="",
        metavar="RUTA",
        help=(
            "Generar un mapa de calor al final (por defecto). Sin RUTA usa "
            "locf_files; se guarda en <raíz>/heatmap.png"
        ),
    )
    p.add_argument(
        "--no-heatmap",
        dest="heatmap",
        action="store_const",
        const=None,
        help="No generar el mapa de calor al final",
    )
    p.add_argument(
        "--heatmap-html",
        default=None,
        metavar="RUTA",
        help="Guardar además el HTML interactivo del mapa de calor",
    )
    p.add_argument(
        "--heatmap-id",
        default=None,
        metavar="ID",
        help="Limitar el mapa de calor a un id de contador",
    )
    p.add_argument(
        "--heatmap-year",
        type=int,
        default=None,
        metavar="AÑO",
        help="Año ISO a mostrar en el mapa de calor (por defecto: el de más datos)",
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
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else default_data_target()
    root = data_root(data_dir)
    ordered_dir = (
        Path(args.ordered_dir).expanduser() if args.ordered_dir else root / "ordered_files"
    )
    locf_dir = Path(args.locf_dir).expanduser() if args.locf_dir else root / "locf_files"

    if not data_dir.exists() or not has_input_csv(data_dir):
        print(
            f"Error: no hay CSV de entrada en {data_dir}. "
            "Indica la ruta correcta con --data-dir.",
            file=sys.stderr,
        )
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.", file=sys.stderr)
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.", file=sys.stderr)
        return 1
    if not (0 <= args.min_days_pct <= 100):
        print("Error: --min-days-pct debe estar entre 0 y 100.", file=sys.stderr)
        return 1
    for script in SCRIPTS.values():
        if not script.is_file():
            print(f"Error: falta {script}.", file=sys.stderr)
            return 1

    # Sin --force no se vuelve a leer el CSV original si ya está ordenado.
    order_already_done = existing_csv(ordered_dir) > 0
    skip_order = args.skip_order or (order_already_done and not args.force)
    if skip_order and not args.skip_order:
        print(
            f"Aviso: {ordered_dir} ya tiene {existing_csv(ordered_dir):,} ficheros; "
            "se omite order_by_user. Usa --force para rehacerlo.",
            flush=True,
        )

    python = sys.executable
    started = time.monotonic()
    print(
        f"Datos: {data_dir}\n"
        f"Ordenados: {ordered_dir}\n"
        f"LOCF: {locf_dir}",
        flush=True,
    )

    # 1. Agrupa los CSV de entrada en un fichero por id.
    if not skip_order:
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
    else:
        print("\n=== order: omitido ===", flush=True)

    if not ordered_dir.is_dir() or existing_csv(ordered_dir) == 0:
        print(
            f"Error: no hay ficheros en {ordered_dir}. Ejecuta sin --skip-order.",
            file=sys.stderr,
        )
        return 1

    # 2. Normaliza columnas y añade las columnas ISO y temporales.
    command = [
        python, str(SCRIPTS["iso"]),
        str(ordered_dir),
        "-w", str(args.workers),
    ]
    if args.force:
        command.append("-f")
    if not run("iso", command):
        return 1

    # 3. Repara timestamps y completa la malla de 30 minutos de cada año ISO.
    command = [
        python, str(SCRIPTS["fix"]),
        str(ordered_dir),
        "-w", str(args.workers),
        "--min-days-pct", str(args.min_days_pct),
    ]
    if args.limit_files is not None:
        command += ["--limit-files", str(args.limit_files)]
    if not run("fix", command):
        return 1

    # 4. Rellena huecos y genera locf_files.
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

    # 5. Mapa de calor opcional (visualización, no procesamiento).
    if args.heatmap is not None:
        if args.heatmap:
            heatmap_target = Path(args.heatmap).expanduser()
        elif existing_csv(locf_dir):
            heatmap_target = locf_dir
        else:
            heatmap_target = ordered_dir
        command = [
            python, str(SCRIPTS["heatmap"]),
            str(heatmap_target),
            "--save", str(root / "heatmap.png"),
            "--no-show",
        ]
        if args.heatmap_id:
            command += ["--id", args.heatmap_id]
        if args.heatmap_year is not None:
            command += ["--iso-year", str(args.heatmap_year)]
        if args.heatmap_html:
            command += ["--html", str(Path(args.heatmap_html).expanduser())]
        if not run("heatmap", command):
            return 1

    print(f"\nFlujo completo en {time.monotonic() - started:.0f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
