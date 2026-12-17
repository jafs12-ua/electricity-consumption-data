"""Ejecuta el flujo completo de SAVE: orden, timestamp local, ISO, timestamps, LOCF y heatmap."""

# EJECUCIÓN COMPLETA (sin argumentos):
#
# El pipeline detecta por defecto ../SAVE/save/csv (y, si no existe, ../SAVE).
# No hay que estar en ninguna carpeta concreta: las rutas de los scripts se
# resuelven respecto a este fichero. --data-dir admite rutas relativas,
# absolutas, con ~ y también un fichero nax-*.csv concreto.
#
#   cd <ruta-a-esta-carpeta>
#   python3 run_pipeline.py
#   python3 run_pipeline.py --force          # rehace todo
#   python3 run_pipeline.py --limit-files 2  # prueba rápida
#   python3 run_pipeline.py --data-dir /ruta/a/SAVE/save/csv
#
# Hace, en orden y automáticamente:
#   1. order_by_user.py      : agrupa los nax-*.csv en ordered_files/ (un CSV por id).
#   2. add_timestamp_local.py: añade timestamp_local (UTC -> Europe/London) solo
#                              si los CSV ordenados no lo tienen ya. Es el paso
#                              extra de SAVE; los datasets con timestamp local
#                              en el origen no lo necesitan.
#   3. add_iso_columns.py    : añade weekday, iso_week, iso_year, hora y minutos.
#   4. fix_timestamps.py     : repara timestamps y completa la malla de 15 min
#                              de los años ISO con suficiente cobertura.
#   5. apply_locf.py         : imputa deltas de `energy` y genera locf_files/
#                              (con `true_wh` y `imp`).
#   6. heatmap_kwh.py        : mapa de calor de locf_files (se omite con
#                              --no-heatmap).
#
# Si ordered_files ya tiene CSV y no se pasa --force, el paso 1 se omite para
# no releer los ficheros originales. Sin --force solo se procesa lo que falte.
#
# Parámetros:
#   --data-dir RUTA       : CSV o carpeta de entrada (por defecto: automática)
#   --ordered-dir RUTA    : ficheros por id (por defecto: <raíz>/ordered_files)
#   --locf-dir RUTA       : salida LOCF (por defecto: <raíz>/locf_files)
#   --workers N           : procesos en paralelo (por defecto: 8)
#   --min-days-pct PCT    : % mínimo de días para completar un año ISO (75)
#   --limit-files N       : procesar solo los primeros N ficheros (pruebas)
#   --local-timestamp MODO: auto | always | never (por defecto: auto)
#   --force               : rehacer salidas existentes (order, iso, locf)
#   --skip-order          : no ejecutar order_by_user
#   --heatmap [RUTA]      : generar mapa de calor al final (por defecto)
#   --no-heatmap          : no generar el mapa de calor
#   --heatmap-html RUTA   : guardar además el HTML interactivo
#   --heatmap-id ID       : limitar el mapa de calor a un id
#   --heatmap-year AÑO    : año ISO a mostrar (por defecto: el de más datos)
#   --heatmap-no-delta    : usar `energy` tal cual en vez del delta por intervalo

import argparse
import csv
import shlex
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_DATA = BASE.parent / "SAVE" / "save" / "csv"
DEFAULT_ROOT = BASE.parent / "SAVE"
EXCLUDED_DIRS = {
    "ordered_files",
    "locf_files",
    "summary",
    "__pycache__",
    "__MACOSX",
    "mrdoc",
}
SCRIPTS = {
    "order": BASE / "order_by_user.py",
    "local": BASE / "add_timestamp_local.py",
    "iso": BASE / "add_iso_columns.py",
    "fix": BASE / "fix_timestamps.py",
    "locf": BASE / "apply_locf.py",
    "heatmap": BASE / "heatmap_kwh.py",
}


def default_data_target() -> Path:
    """Devuelve la carpeta csv/ de SAVE o, en su defecto, la raíz del dataset."""
    if DEFAULT_DATA.is_dir():
        return DEFAULT_DATA
    if DEFAULT_ROOT.is_dir():
        return DEFAULT_ROOT
    return DEFAULT_DATA


def data_root(target: Path) -> Path:
    """Carpeta donde se crean ordered_files y locf_files."""
    return target.parent if target.is_file() else target


def has_input_csv(target: Path) -> bool:
    """Comprueba que haya CSV de consumo, ignorando las carpetas de salida."""
    if target.is_file():
        return target.suffix.lower() in {".csv", ".gz"}
    patterns = ("nax-*.csv", "*.csv", "*.csv.gz")
    for pattern in patterns:
        for path in target.rglob(pattern):
            if path.name.startswith(("._", ".")):
                continue
            if path.name.endswith((".tmp", ".bak", ".iso_years.csv")):
                continue
            name = path.name.lower()
            if any(word in name for word in ("survey", "response", "time_use")):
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


def needs_local_timestamp(directory: Path, sample: int = 5) -> bool:
    """Detecta si los CSV ordenados necesitan add_timestamp_local.py.

    Se muestrean unos pocos ficheros: si tienen `recorded_timestamp` pero no
    `timestamp_local`, el paso es necesario. Si ya tienen la columna (caso
    habitual en SAVE), se omite para no reescribir miles de ficheros.
    """
    files = sorted(p for p in directory.glob("*.csv") if not p.name.startswith("."))
    for path in files[:sample]:
        try:
            with path.open("r", encoding="utf-8", errors="ignore", newline="") as fp:
                header = [col.strip() for col in next(csv.reader(fp), [])]
        except OSError:
            continue
        if "recorded_timestamp" not in header:
            continue
        if "timestamp_local" not in header:
            return True
    return False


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
        "--local-timestamp",
        choices=("auto", "always", "never"),
        default="auto",
        help=(
            "Cuándo ejecutar add_timestamp_local.py: auto lo detecta por las "
            "cabeceras (por defecto), always lo fuerza, never lo omite"
        ),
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
    p.add_argument(
        "--heatmap-no-delta",
        action="store_true",
        help="No convertir `energy` acumulado a consumo por intervalo en el heatmap",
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
            f"Error: no hay CSV de consumo en {data_dir}. "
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
    if not (0 < args.min_days_pct <= 100):
        print("Error: --min-days-pct debe estar entre 0 y 100 (mayor que 0).", file=sys.stderr)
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

    # 1. Agrupa los nax-*.csv de entrada en un fichero por id.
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

    # 2. Timestamp local de SAVE (UTC -> Europe/London), solo si hace falta.
    do_local = args.local_timestamp == "always" or (
        args.local_timestamp == "auto" and needs_local_timestamp(ordered_dir)
    )
    if do_local:
        command = [python, str(SCRIPTS["local"]), str(ordered_dir), "-w", str(args.workers)]
        if args.local_timestamp == "always" and args.force:
            command.append("-f")
        if not run("timestamp-local", command):
            return 1
    else:
        print("\n=== timestamp-local: omitido (timestamp_local ya presente) ===", flush=True)

    # 3. Columnas temporales e ISO sobre la hora local.
    command = [
        python, str(SCRIPTS["iso"]),
        str(ordered_dir),
        "-w", str(args.workers),
    ]
    if args.force:
        command.append("-f")
    if not run("iso", command):
        return 1

    # 4. Repara timestamps y completa la malla de 15 minutos de cada año ISO.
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

    # 5. Imputa deltas de energy y genera locf_files.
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
        if args.heatmap_no_delta:
            command.append("--no-delta")
        if not run("heatmap", command):
            return 1

    print(f"\nFlujo completo en {time.monotonic() - started:.0f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
