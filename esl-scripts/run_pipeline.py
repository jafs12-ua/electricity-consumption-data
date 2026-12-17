"""Ejecuta el flujo completo de Eslovaquia: JSON -> CSV, ISO, timestamps, LOCF y heatmap."""

# EJECUCIÓN COMPLETA (sin argumentos):
#
# El pipeline detecta por defecto los JSON de
# ../Eslovaquia-dataset/Dataset of 15-minute values .../repository y escribe en
# ../Eslovaquia-dataset/csv_output y ../Eslovaquia-dataset/locf_files.
# Las rutas de los scripts se resuelven respecto a este fichero, así que da
# igual desde dónde se llame. --json-dir admite rutas relativas, absolutas y ~.
#
#   cd <ruta-a-esta-carpeta>
#   python3 run_pipeline.py
#   python3 run_pipeline.py --force          # rehace todo
#   python3 run_pipeline.py --limit-files 5  # prueba rápida
#   python3 run_pipeline.py --json-dir /ruta/a/repository --csv-dir /ruta/a/csv_output
#
# Hace, en orden y automáticamente:
#   1. json_to_csv.py    : convierte meters_*_measurement.json a un CSV por
#                          medidor en csv_output/. Eslovaquia no tiene
#                          order_by_user.py: esta conversión ya agrupa por id.
#   2. add_iso_columns.py: añade weekday, iso_week, iso_year, hora y minutos.
#   3. fix_timestamps.py : repara timestamps y completa la malla de 15 minutos
#                          de los años ISO con suficiente cobertura.
#   4. apply_locf.py     : rellena consumption_kwh y genera locf_files/.
#   5. heatmap_kwh.py    : mapa de calor de locf_files (se omite con
#                          --no-heatmap).
#
# Si csv_output ya tiene CSV y no se pasa --force, el paso 1 se omite para no
# reconvertir los 1000 JSON. Sin --force solo se procesa lo que falte.
#
# Parámetros:
#   --json-dir RUTA     : carpeta con meters_*_measurement.json (por defecto: automática)
#   --csv-dir RUTA      : CSV por medidor (por defecto: ../Eslovaquia-dataset/csv_output)
#   --locf-dir RUTA     : salida LOCF (por defecto: ../Eslovaquia-dataset/locf_files)
#   --workers N         : procesos en paralelo (por defecto: 8)
#   --min-days-pct PCT  : % mínimo de días para completar un año ISO (75)
#   --limit-files N     : procesar solo los primeros N medidores/ficheros (pruebas)
#   --force             : rehacer salidas existentes (json, iso, locf)
#   --skip-json         : no ejecutar json_to_csv (usar csv_output existente)
#   --heatmap [RUTA]    : generar mapa de calor al final (por defecto)
#   --no-heatmap        : no generar el mapa de calor
#   --heatmap-html RUTA : guardar además el HTML interactivo
#   --heatmap-id ID     : limitar el mapa de calor a un meterID
#   --heatmap-year AÑO  : año ISO a mostrar (por defecto: el de más datos)

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_ROOT = BASE.parent / "Eslovaquia-dataset"
DEFAULT_JSON_DIR = (
    DEFAULT_ROOT
    / "Dataset of 15-minute values of active and reactive power consumption of 1000 households during single year"
    / "repository"
)
DEFAULT_CSV_DIR = DEFAULT_ROOT / "csv_output"
DEFAULT_LOCF_DIR = DEFAULT_ROOT / "locf_files"
SCRIPTS = {
    "json": BASE / "json_to_csv.py",
    "iso": BASE / "add_iso_columns.py",
    "fix": BASE / "fix_timestamps.py",
    "locf": BASE / "apply_locf.py",
    "heatmap": BASE / "heatmap_kwh.py",
}


def has_measurement_json(directory: Path) -> bool:
    """Comprueba que existan JSON de medición en la carpeta (o subcarpetas)."""
    if not directory.is_dir():
        return False
    return any(True for _ in directory.rglob("meters_*_measurement.json"))


def default_json_target():
    """Devuelve la carpeta de JSON por defecto solo si contiene mediciones."""
    if has_measurement_json(DEFAULT_JSON_DIR):
        return DEFAULT_JSON_DIR
    return None


def existing_csv(directory: Path) -> int:
    """Cuenta los CSV ya presentes en una carpeta de salida."""
    if not directory.is_dir():
        return 0
    return sum(1 for _ in directory.glob("*.csv"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--json-dir",
        default=None,
        help="Carpeta con meters_*_measurement.json (por defecto: automática)",
    )
    p.add_argument(
        "--csv-dir",
        default=None,
        help=f"CSV por medidor (por defecto: {DEFAULT_CSV_DIR})",
    )
    p.add_argument(
        "--locf-dir",
        default=None,
        help=f"Salida LOCF (por defecto: {DEFAULT_LOCF_DIR})",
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
        help="Procesar solo los primeros N medidores/ficheros. Para pruebas",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Rehacer salidas existentes (json, iso, locf)",
    )
    p.add_argument(
        "--skip-json",
        action="store_true",
        help="No ejecutar json_to_csv (usar csv_output existente)",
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
        help="Limitar el mapa de calor a un meterID",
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
    json_dir = Path(args.json_dir).expanduser() if args.json_dir else default_json_target()
    csv_dir = Path(args.csv_dir).expanduser() if args.csv_dir else DEFAULT_CSV_DIR
    locf_dir = Path(args.locf_dir).expanduser() if args.locf_dir else DEFAULT_LOCF_DIR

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

    if json_dir is not None and not has_measurement_json(json_dir):
        if args.skip_json:
            json_dir = None
        else:
            print(f"Error: no hay JSON de medición en {json_dir}.", file=sys.stderr)
            return 1
    if json_dir is None and existing_csv(csv_dir) == 0:
        print(
            f"Error: no hay JSON de entrada ni CSV en {csv_dir}. "
            "Indica --json-dir o --csv-dir.",
            file=sys.stderr,
        )
        return 1

    # Sin --force no se reconvierten los JSON si ya están los CSV por medidor.
    json_already_done = existing_csv(csv_dir) > 0
    skip_json = args.skip_json or json_dir is None or (json_already_done and not args.force)
    if json_already_done and not args.force and json_dir is not None and not args.skip_json:
        print(
            f"Aviso: {csv_dir} ya tiene {json_already_done:,} ficheros; "
            "se omite json_to_csv. Usa --force para reconvertir.",
            flush=True,
        )

    python = sys.executable
    started = time.monotonic()
    print(f"JSON: {json_dir}\nCSV: {csv_dir}\nLOCF: {locf_dir}", flush=True)

    # 1. Convierte los JSON a un CSV por medidor.
    if not skip_json:
        command = [python, str(SCRIPTS["json"]), str(json_dir), "--output", str(csv_dir)]
        if args.limit_files is not None:
            command += ["--limit", str(args.limit_files)]
        if args.force:
            command.append("--overwrite")
        if not run("json_to_csv", command):
            return 1
    else:
        print("\n=== json_to_csv: omitido ===", flush=True)

    if existing_csv(csv_dir) == 0:
        print(f"Error: no hay ficheros en {csv_dir}.", file=sys.stderr)
        return 1

    # 2. Añade las columnas ISO y temporales.
    command = [
        python, str(SCRIPTS["iso"]),
        str(csv_dir),
        "-w", str(args.workers),
    ]
    if args.force:
        command.append("-f")
    if not run("iso", command):
        return 1

    # 3. Repara timestamps y completa la malla de 15 minutos de cada año ISO.
    command = [
        python, str(SCRIPTS["fix"]),
        str(csv_dir),
        "-w", str(args.workers),
        "--min-days-pct", str(args.min_days_pct),
    ]
    if args.limit_files is not None:
        command += ["--limit-files", str(args.limit_files)]
    if not run("fix", command):
        return 1

    # 4. Rellena consumption_kwh y genera locf_files.
    command = [
        python, str(SCRIPTS["locf"]),
        str(csv_dir),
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
            heatmap_target = csv_dir
        command = [
            python, str(SCRIPTS["heatmap"]),
            str(heatmap_target),
            "--save", str(DEFAULT_ROOT / "heatmap.png"),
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
