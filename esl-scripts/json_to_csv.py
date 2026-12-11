#!/usr/bin/env python3
"""Convierte los JSON del dataset de Eslovaquia a CSV.

Por defecto lee los archivos `meters_*_measurement.json` del repositorio del
dataset y genera un CSV por medidor en formato largo (una fila por intervalo de
15 minutos). La carpeta de salida (`csv_output`) se crea dentro del directorio
de entrada.

Ejemplos:
  python3 json_to_csv.py
  python3 json_to_csv.py --input "../Eslovaquia-dataset/Dataset of 15-minute values of active and reactive power consumption of 1000 households during single year/repository" \
                         --output ../datasets-procesados/Eslovaquia
  python3 json_to_csv.py --single-file eslovaquia.csv
  python3 json_to_csv.py --limit 5   # solo los primeros 5 medidores (prueba)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

DEFAULT_INPUT = (
    Path(__file__).resolve().parent.parent
    / "Eslovaquia-dataset"
    / "Dataset of 15-minute values of active and reactive power consumption of 1000 households during single year"
    / "repository"
)
DEFAULT_OUTPUT_NAME = "csv_output"

INTERVAL_MINUTES = 15
INTERVALS_PER_DAY = 24 * 60 // INTERVAL_MINUTES  # 96

FIELDNAMES = [
    "meterID",
    "timestamp",
    "consumption_kwh",
    "laggingReactivePower_kvarh",
    "leadingReactivePower_kvarh",
    "lowConsumptionSum_kwh",
    "highConsumptionSum_kwh",
    "maxConsumption_kw",
    "laggingReactivePowerSum_kvarh",
    "leadingReactivePowerSum_kvarh",
]


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def find_measurement_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.glob("meters_*_measurement.json"), key=natural_sort_key)
    if files:
        return files
    # Buscar recursivamente (p. ej. si se pasa la raíz del dataset y los JSON
    # están en un subdirectorio como "repository/").
    files = sorted(input_dir.rglob("meters_*_measurement.json"), key=natural_sort_key)
    return files


def iter_rows(record: dict) -> Iterable[dict]:
    """Expande un registro diario (con arrays de 96 valores) a filas de 15 min."""
    meter_id = record.get("meterID")
    year = int(record["year"])
    month = int(record["month"])
    day = int(record["day"])
    base = datetime(year, month, day)

    consumption = record.get("consumption") or []
    lagging = record.get("laggingReactivePower") or []
    leading = record.get("leadingReactivePower") or []

    n = max(len(consumption), len(lagging), len(leading))
    # Normalmente n == 96. Puede variar por cambio de hora (DST) o días parciales.
    # Si no hay lecturas de intervalo, emitimos una sola fila con los totales del día.
    if n == 0:
        yield {
            "meterID": meter_id,
            "timestamp": base.strftime("%Y-%m-%d %H:%M:%S"),
            "consumption_kwh": "",
            "laggingReactivePower_kvarh": "",
            "leadingReactivePower_kvarh": "",
            "lowConsumptionSum_kwh": record.get("lowConsumptionSum", ""),
            "highConsumptionSum_kwh": record.get("highConsumptionSum", ""),
            "maxConsumption_kw": record.get("maxConsumption", ""),
            "laggingReactivePowerSum_kvarh": record.get("laggingReactivePowerSum", ""),
            "leadingReactivePowerSum_kvarh": record.get("leadingReactivePowerSum", ""),
        }
        return

    for i in range(n):
        ts = base + timedelta(minutes=i * INTERVAL_MINUTES)
        yield {
            "meterID": meter_id,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "consumption_kwh": consumption[i] if i < len(consumption) else "",
            "laggingReactivePower_kvarh": lagging[i] if i < len(lagging) else "",
            "leadingReactivePower_kvarh": leading[i] if i < len(leading) else "",
            "lowConsumptionSum_kwh": record.get("lowConsumptionSum", ""),
            "highConsumptionSum_kwh": record.get("highConsumptionSum", ""),
            "maxConsumption_kw": record.get("maxConsumption", ""),
            "laggingReactivePowerSum_kvarh": record.get("laggingReactivePowerSum", ""),
            "leadingReactivePowerSum_kvarh": record.get("leadingReactivePowerSum", ""),
        }


def convert_file(json_path: Path, writer: csv.DictWriter) -> tuple[int, int]:
    """Escribe un archivo JSON al writer. Devuelve (dias, filas)."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Formato inesperado en {json_path}: se esperaba una lista")

    # Ordenar por fecha por si acaso
    data_sorted = sorted(data, key=lambda r: (int(r["year"]), int(r["month"]), int(r["day"])))

    rows = 0
    for record in data_sorted:
        for row in iter_rows(record):
            writer.writerow(row)
            rows += 1
    return len(data_sorted), rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convierte los JSON de mediciones de Eslovaquia a CSV (formato largo, 15 min)."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=None,
        help=(
            "Directorio de entrada con los archivos meters_*_measurement.json "
            "(alternativa posicional a --input)."
        ),
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Directorio con los archivos meters_*_measurement.json (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=(
            "Directorio de salida para CSVs por medidor "
            f"(default: {DEFAULT_OUTPUT_NAME} dentro del directorio de entrada)."
        ),
    )
    parser.add_argument(
        "--single-file",
        "-s",
        type=Path,
        default=None,
        help="Si se indica, escribe todo en un único CSV en esta ruta (en vez de uno por medidor).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Procesa solo los primeros N medidores (útil para pruebas).",
    )
    parser.add_argument(
        "--overwrite",
        "-f",
        action="store_true",
        help="Sobrescribe archivos de salida existentes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir: Path = args.path if args.path is not None else args.input
    if not input_dir.is_dir():
        print(f"Error: el directorio de entrada no existe: {input_dir}")
        return 1

    files = find_measurement_files(input_dir)
    if not files:
        print(f"Error: no se encontraron archivos meters_*_measurement.json en {input_dir}")
        return 1

    if args.limit is not None:
        files = files[: args.limit]

    total_days = 0
    total_rows = 0

    if args.single_file:
        out_path: Path = args.single_file
        if out_path.exists() and not args.overwrite:
            print(f"Error: {out_path} ya existe. Usa -f para sobrescribir.")
            return 1
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for idx, json_path in enumerate(files, 1):
                days, rows = convert_file(json_path, writer)
                total_days += days
                total_rows += rows
                print(f"[{idx}/{len(files)}] {json_path.name} -> {days} dias, {rows} filas")
        print(f"\nListo. Archivo: {out_path}")
    else:
        out_dir: Path = (
            args.output
            if args.output is not None
            else input_dir / DEFAULT_OUTPUT_NAME
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, json_path in enumerate(files, 1):
            out_name = json_path.name.replace("_measurement.json", ".csv").replace(".json", ".csv")
            out_path = out_dir / out_name
            if out_path.exists() and not args.overwrite:
                print(f"[{idx}/{len(files)}] SALTADO (ya existe): {out_path.name}")
                continue
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                days, rows = convert_file(json_path, writer)
            total_days += days
            total_rows += rows
            print(f"[{idx}/{len(files)}] {json_path.name} -> {out_path.name} ({days} dias, {rows} filas)")
        print(f"\nListo. Directorio: {out_dir}")

    print(f"Total: {len(files)} medidores, {total_days} dias, {total_rows} filas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
