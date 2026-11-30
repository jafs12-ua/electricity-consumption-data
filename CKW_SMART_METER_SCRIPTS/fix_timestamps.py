"""
Repara timestamps ausentes/inválidos y marca las filas reparadas con imp=1.
Además verifica, por defecto, que cada año ISO de cada id esté completo: no
debe faltar ni un día, ni una hora, ni ningún timestamp de 15 en 15 minutos.
Inserta las filas que falten con value_kwh vacío para que apply_locf.py pueda
imputarlas después. El año ISO va del lunes de la semana 1 al domingo de la
última semana (52 o 53 semanas), con el cambio de horario aplicado.

Nota: la comprobación del año ISO se hace dentro de cada fichero, por id. En
el flujo completo (run_pipeline.py) se ejecuta sobre ordered_files/<id>.csv,
donde cada usuario tiene todos sus días. En los CSV diarios se desactiva con
--no-fill-gaps para no generar un año completo por cada día.

Uso:
    python3 fix_timestamps.py <ruta_csv_o_directorio> [opciones]

Opciones:
    -o, --output-dir DIR      Salida (por defecto: fixed_timestamps). Ignorado con --in-place.
    --in-place                Sobrescribe los CSV de entrada.
    -w, --workers N           Procesos en paralelo (por defecto: 8).
    --limit-files N           Procesa solo los primeros N archivos.
    --step-minutes N          Paso para extrapolar vecinos, en minutos (por defecto: 15).
    --years AÑO [AÑO ...]     Años ISO a comprobar (por defecto: todos los que tienen datos).
    --exclude-years AÑO ...   Años ISO a omitir (p. ej. 2020), incluso si están en --years.
    --no-fill-gaps            Desactiva la comprobación del año ISO (por defecto se completa).
    --timezone ZONA           Zona para saltos de horario (por defecto: Europe/Zurich).
    -f, --force               Reprocesa aunque la salida ya exista.

Ejemplos:
    python3 fix_timestamps.py CKW_SMART_METER/ordered_files -o CKW_SMART_METER/fixed_timestamps
    python3 fix_timestamps.py CKW_SMART_METER/ordered_files --in-place
    python3 fix_timestamps.py un_archivo.csv -o /tmp/salida --force
"""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from apply_locf import group_positions, natural_sort_key, write_csv


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = Path("fixed_timestamps")

TIMESTAMP_COL = "timestamp"
VALUE_COL = "value_kwh"
FLAG_COL = "imp"
DEFAULT_STEP_MINUTES = 15
DEFAULT_TIMEZONE = "Europe/Zurich"
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def fix_timestamps(df: pd.DataFrame, step_minutes: int = DEFAULT_STEP_MINUTES):
    """Devuelve el DataFrame corregido, timestamps reparados y sin reparar."""
    if TIMESTAMP_COL not in df.columns:
        raise ValueError("Falta la columna 'timestamp'")

    parsed = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    invalid = parsed.isna().to_numpy()
    times = parsed.to_numpy(dtype="datetime64[ns]")
    step = pd.Timedelta(minutes=step_minutes)
    values = df[TIMESTAMP_COL].to_numpy(dtype=object).copy()
    fixed = np.zeros(len(df), dtype=bool)

    for positions in group_positions(df):
        missing = positions[invalid[positions]]
        if missing.size == 0:
            continue
        valid = positions[~invalid[positions]]
        if valid.size == 0:
            continue

        for row in missing:
            before = valid[valid < row]
            after = valid[valid > row]
            if before.size and after.size:
                start, end = pd.Timestamp(times[before[-1]]), pd.Timestamp(times[after[0]])
                if end > start:
                    fraction = (row - before[-1]) / (after[0] - before[-1])
                    new_time = start + (end - start) * fraction
                else:  # p. ej. hora repetida por cambio de horario
                    new_time = start + step * (row - before[-1])
            elif before.size:
                new_time = pd.Timestamp(times[before[-1]]) + step * (row - before[-1])
            else:
                new_time = pd.Timestamp(times[after[0]]) - step * (after[0] - row)

            values[row] = new_time.strftime(TS_FORMAT)
            fixed[row] = True

    if FLAG_COL in df.columns:
        imp = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy(dtype="int8").copy()
    else:
        imp = np.zeros(len(df), dtype="int8")
    imp[fixed] = 1

    # df no se reutiliza fuera de aquí: se modifica en sitio.
    df[TIMESTAMP_COL] = values
    df[FLAG_COL] = imp
    return df, int(fixed.sum()), int((invalid & ~fixed).sum())


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Límites [inicio, fin) del año ISO: lunes de la semana 1 al siguiente lunes."""
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(
    start: pd.Timestamp, end: pd.Timestamp, step_minutes: int, timezone: str
) -> list[str]:
    """Serie regular de timestamps locales en [start, end), con DST aplicado."""
    grid = pd.date_range(
        start, end, freq=pd.Timedelta(minutes=step_minutes), inclusive="left"
    )
    if len(grid) == 0:
        return []
    if timezone:
        # nonexistent='NaT' descarta la hora que salta en primavera; los dos
        # tz_localize detectan la hora repetida en otoño para duplicarla.
        dst = grid.tz_localize(timezone, ambiguous=True, nonexistent="NaT")
        std = grid.tz_localize(timezone, ambiguous=False, nonexistent="NaT")
    else:
        dst = std = grid

    stamps: list[str] = []
    for stamp, first, second in zip(grid, dst, std):
        if pd.isna(first):
            continue
        text = stamp.strftime(TS_FORMAT)
        stamps.append(text)
        if str(first) != str(second):  # hora ambigua del cambio de horario
            stamps.append(text)
    return stamps


def complete_timestamps(
    df: pd.DataFrame, step_minutes: int, timezone: str,
    years: list[int] | None = None, exclude_years: list[int] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Completa los años ISO indicados (o los observados), menos los excluidos."""
    if df.empty or TIMESTAMP_COL not in df.columns:
        return df, 0

    parsed = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    if years is None and not parsed.notna().any():
        return df, 0
    selected_years = sorted(set(years)) if years is not None else None

    cache: dict[int, Counter] = {}
    added_rows: list[dict] = []
    columns = list(df.columns)

    for positions in group_positions(df):
        stamps = parsed.loc[positions].dropna()
        if selected_years is None and stamps.empty:
            continue
        # Un año ISO se comprueba completo aunque el id solo tenga un día en él.
        group_years = selected_years if selected_years is not None else sorted(
            {int(year) for year in stamps.dt.isocalendar().year}
        )
        if exclude_years:
            group_years = [year for year in group_years if year not in exclude_years]
        if not group_years:
            continue
        expected: Counter = Counter()
        for year in group_years:
            if year not in cache:
                cache[year] = Counter(
                    expected_timestamps(*iso_year_bounds(year), step_minutes, timezone)
                )
            expected.update(cache[year])
        # Se comparan timestamps ya normalizados para no añadir duplicados si
        # el CSV de entrada usa otro formato de fecha.
        have = Counter(stamps.dt.strftime(TS_FORMAT))

        missing: list[str] = []
        for stamp, expected_count in expected.items():
            for _ in range(expected_count - have.get(stamp, 0)):
                missing.append(stamp)
        if not missing:
            continue

        template = df.loc[positions[0]].to_dict()
        for stamp in missing:
            row = dict(template)
            row[TIMESTAMP_COL] = stamp
            if VALUE_COL in row:
                row[VALUE_COL] = ""
            moment = pd.Timestamp(stamp)
            iso = moment.isocalendar()
            if "weekday" in row:
                row["weekday"] = str(int(iso.weekday))
            if "iso_week" in row:
                row["iso_week"] = str(int(iso.week))
            if "iso_year" in row:
                row["iso_year"] = str(int(iso.year))
            if "hora" in row:
                row["hora"] = str(int(moment.hour))
            if "minutos" in row:
                row["minutos"] = str(int(moment.minute))
            if FLAG_COL in row:
                row[FLAG_COL] = "1"
            if "inputed" in row:
                row["inputed"] = "1"
            added_rows.append(row)

    if not added_rows:
        return df, 0
    return pd.concat(
        [df, pd.DataFrame(added_rows, columns=columns)], ignore_index=True
    ), len(added_rows)


def process_file(
    csv_path: Path, input_root: Path, output_dir: Path, force: bool,
    step_minutes: int, fill_gaps: bool, timezone: str,
    years: list[int] | None, exclude_years: list[int] | None,
) -> tuple[bool, str, int, int, int]:
    """Lee un CSV, repara sus timestamps y lo escribe en output_dir."""
    if output_dir:
        relative = csv_path.relative_to(input_root) if input_root.is_dir() else csv_path.name
        out_path = output_dir / relative
    else:
        out_path = csv_path

    if output_dir and out_path.exists() and not force:
        return True, "Ya procesado (omitido)", 0, 0, 0

    temp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed_df, fixed, unresolved = fix_timestamps(df, step_minutes)
        added = 0
        if fill_gaps:
            fixed_df, added = complete_timestamps(
                fixed_df, step_minutes, timezone, years, exclude_years
            )
            # Las filas nuevas se añaden al final: devolvemos el CSV ordenado.
            sort_cols = ["id", TIMESTAMP_COL] if "id" in fixed_df.columns else [TIMESTAMP_COL]
            fixed_df = fixed_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        write_csv(fixed_df, temp_path)
        temp_path.replace(out_path)

        detail = f"{len(fixed_df):,} filas, {fixed:,} timestamps reparados"
        if added:
            detail += f", {added:,} timestamps nuevos"
        if unresolved:
            detail += f", {unresolved:,} sin vecinos (sin reparar)"
        return True, f"OK ({detail})", fixed, unresolved, added
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return False, f"ERROR: {exc}", 0, 0, 0


def _worker(
    args: tuple[Path, Path, Path, bool, int, bool, str,
                list[int] | None, list[int] | None]
) -> tuple[bool, str, int, int, int]:
    return process_file(*args)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repara timestamps ausentes y marca las filas con imp=1"
    )
    parser.add_argument(
        "path",
        help="CSV o directorio a procesar",
    )
    parser.add_argument(
        "-o", "--output-dir", default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directorio de salida (por defecto: {DEFAULT_OUTPUT_DIR}). Ignorado con --in-place",
    )
    parser.add_argument("--in-place", action="store_true", help="Sobrescribe los CSV de entrada")
    parser.add_argument("-w", "--workers", type=int, default=8, help="Procesos en paralelo (por defecto: 8)")
    parser.add_argument("--limit-files", type=int, default=None, help="Procesa solo los primeros N archivos")
    parser.add_argument(
        "--step-minutes", type=int, default=DEFAULT_STEP_MINUTES,
        help=f"Paso para extrapolar vecinos, en minutos (por defecto: {DEFAULT_STEP_MINUTES})",
    )
    parser.add_argument(
        "--years", nargs="+", type=int, metavar="AÑO", default=None,
        help="Años ISO a comprobar (por defecto: todos los que tienen datos)",
    )
    parser.add_argument(
        "--exclude-years", nargs="+", type=int, metavar="AÑO", default=None,
        help="Años ISO a omitir (p. ej. 2020), incluso si aparecen en --years",
    )
    parser.add_argument(
        "--no-fill-gaps", action="store_true",
        help=(
            "No insertar filas: desactiva la comprobación del año ISO completo "
            "(por defecto se añaden todos los timestamps que faltan)"
        ),
    )
    parser.add_argument(
        "--timezone", default=DEFAULT_TIMEZONE,
        help=f"Zona horaria para los cambios de horario (por defecto: {DEFAULT_TIMEZONE}; vacío = ninguna)",
    )
    parser.add_argument("-f", "--force", action="store_true", help="Reprocesa aunque la salida ya exista")
    args = parser.parse_args()

    target = Path(args.path)
    if not target.exists():
        print(f"Error: la ruta '{target}' no existe.")
        return 1
    if args.workers < 1 or args.step_minutes < 1:
        print("Error: --workers y --step-minutes deben ser mayores que 0.")
        return 1
    if (args.years and any(year < 1 for year in args.years)) or (
        args.exclude_years and any(year < 1 for year in args.exclude_years)
    ):
        print("Error: los años de --years/--exclude-years deben ser positivos.")
        return 1

    output_dir = None if args.in_place else Path(args.output_dir)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    if target.is_file():
        files = [target]
        input_root = target.parent
    else:
        input_root = target
        files = sorted(
            (p for p in target.rglob("*.csv")
             if not p.name.endswith((".tmp", ".bak"))
             and (output_dir is None or output_dir not in p.parents)),
            key=natural_sort_key,
        )
    if args.limit_files is not None:
        files = files[: args.limit_files]
    if not files:
        print(f"No se encontraron archivos .csv en '{target}'.")
        return 0

    destination = "en sitio" if output_dir is None else str(output_dir)
    print(f"Archivos a procesar: {len(files):,}. Destino: {destination}", flush=True)
    fill_gaps = not args.no_fill_gaps
    tasks = [
        (p, input_root, output_dir, args.force, args.step_minutes,
         fill_gaps, args.timezone, args.years, args.exclude_years)
        for p in files
    ]
    done = errors = total_fixed = total_unresolved = total_added = 0

    if args.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(_worker, tasks)
            for index, (path, (ok, msg, fixed, unresolved, added)) in enumerate(zip(files, results), 1):
                print(f"[{index}/{len(files)}] {path.name} ... {msg}", flush=True)
                done += ok
                errors += not ok
                total_fixed += fixed
                total_unresolved += unresolved
                total_added += added
    else:
        for index, task in enumerate(tasks, 1):
            ok, msg, fixed, unresolved, added = process_file(*task)
            print(f"[{index}/{len(files)}] {task[0].name} ... {msg}", flush=True)
            done += ok
            errors += not ok
            total_fixed += fixed
            total_unresolved += unresolved
            total_added += added

    print(
        f"\nFinalizado: {done:,} procesados/omitidos con éxito, {errors:,} errores. "
        f"Timestamps reparados: {total_fixed:,}. Sin reparar: {total_unresolved:,}. "
        f"Timestamps nuevos: {total_added:,}."
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
