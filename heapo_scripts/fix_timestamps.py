"""Repara timestamps inválidos y completa años ISO con malla de 15 minutos (HEAPO).

Ejemplo:
  python3 fix_timestamps.py ../heapo/smart_meter_data/15min -w 8 --limit-files 2
  # ruta               : CSV o carpeta a procesar (por defecto: ../heapo/smart_meter_data/15min)
  # -w 8               : procesos en paralelo (por defecto: 8)
  # --limit-files 2    : solo los primeros 2 archivos, para pruebas
  # --min-days-pct     : % mínimo de días presentes (>= umbral) para completar años ISO (defecto: 75)
  # --report RUTA      : CSV resumen de años ISO por archivo
  # --no-report        : no generar el CSV resumen
  # Siempre sobrescribe el archivo de entrada.

Repara timestamps no válidos por interpolación con sus vecinos y añade las
filas que falten con paso de 15 minutos en los años ISO presentes en el
archivo que tengan al menos un 75% de los días. Las filas nuevas quedan con
imp=1 y value_kwh/heat_pump_kwh/other_kwh vacíos, para que apply_locf.py los
complete después. También actualiza weekday, iso_week, iso_year, hora y
minutos cuando existen.

HEAPO usa timestamps UTC (los originales traen +00:00). La malla se construye
en UTC con paso fijo de 15 minutos (sin cambios de horario local).
"""

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "heapo" / "smart_meter_data" / "15min"
)
ID_COL = "id"
TIME_COL = "timestamp"
VALUE_COL = "value_kwh"
HP_COL = "heat_pump_kwh"
OTHER_COL = "other_kwh"
FLAG_COL = "imp"
STEP_MINUTES = 15
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
MIN_PRESENT_DAYS_PCT = 75.0
REPORT_SUFFIX = ".iso_years.csv"
REPORT_COLUMNS = [
    "file",
    "iso_year",
    "complete",
    "expected_days",
    "present_days",
    "present_days_pct",
    "missing_days",
    "missing_days_pct",
    "expected_rows",
    "present_rows",
    "added_rows",
    "imputed_rows",
]

STEP = pd.Timedelta(minutes=STEP_MINUTES)
EXCLUDED_DIRS = {"ordered_files", "locf_files", "fixed_timestamps", "summary", "__MACOSX", "__pycache__"}


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(path))]


def parse_timestamps(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.replace("Z", "+00:00", regex=False)
    # Quitar offset UTC si quedara.
    text = text.str.replace(r"([+-]\d{2}:\d{2})$", "", regex=True)
    return pd.to_datetime(text, errors="coerce", utc=False)


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    if ID_COL not in df.columns:
        return [np.arange(len(df), dtype=np.int64)]
    return [
        np.asarray(positions, dtype=np.int64)
        for positions in df.groupby(ID_COL, sort=False, dropna=False).indices.values()
    ]


def find_csv_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        (
            path
            for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak", ".iso_years.csv"))
            and not any(part in EXCLUDED_DIRS for part in path.parts)
        ),
        key=natural_sort_key,
    )


def iso_year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return (
        pd.Timestamp.fromisocalendar(year, 1, 1),
        pd.Timestamp.fromisocalendar(year + 1, 1, 1),
    )


def expected_timestamps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq=STEP, inclusive="left")


def year_grid(year: int) -> tuple[pd.DatetimeIndex, list[str], set[str], set[date]]:
    start, end = iso_year_bounds(year)
    moments = expected_timestamps(start, end)
    keys = moments.strftime(TS_FORMAT).tolist()
    day_keys = {ts.strftime("%Y-%m-%d") for ts in moments}
    days = {ts.date() for ts in moments}
    return moments, keys, day_keys, days


def fix_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Repara timestamps inválidos por interpolación/vecino. Devuelve (df, reparados, sin_reparar)."""
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")

    parsed = pd.to_datetime(df[TIME_COL], errors="coerce")
    invalid = parsed.isna().to_numpy()
    times = parsed.to_numpy(dtype="datetime64[ns]")
    values = df[TIME_COL].to_numpy(dtype=object).copy()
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
                else:
                    new_time = start + STEP * (row - before[-1])
            elif before.size:
                new_time = pd.Timestamp(times[before[-1]]) + STEP * (row - before[-1])
            else:
                new_time = pd.Timestamp(times[after[0]]) - STEP * (after[0] - row)
            values[row] = new_time.strftime(TS_FORMAT)
            fixed[row] = True

    if FLAG_COL in df.columns:
        imp = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy(dtype="int8").copy()
    else:
        imp = np.zeros(len(df), dtype="int8")
    imp[fixed] = 1

    df[TIME_COL] = values
    df[FLAG_COL] = imp
    return df, int(fixed.sum()), int((invalid & ~fixed).sum())


def years_to_complete(day_keys: set[str], min_days_pct: float) -> list[tuple[int, float, int, int, set[str]]]:
    """Años ISO presentes que alcanzan el umbral de días."""
    years = sorted({date.fromisoformat(day).isocalendar().year for day in day_keys})
    selected = []
    for year in years:
        _, _, year_day_keys, _ = year_grid(year)
        present = len(day_keys & year_day_keys)
        total = len(year_day_keys)
        pct = (present / total * 100.0) if total else 0.0
        if pct + 1e-12 >= min_days_pct:
            selected.append((year, pct, present, total, year_day_keys))
    return selected


def build_year_report(
    parsed: pd.Series,
    imp: np.ndarray,
    added_by_year: dict[int, int],
    min_days_pct: float,
) -> list[dict[str, object]]:
    valid = parsed.dropna()
    if valid.empty:
        return []
    observed = pd.DataFrame({"ts": valid, "imp": imp[valid.index.to_numpy()]})
    observed["iso_year"] = observed["ts"].dt.isocalendar().year.astype(int)
    observed["date"] = observed["ts"].dt.date

    rows = []
    for iso_year, group in observed.groupby("iso_year", sort=True):
        _, _, year_day_keys, _ = year_grid(int(iso_year))
        present_days = int(group["date"].nunique())
        present_day_keys = {d.strftime("%Y-%m-%d") for d in group["date"].unique()}
        expected_days = len(year_day_keys)
        missing_days = max(expected_days - present_days, 0)
        present_pct = (present_days / expected_days * 100.0) if expected_days else 0.0
        added = int(added_by_year.get(int(iso_year), 0))
        expected_rows = expected_days * 24 * 60 // STEP_MINUTES
        present_rows = int(len(group)) + added
        imputed_rows = int(pd.to_numeric(group["imp"], errors="coerce").fillna(0).astype(int).sum()) + added
        rows.append({
            "iso_year": int(iso_year),
            "complete": present_pct + 1e-12 >= min_days_pct,
            "expected_days": expected_days,
            "present_days": present_days,
            "present_days_pct": round(present_pct, 6),
            "missing_days": missing_days,
            "missing_days_pct": round(100.0 - present_pct, 6),
            "expected_rows": expected_rows,
            "present_rows": present_rows,
            "added_rows": added,
            "imputed_rows": imputed_rows,
        })
    return rows


def complete_timestamps(df: pd.DataFrame, min_days_pct: float) -> tuple[pd.DataFrame, int, dict[int, int]]:
    if df.empty or TIME_COL not in df.columns:
        return df, 0, {}

    parsed = parse_timestamps(df[TIME_COL])
    day_keys = set(parsed.dropna().dt.strftime("%Y-%m-%d"))
    selected = years_to_complete(day_keys, min_days_pct)
    if not selected:
        return df, 0, {}

    columns = list(df.columns)
    added_rows: list[dict[str, object]] = []
    added_by_year: dict[int, int] = {}

    for positions in group_positions(df):
        pos = np.asarray(positions, dtype=np.int64)
        group_times = parsed.iloc[pos]
        valid = group_times.notna().to_numpy()
        if not valid.any():
            continue
        present = set(group_times.loc[valid].dt.strftime(TS_FORMAT))

        template = df.iloc[int(pos[0])].to_dict()
        for year, _, _, _, _ in selected:
            moments, keys, _, _ = year_grid(year)
            missing_idx = [i for i, key in enumerate(keys) if key not in present]
            if not missing_idx:
                continue
            added_by_year[year] = added_by_year.get(year, 0) + len(missing_idx)
            for i in missing_idx:
                ts = moments[i]
                row = dict(template)
                row[TIME_COL] = keys[i]
                if ID_COL in row:
                    # mantener id del grupo
                    row[ID_COL] = df.iloc[int(pos[0])][ID_COL]
                if VALUE_COL in row:
                    row[VALUE_COL] = ""
                if HP_COL in row:
                    row[HP_COL] = ""
                if OTHER_COL in row:
                    row[OTHER_COL] = ""
                if "date" in row:
                    row["date"] = ts.strftime("%Y-%m-%d")
                if "weekday" in row:
                    row["weekday"] = int(ts.isocalendar().weekday)
                if "iso_week" in row:
                    row["iso_week"] = int(ts.isocalendar().week)
                if "iso_year" in row:
                    row["iso_year"] = int(ts.isocalendar().year)
                if "hora" in row:
                    row["hora"] = int(ts.hour)
                if "minutos" in row:
                    row["minutos"] = int(ts.minute)
                if FLAG_COL in row:
                    row[FLAG_COL] = 1
                added_rows.append(row)

    if not added_rows:
        return df, 0, {}

    out = pd.concat([df, pd.DataFrame(added_rows, columns=columns)], ignore_index=True)
    return out, len(added_rows), added_by_year


def process_file(csv_path: Path, min_days_pct: float) -> tuple[bool, str, int, int, int, list[dict[str, object]]]:
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        fixed_df, fixed, unresolved = fix_timestamps(df)

        parsed_before = parse_timestamps(fixed_df[TIME_COL])
        imp_before = pd.to_numeric(fixed_df.get(FLAG_COL, 0), errors="coerce").fillna(0).to_numpy(dtype="int8")
        fixed_df, added, added_by_year = complete_timestamps(fixed_df, min_days_pct)

        report_rows = build_year_report(parsed_before, imp_before, added_by_year, min_days_pct)
        for row in report_rows:
            row["file"] = csv_path.name

        sort_cols = [ID_COL, TIME_COL] if ID_COL in fixed_df.columns else [TIME_COL]
        fixed_df = fixed_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        # Recalcular columnas temporales si existen y timestamp es válido.
        parsed = parse_timestamps(fixed_df[TIME_COL])
        valid = parsed.notna()
        if valid.any():
            iso = parsed.dt.isocalendar()
            if "weekday" in fixed_df.columns:
                fixed_df.loc[valid, "weekday"] = iso.loc[valid, "day"].astype(int).astype(str).to_numpy()
            if "iso_week" in fixed_df.columns:
                fixed_df.loc[valid, "iso_week"] = iso.loc[valid, "week"].astype(int).astype(str).to_numpy()
            if "iso_year" in fixed_df.columns:
                fixed_df.loc[valid, "iso_year"] = iso.loc[valid, "year"].astype(int).astype(str).to_numpy()
            if "hora" in fixed_df.columns:
                fixed_df.loc[valid, "hora"] = parsed.loc[valid].dt.hour.astype(int).astype(str).to_numpy()
            if "minutos" in fixed_df.columns:
                fixed_df.loc[valid, "minutos"] = parsed.loc[valid].dt.minute.astype(int).astype(str).to_numpy()
            if "date" in fixed_df.columns:
                # solo rellenar si está vacío
                empty_date = fixed_df["date"].astype(str).str.strip() == ""
                fill = valid & empty_date
                fixed_df.loc[fill, "date"] = parsed.loc[fill].dt.strftime("%Y-%m-%d")

        tmp_out = csv_path.with_suffix(csv_path.suffix + ".tmp")
        fixed_df.to_csv(tmp_out, index=False)
        tmp_out.replace(csv_path)

        parts = [f"timestamps reparados={fixed}", f"filas añadidas={added}"]
        if unresolved:
            parts.append(f"sin reparar={unresolved}")
        return True, ", ".join(parts), fixed, unresolved, added, report_rows
    except Exception as e:
        return False, f"ERROR: {e}", 0, 0, 0, []


def _worker(args: tuple[Path, float]) -> tuple[bool, str, int, int, int, list[dict[str, object]]]:
    csv_path, min_days_pct = args
    return process_file(csv_path, min_days_pct)


def write_report(report_rows: list[dict[str, object]], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for row in sorted(report_rows, key=lambda r: (str(r.get("file", "")), int(r.get("iso_year", 0)))):
            writer.writerow({col: row.get(col, "") for col in REPORT_COLUMNS})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PATH),
        help=f"Archivo .csv o carpeta a procesar (por defecto: {DEFAULT_PATH})",
    )
    parser.add_argument("-w", "--workers", type=int, default=8, help="Procesos en paralelo (por defecto: 8)")
    parser.add_argument("--limit-files", type=int, default=None, help="Procesar solo los primeros N archivos. Para pruebas")
    parser.add_argument(
        "--min-days-pct",
        type=float,
        default=MIN_PRESENT_DAYS_PCT,
        help=f"Porcentaje mínimo de días para completar un año ISO (por defecto: {MIN_PRESENT_DAYS_PCT:g})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Ruta del CSV resumen. Por defecto: <carpeta>/ordered_files.iso_years.csv",
    )
    parser.add_argument("--no-report", action="store_true", help="No generar el CSV resumen de años ISO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.path)
    if not target.exists():
        print(f"Error: no existe {target}", file=sys.stderr)
        return 1
    if args.workers < 1:
        print("Error: --workers debe ser mayor que 0.", file=sys.stderr)
        return 1
    if args.limit_files is not None and args.limit_files < 1:
        print("Error: --limit-files debe ser mayor que 0.", file=sys.stderr)
        return 1
    if not (0 < args.min_days_pct <= 100):
        print("Error: --min-days-pct debe estar entre 0 y 100.", file=sys.stderr)
        return 1

    csv_files = find_csv_files(target)
    if args.limit_files is not None:
        csv_files = csv_files[: args.limit_files]
    if not csv_files:
        print(f"No se encontraron archivos .csv en {target}")
        return 0

    print(
        f"Procesando {len(csv_files)} archivo(s) con {args.workers} proceso(s)...",
        flush=True,
    )
    print(f"Umbral de cobertura por año ISO: >= {args.min_days_pct:g}%", flush=True)

    ok_count = 0
    fail_count = 0
    total_fixed = 0
    total_unresolved = 0
    total_added = 0
    report_rows: list[dict[str, object]] = []
    tasks = [(path, args.min_days_pct) for path in csv_files]

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, (csv_file, result) in enumerate(zip(csv_files, executor.map(_worker, tasks)), 1):
            success, msg, fixed, unresolved, added, file_rows = result
            status = "OK" if success else "FAIL"
            print(f"[{i}/{len(csv_files)}] {status} {csv_file.name}: {msg}", flush=True)
            if success:
                ok_count += 1
                total_fixed += fixed
                total_unresolved += unresolved
                total_added += added
                report_rows.extend(file_rows)
            else:
                fail_count += 1

    print(
        f"\nCompletado: {ok_count} OK, {fail_count} errores, "
        f"{total_fixed} timestamps reparados, {total_unresolved} sin reparar, "
        f"{total_added} filas añadidas"
    )

    if not args.no_report:
        report_path = args.report
        if report_path is None:
            report_dir = target.parent if target.is_file() else target
            report_path = report_dir / f"{target.stem}{REPORT_SUFFIX}" if target.is_file() else report_dir / f"ordered_files{REPORT_SUFFIX}"
        write_report(report_rows, report_path)
        print(f"Resumen ISO: {report_path}")

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
