"""Rellena huecos de energy en SAVE imputando deltas por weekday/hora/minuto.

Ejemplo:
  python3 apply_locf.py locf_files -o locf_files_out -w 8 --limit-files 2 -f
  python3 apply_locf.py ordered_files -o locf_files -w 8 -f
  # ruta            : CSV o carpeta de entrada (por defecto: ../SAVE/save/ordered_files)
  # -o locf_files   : directorio de salida (por defecto: locf_files junto a la entrada)
  # --in-place      : alternativa a -o para sobrescribir la entrada
  # -w 8            : procesos en paralelo (por defecto: 8)
  # --limit-files 2 : solo los primeros 2 archivos, para pruebas
  # -f              : rehacer salidas existentes

SAVE guarda `energy` como lectura acumulada del contador (Wh). Imputar el
acumulado directamente puede romper la monotonicidad. Por eso este script:

1. Calcula el delta por intervalo (Wh) entre lecturas consecutivas del mismo id:
   `delta_t = energy_t - energy_{t-1}`.
2. Imputa deltas faltantes con la media de vecinos reales del mismo
   weekday+hora+minuto (misma franja horaria/semanal) dentro de la misma serie.
3. Reconstruye `energy` acumulado sumando deltas imputados sobre la última
   lectura conocida.

Añade/actualiza la columna `true_wh` con el delta (Wh) de cada intervalo.
La columna `imp` queda a 1 en filas imputadas/reconstruidas.
"""

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = Path("ordered_files")
DEFAULT_OUTPUT_NAME = "locf_files"

ID_COL = "id"
ALT_ID_COL = "bmg_id"
TIME_COL = "timestamp_local"
VALUE_COL = "energy"
FLAG_COL = "imp"
DELTA_COL = "true_wh"

STEP_MINUTES = 15
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def to_float(value: object) -> float:
    """Convierte a float; devuelve nan si el texto no es un número."""
    try:
        if value is None:
            return np.nan
        s = str(value).strip()
        if s == "" or s.lower() in {"nan", "none", "null"}:
            return np.nan
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def format_num(value: float) -> str:
    """Escribe números sin ceros sobrantes ni artefactos de coma flotante."""
    if not np.isfinite(value):
        return ""
    # evitar notación científica innecesaria y ruido float
    return format(float(value), ".12g")


def natural_sort_key(path: Path) -> list[int | str]:
    """Ordena números de forma natural: 1, 2, 10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Convierte timestamp_local a datetime naive."""
    text = series.astype("string").str.strip()
    return pd.to_datetime(text, errors="coerce", utc=False)


def id_column(df: pd.DataFrame) -> str | None:
    if ID_COL in df.columns:
        return ID_COL
    if ALT_ID_COL in df.columns:
        return ALT_ID_COL
    return None


def group_positions(df: pd.DataFrame) -> list[np.ndarray]:
    """Posiciones de las filas de cada serie (por id)."""
    col = id_column(df)
    if col is None:
        return [np.arange(len(df))]
    return [
        np.asarray(positions, dtype=np.int64)
        for positions in df.groupby(col, sort=False, dropna=False).indices.values()
    ]


def find_csv_files(target: Path) -> list[Path]:
    """Devuelve los CSV reales, sin temporales ni duplicados de macOS."""
    if target.is_file():
        return [target]
    return sorted(
        (
            path
            for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak", ".iso_years.csv"))
            and "__MACOSX" not in path.parts
        ),
        key=natural_sort_key,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rellena huecos de energy imputando deltas por weekday/hora/minuto "
            "y reconstruye el acumulado; añade true_wh"
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_INPUT_DIR),
        help="CSV o directorio a procesar. Por defecto ordered_files",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help=(
            "Directorio de destino. Por defecto crea 'locf_files' al mismo nivel "
            "que el CSV o directorio de entrada"
        ),
    )
    parser.add_argument(
        "--in-place", action="store_true", help="Sobrescribe los CSV de entrada",
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=8,
        help="Número de procesos en paralelo (por defecto: 8)",
    )
    parser.add_argument(
        "--limit-files", type=int, default=None,
        help="Procesar solo los primeros N archivos. Para pruebas",
    )
    parser.add_argument(
        "-f", "--force", action="store_true",
        help="Rehacer archivos de salida existentes",
    )
    return parser.parse_args(argv)


def build_same_slot_table(
    delta: np.ndarray,
    real: np.ndarray,
    times_sorted: np.ndarray,
) -> tuple[dict[tuple[int, int, int], np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Precalcula buckets por (weekday,hora,minuto) para consultas rápidas."""
    moments = pd.DatetimeIndex(times_sorted.astype("datetime64[ns]"))
    weekday = moments.isocalendar().day.to_numpy(dtype=np.int64)
    hour = moments.hour.to_numpy(dtype=np.int64)
    minute = moments.minute.to_numpy(dtype=np.int64)

    buckets: dict[tuple[int, int, int], list[int]] = {}
    for position in real:
        val = float(delta[position])
        if not np.isfinite(val) or val < 0:
            continue
        key = (int(weekday[position]), int(hour[position]), int(minute[position]))
        buckets.setdefault(key, []).append(int(position))
    table = {key: np.asarray(values, dtype=np.int64) for key, values in buckets.items()}
    return table, weekday, hour, minute


def estimate_from_table(
    delta: np.ndarray,
    table: dict[tuple[int, int, int], np.ndarray],
    weekday: np.ndarray,
    hour: np.ndarray,
    minute: np.ndarray,
    missing: np.ndarray,
) -> np.ndarray:
    """Estima deltas para posiciones faltantes usando tabla same-slot preconstruida."""
    estimate = np.full(missing.size, np.nan, dtype=float)
    if missing.size == 0 or not table:
        return estimate
    for index, position in enumerate(missing):
        pos = int(position)
        key = (int(weekday[pos]), int(hour[pos]), int(minute[pos]))
        candidates = table.get(key)
        if candidates is None or candidates.size == 0:
            continue
        right_idx = int(np.searchsorted(candidates, pos, side="right"))
        left_val = np.nan
        right_val = np.nan
        if right_idx > 0:
            left_val = float(delta[candidates[right_idx - 1]])
        if right_idx < candidates.size:
            right_val = float(delta[candidates[right_idx]])
        if np.isfinite(left_val) and np.isfinite(right_val):
            estimate[index] = (left_val + right_val) / 2.0
        elif np.isfinite(left_val):
            estimate[index] = left_val
        elif np.isfinite(right_val):
            estimate[index] = right_val
    return estimate


def apply_locf(
    df: pd.DataFrame, previous_flags: np.ndarray | None = None
) -> tuple[pd.DataFrame, int, int, int, int]:
    """Imputa deltas faltantes y reconstruye energy.

    Devuelve DataFrame, celdas nuevas imputadas, filas ya imputadas antes,
    celdas sin imputar y timestamps no válidos.
    """
    if TIME_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIME_COL}'")
    if VALUE_COL not in df.columns:
        raise ValueError(f"Falta la columna '{VALUE_COL}'")

    timestamps = parse_timestamps(df[TIME_COL])
    valid_timestamps = timestamps.notna().to_numpy()
    invalid = int((~valid_timestamps).sum())
    times = timestamps.to_numpy(dtype="datetime64[ns]").astype("int64")

    imputed_mask = np.zeros(len(df), dtype=bool)
    new_imputed = 0
    unfilled = 0

    energy_raw = df[VALUE_COL].to_numpy(dtype=object)
    energy = np.array([to_float(v) for v in energy_raw], dtype=float)
    true_wh = np.full(len(df), np.nan, dtype=float)

    for positions in group_positions(df):
        pos = positions[valid_timestamps[positions]]
        if pos.size == 0:
            continue

        # ordenar por tiempo dentro del grupo
        order = np.argsort(times[pos], kind="stable")
        pos = pos[order]
        e = energy[pos].copy()
        missing_e = ~np.isfinite(e)

        # deltas reales donde hay energía actual y anterior
        d = np.full(pos.size, np.nan, dtype=float)
        for i in range(1, pos.size):
            if np.isfinite(e[i]) and np.isfinite(e[i - 1]):
                d[i] = e[i] - e[i - 1]

        # deltas "reales" utilizables para vecinos: finitos y no negativos
        real_idx = np.flatnonzero(np.isfinite(d) & (d >= 0))
        table, weekday, hour, minute = build_same_slot_table(d, real_idx, times[pos])

        # Imputar gaps (energy faltante) usando perfil same weekday/hora/minuto.
        # Si el gap está acotado por una lectura real posterior, se escalan los
        # deltas estimados para que sumen exactamente (E_next - E_prev) >= 0.
        i = 1
        while i < pos.size:
            if not missing_e[i]:
                i += 1
                continue
            # encontrar bloque contiguo de faltantes
            j = i
            while j < pos.size and missing_e[j]:
                j += 1
            # gap es [i, j)
            prev_known = i - 1 if (i - 1 >= 0 and np.isfinite(e[i - 1])) else None
            next_known = j if (j < pos.size and np.isfinite(e[j])) else None

            gap_idx = np.arange(i, j, dtype=np.int64)
            est = estimate_from_table(d, table, weekday, hour, minute, gap_idx)
            est = np.where(np.isfinite(est) & (est >= 0), est, np.nan)

            if prev_known is not None and next_known is not None:
                total = float(e[next_known] - e[prev_known])
                if total < 0:
                    # inconsistencia real (contador/reset/DST raro): no forzar negativo
                    total = 0.0
                # incluir también el delta del slot next_known (j) como parte del reparto
                full_idx = np.arange(i, j + 1, dtype=np.int64)  # incluye j (next_known)
                est_full = estimate_from_table(d, table, weekday, hour, minute, full_idx)
                est_full = np.where(np.isfinite(est_full) & (est_full >= 0), est_full, np.nan)
                if np.all(~np.isfinite(est_full)):
                    est_full = np.ones(full_idx.size, dtype=float)
                else:
                    fill_val = float(np.nanmean(est_full))
                    if not np.isfinite(fill_val) or fill_val < 0:
                        fill_val = 1.0
                    est_full = np.where(np.isfinite(est_full), est_full, fill_val)
                s = float(np.sum(est_full))
                if s <= 0:
                    est_full = np.ones(full_idx.size, dtype=float)
                    s = float(np.sum(est_full))
                est_full = est_full * (total / s)

                # asignar deltas a i..j (inclusive) y reconstruir
                for k, idxg in enumerate(full_idx):
                    d[idxg] = float(est_full[k])
                for idxg in range(i, j):
                    e[idxg] = e[idxg - 1] + d[idxg]
                    imputed_mask[pos[idxg]] = True
                    new_imputed += 1
                # asegurar consistencia con real next_known
                e[j] = e[next_known]
                d[j] = e[j] - e[j - 1] if np.isfinite(e[j - 1]) else d[j]
            elif prev_known is not None:
                # gap abierto al final: usar estimación directa (idea 1)
                for k, idxg in enumerate(gap_idx):
                    delta_est = est[k]
                    if np.isfinite(delta_est) and delta_est >= 0 and np.isfinite(e[idxg - 1]):
                        e[idxg] = e[idxg - 1] + delta_est
                        d[idxg] = delta_est
                        imputed_mask[pos[idxg]] = True
                        new_imputed += 1
                    else:
                        unfilled += 1
            else:
                # gap al inicio (sin previo conocido): se resuelve en pasada hacia atrás
                pass

            i = j + 1

        # Para filas reales cuyo delta quedó nan por hueco previo, calcular delta
        # respecto al valor reconstruido/anterior disponible (si ahora existe).
        for i in range(1, pos.size):
            if not np.isfinite(d[i]) and np.isfinite(e[i]) and np.isfinite(e[i - 1]):
                d[i] = e[i] - e[i - 1]

        # reconstrucción hacia atrás para prefijo faltante
        first_known = None
        for k in range(pos.size):
            if np.isfinite(e[k]):
                first_known = k
                break
        if first_known is not None and first_known > 0:
            real_idx2 = np.flatnonzero(np.isfinite(d) & (d >= 0))
            if real_idx2.size > 0 and not table:
                table, weekday, hour, minute = build_same_slot_table(d, real_idx2, times[pos])
            gap_idx = np.arange(1, first_known + 1, dtype=np.int64)  # deltas 1..first_known
            est = estimate_from_table(d, table, weekday, hour, minute, gap_idx)
            est = np.where(np.isfinite(est) & (est >= 0), est, np.nan)
            if np.all(~np.isfinite(est)):
                # sin referencia: no podemos reconstruir hacia atrás de forma segura
                for k in range(0, first_known):
                    if missing_e[k]:
                        unfilled += 1
            else:
                fill_val = float(np.nanmean(est))
                if not np.isfinite(fill_val) or fill_val < 0:
                    fill_val = 0.0
                est = np.where(np.isfinite(est), est, fill_val)
                for k, idxg in enumerate(gap_idx):
                    d[idxg] = float(est[k])
                for idxg in range(first_known, 0, -1):
                    if np.isfinite(e[idxg - 1]):
                        continue
                    delta_est = d[idxg]
                    if np.isfinite(delta_est) and delta_est >= 0 and np.isfinite(e[idxg]):
                        e[idxg - 1] = e[idxg] - delta_est
                        if missing_e[idxg - 1]:
                            imputed_mask[pos[idxg - 1]] = True
                            new_imputed += 1
                    elif missing_e[idxg - 1]:
                        unfilled += 1

        # recomputar deltas donde falten y haya valores contiguos
        for i in range(1, pos.size):
            if not np.isfinite(d[i]) and np.isfinite(e[i]) and np.isfinite(e[i - 1]):
                d[i] = e[i] - e[i - 1]

        energy[pos] = e
        true_wh[pos] = d

    previous_imputed = int(np.count_nonzero(previous_flags)) if previous_flags is not None else 0
    if previous_flags is not None:
        imputed_mask |= previous_flags

    result = df.copy()
    # escribir energy
    out_energy = []
    for v in energy:
        out_energy.append(format_num(v) if np.isfinite(v) else "")
    result[VALUE_COL] = out_energy

    # escribir true_wh
    out_delta = []
    for v in true_wh:
        out_delta.append(format_num(v) if np.isfinite(v) else "")
    result[DELTA_COL] = out_delta

    result[FLAG_COL] = imputed_mask.astype("int8")
    return result, new_imputed, previous_imputed, unfilled, invalid


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Escribe el CSV de forma atómica."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def process_file(path: Path, output_path: Path, force: bool) -> tuple[str, str]:
    """Procesa un CSV. Devuelve (nombre, mensaje)."""
    if output_path.exists() and not force:
        return path.name, "skip (ya existe, usa -f)"

    try:
        df = pd.read_csv(path, low_memory=False)

        # normalizar nombre de id
        if ALT_ID_COL in df.columns and ID_COL not in df.columns:
            df = df.rename(columns={ALT_ID_COL: ID_COL})

        previous_flags = None
        if FLAG_COL in df.columns:
            previous_flags = pd.to_numeric(df[FLAG_COL], errors="coerce").fillna(0).to_numpy() != 0

        result, new_imputed, previous_imputed, unfilled, invalid = apply_locf(df, previous_flags)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(result, output_path)

        msg = (
            f"ok ({len(result):,} filas, {new_imputed:,} imputadas nuevas, "
            f"{previous_imputed:,} ya imputadas, {unfilled:,} sin rellenar, {invalid:,} ts inválidos)"
        )
        return path.name, msg
    except Exception as exc:
        return path.name, f"ERROR: {exc}"


def resolve_output_path(path: Path, output_dir: Path | None, in_place: bool) -> Path:
    if in_place:
        return path
    if output_dir is None:
        base = path if path.is_dir() else path.parent
        output_dir = base / DEFAULT_OUTPUT_NAME
    if path.is_file():
        return output_dir / path.name
    # directory mode handled by caller
    return output_dir / path.name


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.path)
    if not target.exists():
        print(f"No existe la ruta: {target}", file=sys.stderr)
        return 2

    files = find_csv_files(target)
    if not files:
        print(f"No se encontraron CSV en: {target}", file=sys.stderr)
        return 2

    if args.limit_files is not None:
        files = files[: args.limit_files]

    if args.in_place:
        output_dir = None
    else:
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            # crear locf_files al mismo nivel que la ruta de entrada
            base = target.parent if target.is_dir() else target.parent
            output_dir = base / DEFAULT_OUTPUT_NAME
        output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for path in files:
        if args.in_place:
            out = path
        else:
            assert output_dir is not None
            out = output_dir / path.name
        tasks.append((path, out, args.force))

    workers = max(1, args.workers)
    if workers == 1 or len(tasks) == 1:
        results = [process_file(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(process_file, *zip(*tasks)))

    ok = 0
    errors = 0
    for name, msg in results:
        print(f"{name}: {msg}")
        if msg.startswith("ERROR"):
            errors += 1
        else:
            ok += 1

    print(f"\nListo. {ok} archivos OK, {errors} con error.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
