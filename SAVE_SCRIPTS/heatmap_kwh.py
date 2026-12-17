"""Muestra un CSV de consumos de SAVE como mapa de calor por día y slot de 15 min."""

# Ejemplo:
#   python3 heatmap_kwh.py locf_files --save mapa.png --html mapa.html --no-show
#   # CSV o carpeta        : CSV o carpeta a visualizar (por defecto: locf_files)
#   # --save mapa.png      : guardar el PNG (por defecto: temporal en /tmp)
#   # --html mapa.html     : generar además HTML interactivo
#   # --no-show            : generar el PNG sin abrir el visor
#   # --png-width 6        : ancho por día en px (por defecto: 6)
#   # --png-height 6       : alto por slot de 15 min en px (por defecto: 6)
#   # --png-scale 3        : sobremuestreo antialiasing (por defecto: x3)
#   # --id A1956600034     : filtrar por un id de contador/hogar
#   # --value-col COL      : columna de valor (por defecto: energy)
#   # --agg mean           : suma o media al agrupar ids (por defecto: sum)
#   # --date-from/--date-to: rango de fechas YYYY-MM-DD, inclusive
#   # --iso-year 2017      : año ISO completo (por defecto: el año con más datos)
#   # --list-years         : listar qué años ISO están completos en cada archivo y salir
#   # --vmax 2.5           : tope fijo de la escala (por defecto: --percentile)
#   # --percentile 95      : percentil para la escala (por defecto: 95)
#   # --cell-width 11      : ancho por día en el HTML (por defecto: 11)
#   # --cell-height 5      : alto por slot en el HTML (por defecto: 5)
#   # --no-delta           : usar el valor tal cual (no calcular delta de consumo)
#
# El script espera los CSV de SAVE (raw nax-*.csv o procesados en
# ordered_files/locf_files), con columnas como: bmg_id/id, timestamp_local,
# energy, iso_year, imp. Usa timestamp_local (hora local UK, Europe/London,
# sin zona horaria) y slots de 15 minutos. Si la ruta es una carpeta, agrega
# todos los ids. Por defecto elige el año ISO con más datos.
#
# IMPORTANTE: en SAVE `energy` es una lectura acumulada del contador (Wh). El
# heatmap calcula el consumo por intervalo como la diferencia entre lecturas
# consecutivas del mismo id (deltas negativos/resets se descartan).
#
# SAVE usa la hora local del Reino Unido. Al atrasar el reloj en otoño puede
# haber timestamps locales duplicados; el heatmap los agrupa por (id, timestamp)
# y usa su media, de modo que cada slot del mapa muestra un único valor.

from __future__ import annotations

import argparse
import html
import os
import platform
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

TIMESTAMP_COL = "timestamp_local"
ID_COL = "id"
ALT_ID_COL = "bmg_id"
DEFAULT_VALUE_COL = "energy"
DEFAULT_STEP_MINUTES = 15
CHUNK_SIZE = 1_000_000
DEFAULT_PATH = Path("locf_files")

# Paleta YlOrRd (amarillo -> naranja -> rojo), como en prueba.png.
COLORMAP = [
    (0.000, (255, 255, 204)),
    (0.125, (255, 237, 160)),
    (0.250, (254, 217, 118)),
    (0.375, (254, 178, 76)),
    (0.500, (253, 141, 60)),
    (0.625, (252, 78, 42)),
    (0.750, (227, 26, 28)),
    (0.875, (189, 0, 38)),
    (1.000, (128, 0, 38)),
]
NO_DATA_COLOR = (70, 70, 70)


def slot_label(slot: int, step_minutes: int = DEFAULT_STEP_MINUTES) -> str:
    """Etiqueta HH:MM del timestamp real del slot (0 = 00:00, 95 = 23:45 con paso 15)."""
    total = slot * step_minutes
    return f"{total // 60:02d}:{total % 60:02d}"


def axis_label(slot: int, slots_per_hour: int) -> str | None:
    """Etiqueta del eje Y: solo en horas exactas del timestamp real."""
    if slot % slots_per_hour == 0:
        return f"{slot // slots_per_hour:02d}:00"
    return None


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Convierte timestamp_local a datetime naive (hora local UK, sin TZ)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    missing = parsed.isna() & text.notna() & (text != "<NA>")
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(text[missing], errors="coerce", utc=False)
    return parsed


def find_csv_files(target: Path) -> list[Path]:
    """Devuelve los CSV reales, sin temporales ni duplicados de macOS."""
    if target.is_file():
        return [target]
    return sorted(
        (
            path for path in target.rglob("*.csv")
            if not path.name.startswith((".", "._"))
            and not path.name.endswith((".tmp", ".bak", ".iso_years.csv"))
            and "__MACOSX" not in path.parts
        )
    )


def read_header(path: Path) -> list[str]:
    """Nombres de columna del CSV sin cargarlo entero."""
    return list(pd.read_csv(path, nrows=0).columns)


def first_csv(csv_path: Path) -> Path:
    """Primer CSV de la ruta, con un error claro si no hay ninguno."""
    files = find_csv_files(csv_path)
    if not files:
        raise FileNotFoundError(f"No existe la ruta o no contiene CSV: {csv_path}")
    return files[0]


def resolve_value_columns(
    header: list[str], args: argparse.Namespace,
) -> str:
    """Devuelve la columna de valor.

    Prioridad:
    - --value-col si se indica.
    - true_wh (delta Wh por intervalo) si existe (generado por apply_locf.py).
    - energy / otras columnas conocidas.
    """
    if args.value_col:
        column = args.value_col
        if column not in header:
            raise ValueError(
                f"La columna '{column}' no existe en el CSV. Columnas: {', '.join(header)}"
            )
        return column

    for candidate in ("true_wh", DEFAULT_VALUE_COL, "value_kwh", "offtake_kwh", "KWH/hh (per half hour) "):
        if candidate in header:
            return candidate
    raise ValueError(
        f"No se encontró columna de valor. Columnas: {', '.join(header)}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_path", nargs="?", default=str(DEFAULT_PATH),
                   help=f"CSV o carpeta a visualizar (por defecto: {DEFAULT_PATH})")
    p.add_argument("--save", help="Guardar el PNG en esta ruta (por defecto: fichero temporal en /tmp)")
    p.add_argument("--html", help="Generar también un HTML interactivo en esta ruta")
    p.add_argument("--no-show", action="store_true", help="Generar el PNG pero no abrir el visor")
    p.add_argument("--png-width", type=int, default=6, help="Ancho de cada día en el PNG (por defecto: 6 px)")
    p.add_argument("--png-height", type=int, default=6, help="Alto de cada slot de 15 min en el PNG (por defecto: 6 px)")
    p.add_argument("--png-scale", type=int, default=3, help="Sobremuestreo para antialiasing (por defecto: x3)")
    p.add_argument("--id", dest="meter_id", help="Filtrar por un id de contador/hogar")
    p.add_argument("--value-col", default=None,
                   help=f"Columna con el valor (por defecto: {DEFAULT_VALUE_COL})")
    p.add_argument(
        "--agg", choices=("sum", "mean"), default="sum",
        help="Cómo agregar varios ids en el mismo slot: suma o media (por defecto: sum)",
    )
    p.add_argument("--date-from", help="Fecha mínima (YYYY-MM-DD), inclusive")
    p.add_argument("--date-to", help="Fecha máxima (YYYY-MM-DD), inclusive")
    p.add_argument(
        "--iso-year", type=int, default=None,
        help="Año ISO a mostrar (por defecto: el año con más datos)",
    )
    p.add_argument(
        "--list-years", action="store_true",
        help="Mostrar qué años ISO están completos en cada CSV (con o sin imputados) y salir",
    )
    p.add_argument(
        "--vmax", type=float, default=None,
        help="Tope fijo de la escala de color. Si se omite, se usa --percentile",
    )
    p.add_argument(
        "--percentile", type=float, default=95,
        help="Percentil usado como upper whisker para la escala (por defecto: 95)",
    )
    p.add_argument("--cell-width", type=int, default=11, help="Ancho de cada día en el HTML (por defecto: 11 px)")
    p.add_argument("--cell-height", type=int, default=5, help="Alto de cada slot de 15 min en el HTML (por defecto: 5 px)")
    p.add_argument(
        "--no-delta", action="store_true",
        help="No convertir lecturas acumuladas a consumo por intervalo (usar el valor tal cual)",
    )
    return p.parse_args()


def read_filtered_frames(
    files: list[Path],
    value_col: str,
    iso_year: int | None,
    meter_id: str | None = None,
) -> pd.DataFrame:
    """Lee por bloques los ficheros y devuelve solo las filas necesarias.

    Cada bloque se agrega por (timestamp_local, id) para no acumular todos los CSV
    en memoria. El resultado lleva las columnas `_sum` y `_count` por grupo.
    """
    usecols = {TIMESTAMP_COL, value_col, ID_COL, ALT_ID_COL, "iso_year"}

    has_id = False
    parts: list[pd.DataFrame] = []
    total = len(files)
    for index, path in enumerate(files, 1):
        if total > 1 and (index == 1 or index % 250 == 0 or index == total):
            print(f"Leyendo [{index}/{total}] {path.name}", file=sys.stderr, flush=True)

        for chunk in pd.read_csv(
            path, usecols=lambda c: c in usecols, dtype=str,
            keep_default_na=False, chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            if chunk.empty:
                continue
            if ALT_ID_COL in chunk.columns and ID_COL not in chunk.columns:
                chunk = chunk.rename(columns={ALT_ID_COL: ID_COL})
            if "iso_year" in chunk.columns and iso_year is not None:
                years = pd.to_numeric(chunk["iso_year"], errors="coerce")
                chunk = chunk.loc[years == iso_year]
                if chunk.empty:
                    continue
            if meter_id is not None and ID_COL in chunk.columns:
                chunk = chunk.loc[chunk[ID_COL].astype(str) == meter_id]
                if chunk.empty:
                    continue

            has_id = has_id or ID_COL in chunk.columns
            keys = [TIMESTAMP_COL] + ([ID_COL] if ID_COL in chunk.columns else [])
            work = chunk[keys].copy()
            # Parsear antes de agrupar: timestamps locales duplicados (cambio de
            # hora de otoño) comparten el mismo timestamp y deben promediarse.
            work[TIMESTAMP_COL] = parse_timestamps(work[TIMESTAMP_COL])
            work["_value"] = pd.to_numeric(chunk[value_col], errors="coerce")
            work = work.dropna(subset=[TIMESTAMP_COL, "_value"])
            if work.empty:
                continue
            parts.append(
                work.groupby(keys, as_index=False, sort=False)["_value"].agg(
                    _sum="sum", _count="count"
                )
            )

    if not parts:
        return pd.DataFrame(columns=[TIMESTAMP_COL, ID_COL, "_sum", "_count"])
    df = pd.concat(parts, ignore_index=True)
    del parts
    if not has_id:
        df = df.drop(columns=ID_COL)
    return df


def build_slot_matrix(
    csv_path: Path,
    value_col: str,
    meter_id: str | None,
    agg: str,
    date_from: pd.Timestamp | None,
    date_to: pd.Timestamp | None,
    iso_year: int | None,
    step_minutes: int = DEFAULT_STEP_MINUTES,
    use_delta: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Devuelve (matriz slots_por_día x 364/371, información de días, metadatos).

    Cada fila es un slot de `step_minutes` (96 filas con 15 min). Si `iso_year`
    es None, se elige el año ISO con más días presentes.
    """
    files = find_csv_files(csv_path)
    if not files:
        raise FileNotFoundError(f"No se encontraron CSV en: {csv_path}")

    df = read_filtered_frames(files, value_col, iso_year, meter_id)
    if meter_id is not None and ID_COL not in df.columns:
        raise ValueError(f"Falta la columna '{ID_COL}' para filtrar por --id")
    if df.empty and meter_id is not None:
        raise ValueError(f"No hay filas para el id '{meter_id}'")
    if df.empty:
        raise ValueError("No hay filas para el año ISO indicado")

    df[TIMESTAMP_COL] = parse_timestamps(df[TIMESTAMP_COL])
    df = df.loc[df[TIMESTAMP_COL].notna()].copy()

    iso = df[TIMESTAMP_COL].dt.isocalendar()
    if iso_year is None:
        day_year = pd.DataFrame(
            {
                "day": df[TIMESTAMP_COL].dt.date.to_numpy(),
                "year": iso["year"].to_numpy(),
            }
        ).drop_duplicates()
        counts = day_year["year"].value_counts()
        iso_year = int(counts[counts == counts.max()].index.min())

    years = iso["year"].to_numpy()
    df = df[years == iso_year]
    if df.empty:
        raise ValueError(f"No hay filas para el año ISO {iso_year}")

    if date_from is not None:
        df = df[df[TIMESTAMP_COL] >= date_from]
    if date_to is not None:
        df = df[df[TIMESTAMP_COL] <= date_to + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)]
    if df.empty:
        raise ValueError("No quedan filas tras aplicar los filtros de fecha/id")

    n_ids = int(df[ID_COL].nunique()) if ID_COL in df.columns else 1

    # Media de los valores de cada id en el mismo timestamp (DST otoño) y,
    # después, diferencia por id para pasar de lectura acumulada a consumo por
    # intervalo (SAVE: energy es acumulado, típicamente en Wh).
    keys = [TIMESTAMP_COL] + ([ID_COL] if ID_COL in df.columns else [])
    grouped = df.groupby(keys, as_index=False, sort=False).agg(
        _sum=("_sum", "sum"), _count=("_count", "sum"), _max=("_count", "max")
    )
    grouped["_value"] = grouped["_sum"] / grouped["_count"]

    grouped = grouped.sort_values(keys)
    if use_delta:
        # SAVE: `energy` es una lectura acumulada del contador en Wh.
        # El consumo de cada intervalo (15 min) es la diferencia entre lecturas
        # consecutivas del mismo id. Eso da Wh por intervalo (dato a mostrar).
        if ID_COL in grouped.columns:
            grouped["_delta"] = grouped.groupby(ID_COL, sort=False)["_value"].diff()
        else:
            grouped["_delta"] = grouped["_value"].diff()
        # descartar el primer punto de cada serie y resets/negativos
        grouped = grouped[grouped["_delta"].notna() & (grouped["_delta"] >= 0)].copy()
        grouped["_value"] = grouped["_delta"]
    else:
        # valor ya es consumo por intervalo (p.ej. true_wh): descartar negativos
        grouped = grouped[grouped["_value"].notna() & (grouped["_value"] >= 0)].copy()

    slots_per_day = 24 * 60 // step_minutes
    iso = grouped[TIMESTAMP_COL].dt.isocalendar()
    grouped["date"] = grouped[TIMESTAMP_COL].dt.date
    grouped["slot"] = (
        grouped[TIMESTAMP_COL].dt.hour.astype(int) * (60 // step_minutes)
        + (grouped[TIMESTAMP_COL].dt.minute.astype(int) // step_minutes)
    ).astype(int)
    grouped["iso_year"] = iso["year"].to_numpy(dtype=int)
    grouped["iso_week"] = iso["week"].to_numpy(dtype=int)
    grouped["iso_dow"] = iso["day"].to_numpy(dtype=int)

    by_slot = grouped.groupby(
        ["date", "slot", "iso_year", "iso_week", "iso_dow"], as_index=False
    ).agg(
        kwh=("_value", "sum" if agg == "sum" else "mean"),
        file_count=("_max", "max"),
    )

    days = (
        by_slot[["date", "iso_year", "iso_week", "iso_dow"]]
        .drop_duplicates("date")
        .sort_values(["iso_year", "iso_week", "iso_dow"])
        .reset_index(drop=True)
    )
    col_of = {day: i for i, day in enumerate(days["date"])}
    matrix = np.full((slots_per_day, len(days)), np.nan, dtype=float)
    for slot, day, kwh in by_slot[["slot", "date", "kwh"]].itertuples(index=False, name=None):
        matrix[int(slot), col_of[day]] = kwh

    last_week = int(date(iso_year, 12, 28).isocalendar().week)
    full_index = pd.date_range(
        date.fromisocalendar(iso_year, 1, 1),
        date.fromisocalendar(iso_year, last_week, 7),
        freq="D",
    )
    full_iso = full_index.isocalendar()
    full_days = pd.DataFrame({
        "date": [d.date() for d in full_index],
        "iso_year": iso_year,
        "iso_week": full_iso["week"].to_numpy(dtype=int),
        "iso_dow": full_iso["day"].to_numpy(dtype=int),
    })
    padded = np.full((slots_per_day, len(full_days)), np.nan, dtype=float)
    pos = {d: i for i, d in enumerate(full_days["date"])}
    for j, day in enumerate(days["date"]):
        if day in pos:
            padded[:, pos[day]] = matrix[:, j]
    matrix, days = padded, full_days

    unit = value_col
    if value_col.lower() in ("energy", "true_wh"):
        unit = "Wh"
    elif "kwh" in value_col.lower():
        unit = "kWh"
    meta = {
        "file": str(csv_path),
        "meter_id": meter_id,
        "n_ids": n_ids,
        "agg": agg,
        "iso_year": iso_year,
        "value_col": value_col,
        "unit": unit,
        "step_minutes": step_minutes,
        "slots_per_day": slots_per_day,
        "rows": len(grouped),
        "days": len(days),
        "file_count": int(by_slot["file_count"].max()) if not by_slot.empty else 0,
        "total_kwh": float(np.nansum(matrix)),
        "first_day": str(days["date"].iloc[0]) if not days.empty else "",
        "last_day": str(days["date"].iloc[-1]) if not days.empty else "",
    }
    return matrix, days, meta


def normalized_value(value: float, vmax: float) -> float:
    """Normaliza un valor a 0-1 usando vmax como techo; > vmax se recorta a 1."""
    if not np.isfinite(value):
        return float("nan")
    return min(max(value / vmax, 0.0), 1.0) if vmax > 0 else 0.0


def color_of(value: float, vmax: float) -> tuple[int, int, int]:
    """Color de un valor: normalizado a 0-1 solo para mostrarlo."""
    t = normalized_value(value, vmax)
    if not np.isfinite(t):
        return NO_DATA_COLOR
    for (p0, c0), (p1, c1) in zip(COLORMAP, COLORMAP[1:]):
        if t <= p1:
            f = (t - p0) / (p1 - p0)
            return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))  # type: ignore[return-value]
    return COLORMAP[-1][1]


def css_color(color: tuple[int, int, int]) -> str:
    return f"rgb({color[0]},{color[1]},{color[2]})"


def choose_vmax(matrix: np.ndarray, explicit: float | None, percentile: float) -> float:
    """Tope usado al normalizar: --vmax manual o el percentil del fichero.

    El valor devuelto sigue en unidades reales; la normalización a 0-1 se
    hace solo al colorear.
    """
    finite = matrix[np.isfinite(matrix)]
    if explicit is not None:
        return max(float(explicit), 1e-12)
    if finite.size == 0:
        return 1e-12
    return max(float(np.percentile(finite, percentile)), 1e-12)


def render_html(
    matrix: np.ndarray, days: pd.DataFrame, meta: dict, vmax: float, out_path: Path,
    cell_width: int, cell_height: int,
) -> None:
    n_days = len(days)
    slots_per_day = int(meta["slots_per_day"])
    step_minutes = int(meta["step_minutes"])
    slots_per_hour = 60 // step_minutes
    unit = meta.get("unit", "energy")
    cells: list[str] = []
    for day_i, day in enumerate(days.itertuples(index=False)):
        for slot in range(slots_per_day):
            value = matrix[slot, day_i]
            title = (
                f"{day.date} · ISO {day.iso_year}-W{day.iso_week:02d}-{day.iso_dow} · "
                f"{slot_label(slot, step_minutes)} · "
                + (
                    f"{value:.3f} {unit} (normalized {normalized_value(value, vmax):.3f})"
                    if np.isfinite(value) else "no data"
                )
            )
            cls = ["cell"]
            if day.iso_dow == 1:
                cls.append("week-start")
            if slot % slots_per_hour == 0:
                cls.append("hour-start")
            cells.append(
                f'<div class="{" ".join(cls)}" style="background:{css_color(color_of(value, vmax))}" '
                f'data-tip="{html.escape(title, quote=True)}"></div>'
            )

    # X-axis label: ISO week number, centered on each week.
    labels = []
    for start in range(0, n_days, 7):
        span = min(7, n_days - start)
        week = days.iloc[start]["iso_week"]
        labels.append(
            f'<div class="week-label" style="grid-column: span {span}">W{int(week):02d}</div>'
        )

    hour_rows = []
    for slot in range(slots_per_day):
        row_cells = "".join(cells[slot * n_days:(slot + 1) * n_days])
        label = axis_label(slot, slots_per_hour) or ""
        hour_rows.append(f'<div class="hour">{label}</div>{row_cells}')

    gradient = ", ".join(
        f"{css_color(c)} {p * 100:.0f}%" for p, c in COLORMAP
    )
    reference = (
        f"fixed cap {vmax:.3f} {unit}"
        if meta.get("vmax_manual")
        else f"p{meta['percentile']:.0f}={vmax:.3f} {unit}"
    )
    scale_note = (
        f"color scale normalized 0–1 ({reference} → 1.0, "
        f"values ≥ cap in red; real {unit} unchanged)"
    )
    caption = (
        f"{Path(meta['file']).name} · {meta['first_day']} → {meta['last_day']} · "
        f"{meta['days']} {'day' if meta['days'] == 1 else 'days'} · {meta['total_kwh']:,.1f} {unit} total · "
        f"Y axis = {slots_per_day} timestamps/day (00:00, 00:{step_minutes:02d}, ..., 23:{60 - step_minutes:02d}; every {step_minutes} min), "
        f"X axis = ISO week (W01, W02, ...; chronological order"
        + (f", full ISO year {meta['iso_year']}" if meta["iso_year"] is not None else "")
        + f") · {scale_note}"
    )
    if meta["n_ids"] > 1 and meta["meter_id"] is None:
        caption += f" · {meta['n_ids']} ids aggregated with {meta['agg']} (use --id for a single one)"

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>heatmap — {html.escape(Path(meta['file']).name)}</title>
<style>
  body {{ margin: 16px; background: #fff; color: #222; font: 13px system-ui, sans-serif; }}
  h1 {{ font-size: 18px; margin: 0 0 6px; }}
  .meta {{ color: #666; margin: 0 0 10px; }}
  .legend {{ display: flex; align-items: center; gap: 8px; margin-bottom: 12px; color: #555; }}
  .bar {{ width: 260px; height: 10px; border: 1px solid #999; background: linear-gradient(to right, {gradient}); }}
  .scroll {{ overflow: auto; max-width: 100%; border: 1px solid #bbb; }}
  .grid {{ display: grid; grid-template-columns: 52px repeat({n_days}, {cell_width}px);
           grid-auto-rows: {cell_height}px; width: max-content; }}
  .hour {{ position: sticky; left: 0; z-index: 2; background: #fff; color: #333;
           font-size: 10px; text-align: right; padding-right: 6px; height: {cell_height}px; overflow: visible; white-space: nowrap; }}
  .cell {{ width: {cell_width}px; height: {cell_height}px; box-sizing: border-box; }}
  .week-start {{ border-left: 1px solid rgba(0,0,0,.45); }}
  .hour-start {{ border-top: 1px solid rgba(0,0,0,.18); }}
  .week-label {{ font-size: 9px; color: #444; text-align: center; white-space: nowrap; }}
  #tip {{ position: fixed; pointer-events: none; display: none; z-index: 10; padding: 6px 8px;
          background: #fff; border: 1px solid #888; border-radius: 4px; font-size: 11px; }}
</style>
</head>
<body>
<h1>Energy consumption heatmap ({unit} per {meta['step_minutes']}-min sample)</h1>
<p class="meta">{html.escape(caption)}</p>
<div class="legend"><span>0</span><div class="bar"></div><span>1</span><span style="margin-left:12px">normalized consumption</span></div>
<div class="scroll"><div class="grid">
{''.join(hour_rows)}
<div></div>{''.join(labels)}
</div></div>
<div id="tip"></div>
<script>
const tip = document.getElementById('tip');
document.querySelectorAll('.cell').forEach(cell => {{
  cell.addEventListener('mousemove', ev => {{
    tip.textContent = cell.dataset.tip;
    tip.style.display = 'block';
    tip.style.left = (ev.clientX + 14) + 'px';
    tip.style.top = (ev.clientY + 14) + 'px';
  }});
  cell.addEventListener('mouseleave', () => tip.style.display = 'none');
}});
</script>
</body>
</html>
"""
    out_path.write_text(document, encoding="utf-8")


def load_font(size_px: int, scale: int):
    """DejaVuSans (la fuente por defecto de matplotlib) a la resolución del dibujo."""
    from PIL import ImageFont

    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size_px * scale)
    try:
        return ImageFont.load_default(size=size_px * scale)
    except TypeError:
        return ImageFont.load_default()


class ScaledDraw:
    """Dibuja en coordenadas lógicas sobre una imagen sobremuestreada."""

    def __init__(self, image, scale: int):
        from PIL import ImageDraw
        self.draw = ImageDraw.Draw(image)
        self.scale = scale

    def _point(self, xy):
        return (round(xy[0] * self.scale), round(xy[1] * self.scale))

    def _box(self, coords):
        return [round(value * self.scale) for value in coords]

    def text(self, xy, text, **kwargs):
        self.draw.text(self._point(xy), text, **kwargs)

    def textbbox(self, xy, text, **kwargs):
        bbox = self.draw.textbbox(self._point(xy), text, **kwargs)
        return tuple(value / self.scale for value in bbox)

    def _scaled_width(self, kwargs):
        width = kwargs.pop("width", 1)
        kwargs["width"] = max(1, round(width * self.scale))
        return kwargs

    def line(self, coords, **kwargs):
        self.draw.line(self._box(coords), **self._scaled_width(kwargs))

    def rectangle(self, coords, **kwargs):
        self.draw.rectangle(self._box(coords), **self._scaled_width(kwargs))


def render_png(
    matrix: np.ndarray, days: pd.DataFrame, meta: dict, vmax: float, out_path: Path,
    cell_width: int, cell_height: int, title: str, scale: int,
) -> None:
    """Dibuja la matriz sobre fondo blanco con una barra de color vertical."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to show the heatmap (pip install pillow)") from exc

    cell_width, cell_height = max(1, cell_width), max(1, cell_height)
    n_days = len(days)
    slots_per_day = int(meta["slots_per_day"])
    slots_per_hour = 60 // int(meta["step_minutes"])
    heat_w, heat_h = n_days * cell_width, slots_per_day * cell_height
    left, top = 62, 68
    cbar_gap, cbar_w, cbar_labels_w = 34, 20, 62
    cbar_x = left + heat_w + cbar_gap
    width = cbar_x + cbar_w + cbar_labels_w + 20
    height = top + heat_h + 84

    scale = max(1, scale)
    img = Image.new("RGB", (width * scale, height * scale), (255, 255, 255))
    draw = ScaledDraw(img, scale)
    font_title = load_font(15, scale)
    font_tick = load_font(10, scale)
    font_week = load_font(9, scale)
    ink, muted = (45, 45, 45), (105, 105, 105)

    draw.text((left, 20), title, fill=ink, font=font_title)

    for i, day in enumerate(days.itertuples(index=False)):
        x = left + i * cell_width
        if day.iso_dow == 1:
            draw.line((x, top, x, top + heat_h), fill=(205, 205, 205))
        for slot in range(slots_per_day):
            y = top + slot * cell_height
            draw.rectangle(
                (x, y, x + cell_width - 1, y + cell_height - 1),
                fill=color_of(matrix[slot, i], vmax),
            )

    for slot in range(slots_per_day):
        y = top + slot * cell_height
        label = axis_label(slot, slots_per_hour)
        if slot % slots_per_hour == 0:
            draw.line((left, y, left + heat_w, y), fill=(205, 205, 205))
        if label:
            tw = draw.textbbox((0, 0), label, font=font_tick)[2]
            draw.text((left - 8 - tw, y - 5), label, fill=ink, font=font_tick)
            draw.line((left - 5, y, left, y), fill=(90, 90, 90))
    draw.rectangle((left, top, left + heat_w - 1, top + heat_h - 1), outline=(175, 175, 175))

    # X axis at the bottom: ISO week number centered under each 7-day block.
    for start in range(0, n_days, 7):
        span = min(7, n_days - start)
        label = f"W{int(days.iloc[start]['iso_week']):02d}"
        center = left + (start + span / 2) * cell_width
        tw = draw.textbbox((0, 0), label, font=font_week)[2]
        draw.text((int(center - tw / 2), top + heat_h + 8), label, fill=ink, font=font_week)
        draw.line((int(center), top + heat_h, int(center), top + heat_h + 5), fill=(90, 90, 90))
    draw.text(
        (left, top + heat_h + 30),
        f"{days.iloc[0].date} → {days.iloc[-1].date} · ISO weeks",
        fill=muted, font=font_tick,
    )

    # Vertical normalized colorbar 0-1: 1 at the top (red), 0 at the bottom (yellow).
    for y in range(heat_h):
        norm = 1 - y / max(heat_h - 1, 1)
        draw.line((cbar_x, top + y, cbar_x + cbar_w, top + y), fill=color_of(norm * vmax, vmax))
    draw.rectangle((cbar_x, top, cbar_x + cbar_w, top + heat_h - 1), outline=(175, 175, 175))
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + round((1 - frac) * (heat_h - 1))
        draw.line((cbar_x + cbar_w, y, cbar_x + cbar_w + 5, y), fill=ink)
        draw.text((cbar_x + cbar_w + 8, y - 6), f"{frac:.2f}", fill=ink, font=font_tick)
    draw.text((cbar_x, top + heat_h + 8), "normalized", fill=muted, font=font_tick)
    draw.text((cbar_x, top + heat_h + 20), "consumption", fill=muted, font=font_tick)

    img = img.resize((width, height), Image.Resampling.LANCZOS)
    img.save(out_path, dpi=(150, 150))


def show_image(path: Path) -> bool:
    """Abre la imagen con el visor por defecto del sistema."""
    system = platform.system()
    if system == "Windows":
        command = ["cmd", "/c", "start", "", str(path)]
    elif system == "Darwin":
        command = ["open", str(path)]
    else:
        command = ["xdg-open", str(path)]
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            print("Warning: no graphical session detected; the viewer may not open.", file=sys.stderr)

    try:
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        try:  # last resort: let Pillow try its own viewer
            from PIL import Image
            Image.open(path).show()
            return True
        except Exception:
            return False


def inspect_file_iso_years(
    path: Path,
    value_col: str,
    meter_id: str | None,
    step_minutes: int = DEFAULT_STEP_MINUTES,
) -> list[dict]:
    """Devuelve la cobertura por año ISO de un CSV (incluyendo filas imputadas)."""
    usecols = {TIMESTAMP_COL, value_col, ID_COL, ALT_ID_COL, "imp"}

    slots_per_day = 24 * 60 // step_minutes
    per_year: dict[int, dict] = {}

    for chunk in pd.read_csv(
        path, usecols=lambda c: c in usecols, dtype=str,
        keep_default_na=False, chunksize=CHUNK_SIZE, low_memory=False,
    ):
        if chunk.empty or TIMESTAMP_COL not in chunk.columns:
            continue
        if ALT_ID_COL in chunk.columns and ID_COL not in chunk.columns:
            chunk = chunk.rename(columns={ALT_ID_COL: ID_COL})
        if meter_id is not None:
            if ID_COL not in chunk.columns:
                raise ValueError(f"Falta la columna '{ID_COL}' para filtrar por --id")
            chunk = chunk.loc[chunk[ID_COL].astype(str) == meter_id]
            if chunk.empty:
                continue

        ts = parse_timestamps(chunk[TIMESTAMP_COL])
        valid = ts.notna()
        if not valid.any():
            continue
        ts = ts.loc[valid]
        chunk = chunk.loc[valid]

        iso = ts.dt.isocalendar()
        years = iso["year"].to_numpy(dtype=np.int64)
        aligned = (ts.dt.minute.to_numpy(dtype=np.int64) % step_minutes == 0) & (
            ts.dt.second.to_numpy(dtype=np.int64) == 0
        )
        has_val = (
            pd.to_numeric(chunk[value_col], errors="coerce").notna().to_numpy()
            if value_col in chunk.columns
            else np.ones(len(chunk), dtype=bool)
        )
        is_imp = (
            pd.to_numeric(chunk["imp"], errors="coerce").fillna(0).to_numpy() != 0
            if "imp" in chunk.columns
            else np.zeros(len(chunk), dtype=bool)
        )
        ts_ns = ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        dates = ts.dt.date.to_numpy()

        for year in np.unique(years):
            year_int = int(year)
            mask = years == year_int
            entry = per_year.setdefault(
                year_int,
                {"days": set(), "slots": set(), "valued_slots": set(), "imp_slots": set()},
            )
            entry["days"].update(dates[mask])
            aligned_mask = mask & aligned
            entry["slots"].update(ts_ns[aligned_mask].tolist())
            entry["valued_slots"].update(ts_ns[aligned_mask & has_val].tolist())
            entry["imp_slots"].update(ts_ns[aligned_mask & is_imp].tolist())

    summary: list[dict] = []
    for year in sorted(per_year):
        entry = per_year[year]
        expected_days = int(date(year, 12, 28).isocalendar().week) * 7
        expected_slots = expected_days * slots_per_day
        present_slots = len(entry["slots"])
        valued_slots = len(entry["valued_slots"])
        summary.append(
            {
                "iso_year": year,
                "complete": present_slots == expected_slots,
                "expected_days": expected_days,
                "present_days": len(entry["days"]),
                "expected_slots": expected_slots,
                "present_slots": present_slots,
                "missing_values": present_slots - valued_slots,
                "imputed_slots": len(entry["imp_slots"]),
            }
        )
    return summary


def list_iso_years(
    csv_path: Path,
    value_col: str,
    meter_id: str | None,
) -> int:
    """Imprime qué años ISO están completos en cada CSV de la ruta."""
    files = find_csv_files(csv_path)
    if not files:
        raise FileNotFoundError(f"No se encontraron CSV en: {csv_path}")

    input_root = csv_path.parent if csv_path.is_file() else csv_path
    complete_counts: dict[int, int] = {}

    for path in files:
        rows = inspect_file_iso_years(path, value_col, meter_id)
        rel = str(path.relative_to(input_root))
        complete_years = [r["iso_year"] for r in rows if r["complete"]]
        incomplete_years = [r["iso_year"] for r in rows if not r["complete"]]
        for year in complete_years:
            complete_counts[year] = complete_counts.get(year, 0) + 1

        if len(files) == 1:
            print(f"{rel}:")
            if not rows:
                print("  (sin timestamps válidos)")
            for r in rows:
                status = "completo" if r["complete"] else "incompleto"
                extra = f", {r['imputed_slots']:,} imputados"
                if r["missing_values"]:
                    extra += f", {r['missing_values']:,} sin valor"
                print(
                    f"  ISO {r['iso_year']}: {status} "
                    f"({r['present_days']}/{r['expected_days']} días, "
                    f"{r['present_slots']:,}/{r['expected_slots']:,} slots{extra})"
                )
            avail = ", ".join(str(y) for y in complete_years) if complete_years else "ninguno"
            print(f"Años ISO completos disponibles para heatmap: {avail}")
        else:
            comp_txt = ", ".join(str(y) for y in complete_years) if complete_years else "ninguno"
            line = f"{rel}: completos=[{comp_txt}]"
            if incomplete_years:
                inc_txt = ", ".join(str(y) for y in incomplete_years)
                line += f" | incompletos=[{inc_txt}]"
            print(line, flush=True)

    if len(files) > 1:
        if complete_counts:
            summary = ", ".join(
                f"{year} ({count:,} {'archivo' if count == 1 else 'archivos'})"
                for year, count in sorted(complete_counts.items())
            )
            print(f"\nResumen de años ISO completos: {summary}.")
        else:
            print("\nNo se encontró ningún archivo con años ISO completos.")
    return 0


def main() -> int:
    args = parse_args()
    csv_path = Path(args.csv_path).expanduser()

    try:
        header = read_header(first_csv(csv_path))
        value_col = resolve_value_columns(header, args)
        if args.list_years:
            return list_iso_years(csv_path, value_col, args.meter_id)
        date_from = pd.Timestamp(args.date_from) if args.date_from else None
        date_to = pd.Timestamp(args.date_to) if args.date_to else None
        # true_wh ya es el delta (Wh por intervalo); no recalcular delta
        use_delta = (not args.no_delta) and (value_col.lower() != "true_wh")
        matrix, days, meta = build_slot_matrix(
            csv_path, value_col, args.meter_id, args.agg,
            date_from, date_to, args.iso_year,
            step_minutes=DEFAULT_STEP_MINUTES,
            use_delta=use_delta,
        )
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    vmax = choose_vmax(matrix, args.vmax, args.percentile)
    meta["vmax_manual"] = args.vmax is not None
    meta["percentile"] = args.percentile
    unit = meta["unit"]
    png_path = (
        Path(args.save).expanduser()
        if args.save
        else Path(tempfile.gettempdir()) / f"heatmap_{csv_path.stem}.png"
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        title = f"Energy consumption heatmap ({unit} per {meta['step_minutes']}-min sample)"
        render_png(
            matrix, days, meta, vmax, png_path, title=title,
            cell_width=args.png_width, cell_height=args.png_height, scale=args.png_scale,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    html_path = None
    if args.html:
        html_path = Path(args.html).expanduser()
        html_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            render_html(
                matrix, days, meta, vmax, html_path,
                cell_width=args.cell_width, cell_height=args.cell_height,
            )
        except OSError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    period = f"{meta['first_day']} -> {meta['last_day']}"
    scope = f"id={meta['meter_id']}" if meta["meter_id"] else f"{meta['n_ids']} ids ({meta['agg']})"
    print(
        f"ISO {meta['iso_year']} · {meta['days']} días · {period} · {meta['rows']:,} filas · {scope} · {unit}"
        + (f" · {meta['file_count']} archivos" if meta['file_count'] > 1 else "")
    )
    scale_desc = f"cap fijo {vmax:g} {unit}" if meta["vmax_manual"] else f"p{meta['percentile']:g}={vmax:g} {unit}"
    print(f"Escala de color normalizada 0-1 ({scale_desc} → 1.0; valores por encima saturan en rojo)")
    print(f"PNG: {png_path}")
    if html_path is not None:
        print(f"HTML: {html_path}")
    if not args.no_show:
        if not show_image(png_path):
            print("Warning: could not open the image automatically.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
