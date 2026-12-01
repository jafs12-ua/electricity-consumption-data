"""Muestra un CSV de consumos como mapa de calor por día y slot de 15 min."""

# Ejemplo:
#   python3 heatmap_kwh.py datos/abc.csv --save mapa.png --html mapa.html --no-show \
#       --png-width 6 --png-height 12 --png-scale 3 --id abc --value-col value_kwh \
#       --agg mean --date-from 2021-01-01 --date-to 2021-12-31 --iso-year 2021 \
#       --vmax 2.5 --percentile 95 --cell-width 11 --cell-height 5
#   # datos/abc.csv         : CSV a visualizar
#   # --save mapa.png       : guardar PNG (por defecto: temporal en /tmp)
#   # --html mapa.html      : generar además HTML interactivo
#   # --no-show             : generar el PNG sin abrir el visor
#   # --png-width 6         : ancho por día en px (por defecto: 6)
#   # --png-height 12       : alto por slot de 15 min en px (por defecto: 12)
#   # --png-scale 3         : sobremuestreo antialiasing (por defecto: x3)
#   # --id abc              : filtrar por id de contador
#   # --value-col value_kwh : columna con kWh (por defecto: value_kwh)
#   # --agg mean            : suma o media al agrupar ids (por defecto: sum)
#   # --date-from/--date-to : rango de fechas YYYY-MM-DD, inclusivo
#   # --iso-year 2021       : año ISO completo (por defecto: el de más datos)
#   # --vmax 2.5            : tope fijo de color (por defecto: --percentile)
#   # --percentile 95       : percentil para la escala (por defecto: 95)
#   # --cell-width 11       : ancho por día en el HTML (por defecto: 11)
#   # --cell-height 5       : alto por slot en el HTML (por defecto: 5)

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

TIMESTAMP_COL = "timestamp"
ID_COL = "id"
DEFAULT_VALUE_COL = "value_kwh"
DEFAULT_STEP_MINUTES = 15
SLOTS_PER_DAY = 24 * 60 // DEFAULT_STEP_MINUTES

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_path", help="Ruta al fichero .csv a visualizar")
    p.add_argument("--save", help="Guardar el PNG en esta ruta (por defecto: fichero temporal en /tmp)")
    p.add_argument("--html", help="Generar también un HTML interactivo en esta ruta")
    p.add_argument("--no-show", action="store_true", help="Generar el PNG pero no abrir el visor")
    p.add_argument("--png-width", type=int, default=6, help="Ancho de cada día en el PNG (por defecto: 6 px)")
    p.add_argument("--png-height", type=int, default=12, help="Alto de cada slot de 15 min en el PNG (por defecto: 12 px)")
    p.add_argument("--png-scale", type=int, default=3, help="Sobremuestreo para antialiasing (por defecto: x3)")
    p.add_argument("--id", dest="meter_id", help="Filtrar por un id de contador (para ficheros con varios ids)")
    p.add_argument("--value-col", default=DEFAULT_VALUE_COL, help="Columna con el consumo en kWh")
    p.add_argument(
        "--agg", choices=("sum", "mean"), default="sum",
        help="Cómo agregar varios ids en la misma hora: suma o media (por defecto: sum)",
    )
    p.add_argument("--date-from", help="Fecha mínima (YYYY-MM-DD), inclusive")
    p.add_argument("--date-to", help="Fecha máxima (YYYY-MM-DD), inclusive")
    p.add_argument(
        "--iso-year", type=int,
        help="Año ISO a mostrar (p. ej. 2021: 2021-01-04 ... 2022-01-02). "
             "Por defecto se elige el año ISO con más datos",
    )
    p.add_argument(
        "--vmax", type=float, default=None,
        help="Tope fijo de la escala de color (kWh). Si se omite, se usa --percentile",
    )
    p.add_argument(
        "--percentile", type=float, default=95,
        help="Percentil usado como upper whisker para la escala (por defecto: 95)",
    )
    p.add_argument("--cell-width", type=int, default=11, help="Ancho de cada día en el HTML (por defecto: 11 px)")
    p.add_argument("--cell-height", type=int, default=5, help="Alto de cada slot de 15 min en el HTML (por defecto: 5 px)")
    return p.parse_args()


def build_slot_matrix(
    csv_path: Path,
    value_col: str,
    meter_id: str | None,
    agg: str,
    date_from: pd.Timestamp | None,
    date_to: pd.Timestamp | None,
    iso_year: int | None,
    step_minutes: int = DEFAULT_STEP_MINUTES,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Devuelve (matriz slots_por_día x 364/371, información de días, metadatos).

    Cada fila es un slot de `step_minutes` minutos (96 filas con 15 min).
    Si iso_year es None, se elige el año ISO con más días presentes en el fichero.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"No existe el fichero: {csv_path}")

    wanted = {TIMESTAMP_COL, value_col, ID_COL}
    df = pd.read_csv(csv_path, usecols=lambda c: c in wanted, low_memory=False)
    if TIMESTAMP_COL not in df.columns:
        raise ValueError(f"Falta la columna '{TIMESTAMP_COL}' en {csv_path}")
    if value_col not in df.columns:
        raise ValueError(f"Falta la columna '{value_col}' en {csv_path}")

    ts = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    df = df.loc[ts.notna()].copy()
    df[TIMESTAMP_COL] = ts[ts.notna()]
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

    if meter_id is not None:
        if ID_COL not in df.columns:
            raise ValueError(f"Falta la columna '{ID_COL}' para filtrar por --id")
        df = df[df[ID_COL].astype(str) == meter_id]
        if df.empty:
            raise ValueError(f"No hay filas para el id '{meter_id}'")

    if iso_year is not None:
        years = df[TIMESTAMP_COL].dt.isocalendar()["year"].to_numpy()
        df = df[years == iso_year]
        if df.empty:
            raise ValueError(f"No hay filas del año ISO {iso_year}")

    if date_from is not None:
        df = df[df[TIMESTAMP_COL] >= date_from]
    if date_to is not None:
        df = df[df[TIMESTAMP_COL] <= date_to + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)]
    if df.empty:
        raise ValueError("No quedan filas tras aplicar los filtros de fecha/id")

    if iso_year is None:
        unique_days = df[[TIMESTAMP_COL]].drop_duplicates()[TIMESTAMP_COL]
        years = unique_days.dt.isocalendar()["year"]
        counts = years.value_counts()
        iso_year = int(counts[counts == counts.max()].index.min())

    n_ids = int(df[ID_COL].nunique()) if ID_COL in df.columns else 1

    keys = [TIMESTAMP_COL] + ([ID_COL] if ID_COL in df.columns else [])
    df = df.groupby(keys, as_index=False, sort=False)[value_col].mean()

    slots_per_day = 24 * 60 // step_minutes
    iso = df[TIMESTAMP_COL].dt.isocalendar()
    df["date"] = df[TIMESTAMP_COL].dt.date
    df["slot"] = (
        df[TIMESTAMP_COL].dt.hour.astype(int) * (60 // step_minutes)
        + (df[TIMESTAMP_COL].dt.minute.astype(int) // step_minutes)
    ).astype(int)
    df["iso_year"] = iso["year"].to_numpy(dtype=int)
    df["iso_week"] = iso["week"].to_numpy(dtype=int)
    df["iso_dow"] = iso["day"].to_numpy(dtype=int)

    by_slot = df.groupby(["date", "slot", "iso_year", "iso_week", "iso_dow"], as_index=False).agg(
        kwh=(value_col, agg)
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

    meta = {
        "file": str(csv_path),
        "meter_id": meter_id,
        "n_ids": n_ids,
        "agg": agg,
        "iso_year": iso_year,
        "value_col": value_col,
        "step_minutes": step_minutes,
        "slots_per_day": slots_per_day,
        "rows": len(df),
        "days": len(days),
        "total_kwh": float(np.nansum(matrix)),
        "first_day": str(days["date"].iloc[0]),
        "last_day": str(days["date"].iloc[-1]),
    }
    return matrix, days, meta


def color_of(value: float, vmax: float) -> tuple[int, int, int]:
    if not np.isfinite(value):
        return NO_DATA_COLOR
    t = min(max(value / vmax, 0.0), 1.0) if vmax > 0 else 0.0
    for (p0, c0), (p1, c1) in zip(COLORMAP, COLORMAP[1:]):
        if t <= p1:
            f = (t - p0) / (p1 - p0)
            return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))  # type: ignore[return-value]
    return COLORMAP[-1][1]


def css_color(color: tuple[int, int, int]) -> str:
    return f"rgb({color[0]},{color[1]},{color[2]})"


def choose_vmax(matrix: np.ndarray, explicit: float | None, percentile: float) -> float:
    """Tope de color: vmax manual, o percentil del fichero (upper whisker)."""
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
    cells: list[str] = []
    for day_i, day in enumerate(days.itertuples(index=False)):
        for slot in range(slots_per_day):
            value = matrix[slot, day_i]
            title = (
                f"{day.date} · ISO {day.iso_year}-W{day.iso_week:02d}-{day.iso_dow} · "
                f"{slot_label(slot, step_minutes)} · "
                + (f"{value:.3f} kWh" if np.isfinite(value) else "sin datos")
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

    # Etiqueta del eje X: número de semana ISO, centrado en cada semana.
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
    scale_note = (
        f"escala 0–{vmax:g} kWh (rojo = tope)"
        if meta.get("vmax_manual")
        else f"escala 0–p{meta['percentile']:.0f}={vmax:.3f} kWh (valores > p{meta['percentile']:.0f} en rojo)"
    )
    caption = (
        f"{Path(meta['file']).name} · {meta['first_day']} → {meta['last_day']} · "
        f"{meta['days']} {'día' if meta['days'] == 1 else 'días'} · {meta['total_kwh']:,.1f} kWh en total · "
        f"eje Y = 96 timestamps reales/día (00:00, 00:15, ..., 23:45; cada {meta['step_minutes']} min), "
        f"eje X = semana ISO (W01, W02, ...; orden cronológico"
        + (f", año ISO {meta['iso_year']} completo" if meta["iso_year"] is not None else "")
        + f") · {scale_note}"
    )
    if meta["n_ids"] > 1 and meta["meter_id"] is None:
        caption += f" · {meta['n_ids']} ids agregados con {meta['agg']} (usa --id para uno solo)"

    document = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Heatmap kWh — {html.escape(Path(meta['file']).name)}</title>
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
<h1>Heatmap de consumo (kWh por muestra de {meta['step_minutes']} min)</h1>
<p class="meta">{html.escape(caption)}</p>
<div class="legend"><span>0</span><div class="bar"></div><span>{vmax:.3g} kWh</span><span style="margin-left:12px">gris = sin datos · &gt; tope = rojo</span></div>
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
    """DejaVuSans (la fuente por defecto de matplotlib) a la resolución de dibujo."""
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
    """Dibuja con coordenadas lógicas sobre una imagen sobremuestreada."""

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
    """Dibuja una sola matriz sobre fondo blanco con colorbar vertical."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow es necesario para mostrar el heatmap (pip install pillow)") from exc

    cell_width, cell_height = max(1, cell_width), max(1, cell_height)
    n_days = len(days)
    slots_per_day = int(meta["slots_per_day"])
    step_minutes = int(meta["step_minutes"])
    slots_per_hour = 60 // step_minutes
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

    # Eje X abajo: número de semana ISO centrado bajo cada bloque de 7 días.
    for start in range(0, n_days, 7):
        span = min(7, n_days - start)
        label = f"W{int(days.iloc[start]['iso_week']):02d}"
        center = left + (start + span / 2) * cell_width
        tw = draw.textbbox((0, 0), label, font=font_week)[2]
        draw.text((int(center - tw / 2), top + heat_h + 8), label, fill=ink, font=font_week)
        draw.line((int(center), top + heat_h, int(center), top + heat_h + 5), fill=(90, 90, 90))
    draw.text(
        (left, top + heat_h + 30),
        f"{days.iloc[0].date} → {days.iloc[-1].date} · semanas ISO",
        fill=muted, font=font_tick,
    )

    # Colorbar vertical: arriba el valor máximo (rojo), abajo el mínimo (amarillo).
    for y in range(heat_h):
        value = vmax * (1 - y / max(heat_h - 1, 1))
        draw.line((cbar_x, top + y, cbar_x + cbar_w, top + y), fill=color_of(value, vmax))
    draw.rectangle((cbar_x, top, cbar_x + cbar_w, top + heat_h - 1), outline=(175, 175, 175))
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + round((1 - frac) * (heat_h - 1))
        draw.line((cbar_x + cbar_w, y, cbar_x + cbar_w + 5, y), fill=ink)
        draw.text((cbar_x + cbar_w + 8, y - 6), f"{vmax * frac:.3g}", fill=ink, font=font_tick)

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
            print("Aviso: no se detecta sesión gráfica; el visor puede no abrirse.", file=sys.stderr)

    try:
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        try:  # último recurso: deja que Pillow pruebe su propio visor
            from PIL import Image
            Image.open(path).show()
            return True
        except Exception:
            return False


def main() -> int:
    args = parse_args()
    csv_path = Path(args.csv_path).expanduser()

    try:
        date_from = pd.Timestamp(args.date_from) if args.date_from else None
        date_to = pd.Timestamp(args.date_to) if args.date_to else None
        matrix, days, meta = build_slot_matrix(
            csv_path, args.value_col, args.meter_id, args.agg, date_from, date_to, args.iso_year
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    vmax = choose_vmax(matrix, args.vmax, args.percentile)
    meta["vmax_manual"] = args.vmax is not None
    meta["percentile"] = args.percentile
    png_path = (
        Path(args.save).expanduser()
        if args.save
        else Path(tempfile.gettempdir()) / f"heatmap_{csv_path.stem}.png"
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        scale_note = (
            f"tope {vmax:g} kWh"
            if args.vmax is not None
            else f"p{args.percentile:.0f}={vmax:.3g} kWh (upper whisker)"
        )
        title = f"Consumo kWh por timestamp real cada {meta['step_minutes']} min — ISO {meta['iso_year']} · {scale_note}"
        render_png(
            matrix, days, meta, vmax, png_path,
            args.png_width, args.png_height, title, args.png_scale,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Heatmap: {meta['days']} {'día' if meta['days'] == 1 else 'días'} "
        f"({meta['first_day']} → {meta['last_day']}), "
        f"{meta['slots_per_day']} muestras/día, "
        f"{meta['total_kwh']:,.1f} kWh, "
        + (
            f"escala fija 0–{vmax:g} kWh (rojo = {vmax:g} kWh)"
            if args.vmax is not None
            else f"escala p{args.percentile:.0f}=upper whisker 0–{vmax:.3g} kWh (>p{args.percentile:.0f} en rojo)"
        )
    )
    missing_days = [
        str(days.iloc[i]["date"])
        for i in range(len(days))
        if np.isnan(matrix[:, i]).all()
    ]
    if missing_days:
        preview = ", ".join(missing_days[:10])
        print(
            f"Aviso: {len(missing_days)} {'día' if len(missing_days) == 1 else 'días'} "
            "sin ninguna lectura (se pintan en gris): "
            f"{preview}{' ...' if len(missing_days) > 10 else ''}"
        )
    print(f"PNG: {png_path}" + (" (temporal)" if not args.save else ""))

    if not args.no_show:
        if show_image(png_path):
            print("Imagen enviada al visor del sistema.")
        else:
            print(f"No se pudo abrir el visor; abre manualmente {png_path}", file=sys.stderr)

    if args.html:
        html_path = Path(args.html).expanduser()
        html_path.parent.mkdir(parents=True, exist_ok=True)
        render_html(matrix, days, meta, vmax, html_path, args.cell_width, args.cell_height)
        print(f"HTML: {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
