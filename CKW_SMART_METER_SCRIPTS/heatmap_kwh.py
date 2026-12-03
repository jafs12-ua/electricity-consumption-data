"""Muestra un CSV de consumos como mapa de calor por día y slot de 15 min."""

# Ejemplo:
#   python3 heatmap_kwh.py datos/abc.csv --save mapa.png --html mapa.html \
#       --no-show --iso-year 2021
#   # datos/abc.csv    : CSV a visualizar
#   # --save mapa.png  : guardar el PNG (por defecto: temporal en /tmp)
#   # --html mapa.html : generar además el HTML interactivo
#   # --no-show        : generar el PNG sin abrir el visor
#   # --iso-year 2021  : año ISO a mostrar (2021 o 2022; por defecto, el de más datos)
#   #                    la barra de color muestra el valor normalizado 0-1:
#   #                    real/p95, recortado en 1 (el tooltip sigue mostrando kWh)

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
AGG = "sum"
PERCENTILE = 95
PNG_WIDTH = 6
PNG_HEIGHT = 12
PNG_SCALE = 3
CELL_WIDTH = 11
CELL_HEIGHT = 5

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
    p.add_argument("csv_path", help="Path to the .csv file to visualize")
    p.add_argument("--save", help="Save the PNG to this path (default: temporary file in /tmp)")
    p.add_argument("--html", help="Also generate an interactive HTML file at this path")
    p.add_argument("--no-show", action="store_true", help="Generate the PNG without opening the viewer")
    p.add_argument(
        "--iso-year", type=int, choices=(2021, 2022),
        help="ISO year to show: 2021 or 2022. "
             "By default, the ISO year with the most data is used",
    )
    return p.parse_args()


def build_slot_matrix(
    csv_path: Path, iso_year: int | None,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Devuelve (matriz slots_por_día x 364/371, información de días, metadatos).

    Cada fila es un slot de `step_minutes` minutos (96 filas con 15 min).
    Si iso_year es None, se elige el año ISO con más días presentes en el fichero.
    """
    value_col = DEFAULT_VALUE_COL
    step_minutes = DEFAULT_STEP_MINUTES

    if not csv_path.is_file():
        raise FileNotFoundError(f"File not found: {csv_path}")

    wanted = {TIMESTAMP_COL, value_col, ID_COL}
    df = pd.read_csv(csv_path, usecols=lambda c: c in wanted, low_memory=False)
    if TIMESTAMP_COL not in df.columns:
        raise ValueError(f"Missing column '{TIMESTAMP_COL}' in {csv_path}")
    if value_col not in df.columns:
        raise ValueError(f"Missing column '{value_col}' in {csv_path}")

    ts = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    df = df.loc[ts.notna()].copy()
    df[TIMESTAMP_COL] = ts[ts.notna()]
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

    if iso_year is not None:
        years = df[TIMESTAMP_COL].dt.isocalendar()["year"].to_numpy()
        df = df[years == iso_year]
        if df.empty:
            raise ValueError(f"No rows for ISO year {iso_year}")

    if df.empty:
        raise ValueError("No rows left after filtering")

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
        kwh=(value_col, AGG)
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
        "meter_id": None,
        "n_ids": n_ids,
        "agg": AGG,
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


def normalized_value(value: float, vmax: float) -> float:
    """Normaliza un kWh a 0-1 usando vmax (kWh) como techo; > vmax se recorta a 1."""
    if not np.isfinite(value):
        return float("nan")
    return min(max(value / vmax, 0.0), 1.0) if vmax > 0 else 0.0


def color_of(value: float, vmax: float) -> tuple[int, int, int]:
    """Color de un valor kWh: se normaliza a 0-1 solo para la visualización."""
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


def choose_vmax(matrix: np.ndarray) -> float:
    """Tope en kWh usado para normalizar: percentil del fichero (upper whisker).

    El valor devuelto sigue estando en kWh; la normalización a 0-1 ocurre solo al colorear.
    """
    finite = matrix[np.isfinite(matrix)]
    if finite.size == 0:
        return 1e-12
    return max(float(np.percentile(finite, PERCENTILE)), 1e-12)


def render_html(
    matrix: np.ndarray, days: pd.DataFrame, meta: dict, vmax: float, out_path: Path,
) -> None:
    cell_width, cell_height = CELL_WIDTH, CELL_HEIGHT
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
                + (
                    f"{value:.3f} kWh (normalized {normalized_value(value, vmax):.3f})"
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
    reference = f"p{PERCENTILE}={vmax:.3f} kWh"
    scale_note = (
        f"color scale normalized 0–1 ({reference} → 1.0, "
        "values ≥ cap in red; real kWh unchanged)"
    )
    caption = (
        f"{Path(meta['file']).name} · {meta['first_day']} → {meta['last_day']} · "
        f"{meta['days']} {'day' if meta['days'] == 1 else 'days'} · {meta['total_kwh']:,.1f} kWh total · "
        f"Y axis = 96 real timestamps/day (00:00, 00:15, ..., 23:45; every {meta['step_minutes']} min), "
        f"X axis = ISO week (W01, W02, ...; chronological order"
        + (f", full ISO year {meta['iso_year']}" if meta["iso_year"] is not None else "")
        + f") · {scale_note}"
    )
    if meta["n_ids"] > 1:
        caption += f" · {meta['n_ids']} ids aggregated with {meta['agg']}"

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>kWh heatmap — {html.escape(Path(meta['file']).name)}</title>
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
<h1>Consumption heatmap (kWh per {meta['step_minutes']}-min sample)</h1>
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
    title: str,
) -> None:
    """Dibuja una sola matriz sobre fondo blanco con colorbar vertical."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to show the heatmap (pip install pillow)") from exc

    cell_width, cell_height = max(1, PNG_WIDTH), max(1, PNG_HEIGHT)
    scale = max(1, PNG_SCALE)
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
    """Open the image with the system's default viewer."""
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
        reference = (
            f"cap {vmax:.3g} kWh"
            if args.vmax is not None
            else f"p{args.percentile:.0f}={vmax:.3g} kWh"
        )
        scale_note = f"normalized scale 0–1 ({reference} = 1)"
        title = f"kWh consumption per real timestamp every {meta['step_minutes']} min — ISO {meta['iso_year']} · {scale_note}"
        render_png(
            matrix, days, meta, vmax, png_path,
            args.png_width, args.png_height, title, args.png_scale,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Heatmap: {meta['days']} {'day' if meta['days'] == 1 else 'days'} "
        f"({meta['first_day']} → {meta['last_day']}), "
        f"{meta['slots_per_day']} samples/day, "
        f"{meta['total_kwh']:,.1f} kWh, "
        + (
            f"normalized scale 0–1 (cap {vmax:.3g} kWh = 1; ≥ cap in red)"
            if args.vmax is not None
            else f"normalized scale 0–1 (p{args.percentile:.0f}={vmax:.3g} kWh = 1; ≥ p{args.percentile:.0f} in red)"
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
            f"Warning: {len(missing_days)} {'day' if len(missing_days) == 1 else 'days'} "
            "with no readings (shown in grey): "
            f"{preview}{' ...' if len(missing_days) > 10 else ''}"
        )
    print(f"PNG: {png_path}" + (" (temporary)" if not args.save else ""))

    if not args.no_show:
        if show_image(png_path):
            print("Image sent to the system viewer.")
        else:
            print(f"Could not open the viewer; open {png_path} manually", file=sys.stderr)

    if args.html:
        html_path = Path(args.html).expanduser()
        html_path.parent.mkdir(parents=True, exist_ok=True)
        render_html(matrix, days, meta, vmax, html_path, args.cell_width, args.cell_height)
        print(f"HTML: {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
