# Electricity Consumption Data — Scripts

Repositorio de scripts para **procesar y visualizar datos de consumo eléctrico de hogares** de distintos datasets europeos. Cada dataset tiene su propia carpeta de scripts (`*_SCRIPTS/`) con un pipeline adaptado a su formato original (columnas, resolución temporal, zona horaria, etc.).

> Los datos/datasets no se versionan en git (ver `.gitignore`); solo se versionan los scripts.

## Datasets

| Dataset / carpeta de scripts | País / origen | Resolución | Formato origen | Notas |
|---|---|---:|---|---|
| `CKW_SMART_METER_SCRIPTS/` (CKW) | Suiza (CKW) | 15 min | Parquet (por día) | Conversión parquet→CSV, agrupado por `id`, `value_kwh`. |
| `LCL_SCRIPTS/` (London Low Carbon / LCL) | Reino Unido (Londres) | 30 min | CSV (LCL/CC_LCL-FullData) | Agrupado por contador (`id`), columna `value_kwh`. |
| `Fluvius_SCRIPTS/` (Fluvius) | Bélgica (Flandes) | 15 min | CSV (columnas en neerlandés) | Traduce columnas al inglés (`offtake_kwh`, `injection_kwh`, etc.) y agrupa por EAN (`id`). Hora local Bélgica. |
| `Elec-tariffs_SCRIPTS/` (Elec-tariffs.ie / CER Smart Metering) | Irlanda | 30 min | CSV (SM Data) | Agrupa por MPRN (`id`) y fusiona tipos de lectura (`merge_read_types`). |
| `esl-scripts/` (Eslovaquia) | Eslovaquia | 15 min | JSON (`meters_*_measurement.json`) | `json_to_csv.py` convierte a CSV por medidor; luego ISO/timestamps/LOCF/heatmap. |
| `heapo/` / `heapo_scripts/` | (en preparación) | - | - | Carpeta reservada. |

Referencia general de los datasets: `Info-datasets.pdf`.

## Estructura del repositorio

```
.
├── <DATASET>/                  # datos (ignorados por git)
├── <DATASET>_SCRIPTS/          # scripts del dataset
│   ├── run_pipeline.py         # (cuando existe) orquesta el flujo completo
│   ├── ...                     # pasos de procesamiento
│   └── heatmap_kwh.py          # visualización heatmap por día/slot
├── Info-datasets.pdf
└── .gitignore
```

Convenciones habituales de salida (pueden variar por dataset):
- `ordered_files/`: un CSV por usuario/contador (`id`) ordenado por tiempo.
- `locf_files/`: copia procesada con huecos imputados/completados.
- `*.iso_years.csv`: informe de cobertura por año ISO (`--list-years` / reportes).

## Requisitos

- Python 3
- `pandas`, `numpy`
- `Pillow` (para generar PNG del heatmap)
- `pyarrow` (solo para la conversión parquet→CSV de CKW)

Ejemplo de instalación:
```bash
pip install pandas numpy pillow pyarrow
```

## Flujo de procesamiento (típico)

Cada pipeline adapta estos pasos al formato del dataset:

1. **Ingesta / ordenado por usuario**: convierte el formato original y/o agrupa registros en un fichero por `id` (`order_by_user.py`, `json_to_csv.py`, `parquet_to_csv.py`, ...).
2. **Columnas temporales / ISO**: normaliza timestamps y añade `weekday`, `iso_week`, `iso_year`, `hora`, `minutos` (`add_iso_columns.py`, `add_timestamp_local.py`).
3. **Corrección de timestamps y malla temporal**: repara timestamps inválidos y completa la malla (15/30 min) de años ISO con suficiente cobertura (`fix_timestamps.py`). Las filas añadidas se marcan con `imp=1`.
4. **Imputación de huecos** (`apply_locf.py`): rellena valores faltantes usando vecinos de la **misma franja horaria/semanal** (mismo `weekday + hora + minuto`).
5. **Visualización** (`heatmap_kwh.py`): genera un mapa de calor (PNG/HTML) por día y slot.

> Nota: en datasets con cambio de hora (DST), los timestamps locales pueden repetirse al atrasar el reloj. Los scripts lo tienen en cuenta (p. ej. agregando duplicados por timestamp).

### Pipelines disponibles (`run_pipeline.py`)

- **CKW**: parquet → ISO → orden → fix timestamps → LOCF.
- **LCL**: orden → ISO → fix timestamps (30 min) → LOCF → heatmap.
- **Fluvius**: orden (traduce NL→EN) → ISO → fix timestamps → LOCF → heatmap.
- **Elec-tariffs**: orden → merge tipos de lectura → ISO → fix timestamps → LOCF.

Los `run_pipeline.py` aceptan rutas relativas/absolutas (p. ej. `--data-dir`) y suelen soportar `--force` para rehacer pasos. Consulta la cabecera de cada script para el detalle:

```bash
python3 CKW_SMART_METER_SCRIPTS/run_pipeline.py --help
```

## Visualización (heatmap)

`heatmap_kwh.py` (por dataset) genera un mapa de calor día × slot temporal:

- Eje X: días (semanas ISO). Eje Y: slots del día (15 o 30 min según dataset).
- Normalización de color por percentil (p95 por defecto) para hacer comparables los valores; la escala se muestra 0–1 (los valores por encima del cap saturan).
- Opciones útiles: `--id`, `--iso-year`, `--list-years`, `--value-col`, `--agg sum|mean`, `--vmax/--percentile`, `--save`, `--html`, `--no-show`.

Ejemplo:
```bash
python3 LCL_SCRIPTS/heatmap_kwh.py locf_files --iso-year 2013 --save mapa.png --no-show
```

## Notas

- Los scripts están pensados para ejecutarse por dataset; revisa la cabecera/docstring de cada uno para ver argumentos y rutas por defecto.
- Evita rutas absolutas en los comandos/documentación: los nombres de carpeta pueden cambiar entre máquinas.
- El procesamiento puede ser intensivo en CPU/tiempo en datasets grandes (varios miles de ficheros); muchos scripts aceptan `-w` (workers) y `--limit-files` para pruebas.
