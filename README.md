# Electricity Consumption Data — Scripts

Repositorio de scripts para **procesar, imputar y visualizar datos de consumo eléctrico de hogares** de distintos datasets europeos. Cada dataset tiene su propia carpeta de scripts con un pipeline adaptado a su formato original.

## Índice

- [Datasets](#datasets)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Requisitos](#requisitos)
- [Convenciones comunes](#convenciones-comunes)
- [Pipelines y scripts por dataset](#pipelines-y-scripts-por-dataset)
  - [CKW Smart Meter (Suiza)](#ckw-smart-meter-suiza)
  - [LCL / London Low Carbon (Reino Unido)](#lcl--london-low-carbon-reino-unido)
  - [Fluvius (Bélgica)](#fluvius-blgica)
  - [Elec-tariffs.ie (Irlanda)](#elec-tariffsie-irlanda)
  - [Eslovaquia (Bendík, 2023)](#eslovaquia-bendk-2023)
  - [SAVE (Reino Unido)](#save-reino-unido)
  - [HEAPO (Suiza)](#heapo-suiza)
- [Visualización: mapas de calor](#visualización-mapas-de-calor)
- [Limitaciones y discrepancias conocidas](#limitaciones-y-discrepancias-conocidas)

## Datasets

| Dataset | Scripts | País / origen | Resolución | Hogares | Años ISO | Formato original | Estado |
|---|---|---|:---:|---:|---|---|---|
| CKW Smart Meter Individual | `CKW_SMART_METER_SCRIPTS/` | Suiza (CKW) | 15 min | 4.959 | 2021–2022 | Parquet por día | Pipeline completo |
| LCL / London Low Carbon | `LCL_SCRIPTS/` | Reino Unido (Londres) | 30 min | 5.567 | 2011–2014 | CSV (`CC_LCL-FullData.csv`) | Pipeline completo |
| Fluvius | `Fluvius_SCRIPTS/` | Bélgica (Flandes) | 15 min | 2.400 | 2024 | CSV en neerlandés | Pipeline completo |
| Elec-tariffs.ie / CER | `Elec-tariffs_SCRIPTS/` | Irlanda | 30 min | 2.990 | 2023–2025 (ISO 2024) | CSV (`SM Data 2.0`) | Pipeline completo |
| Bendík (Eslovaquia) | `esl-scripts/` | Eslovaquia | 15 min | 1.000 | 2016 | JSON por medidor | Pipeline completo |
| SAVE | `SAVE_SCRIPTS/` | Reino Unido (Solent) | 15 min | 3.770 | 2017–2018 | CSV (`nax-*.csv`, restringido) | Pipeline completo |
| HEAPO | `heapo_scripts/` | Suiza | 15 min | 1.408 | 2018–2024 | CSV separado por `;` | **Sin orquestador** |

`Info-datasets.pdf` recoge además otros datasets de interés (GOIENER, SERL, CER, Elering, GEM HOUSE, ETUDELEC, Elergone, etc.) para los que **no hay scripts** en este repositorio.

## Estructura del repositorio

```
.
├── CKW_SMART_METER_SCRIPTS/       # 7 scripts (parquet, ISO, orden, fix, LOCF, heatmap, pipeline)
├── LCL_SCRIPTS/                   # 6 scripts
├── Fluvius_SCRIPTS/               # 6 scripts
├── Elec-tariffs_SCRIPTS/          # 7 scripts (incluye merge_read_types.py)
├── esl-scripts/                   # 6 scripts (incluye json_to_csv.py)
├── SAVE_SCRIPTS/                  # 7 scripts (incluye add_timestamp_local.py)
├── heapo_scripts/                 # 4 scripts (sin run_pipeline.py ni order_by_user.py)
├── Info-datasets.pdf              # ficha resumen de datasets
└── README.md
```

Cada carpeta de scripts contiene, según el dataset:

| Script | Función |
|---|---|
| `run_pipeline.py` | Orquestador (Ejecuta los scripts necesarios en orden para preprocesar directamente) |
| `order_by_user.py` | Agrupa registros en un CSV por usuario/contador |
| `json_to_csv.py` / `parquet_to_csv.py` | Conversión del formato original (solo Eslovaquia / CKW) |
| `merge_read_types.py` | Fusiona tipos de lectura (solo Elec-tariffs) |
| `add_timestamp_local.py` | UTC → hora local UK (solo SAVE) |
| `add_iso_columns.py` | Normaliza columnas y añade `weekday`, `iso_week`, `iso_year`, `hora`, `minutos` |
| `fix_timestamps.py` | Repara timestamps y completa la malla temporal; marca `imp=1` |
| `apply_locf.py` | Imputa huecos de valor y genera `locf_files/` |
| `heatmap_kwh.py` | Visualización PNG/HTML (fuera del pipeline en CKW y Elec-tariffs) |

## Requisitos

- Python 3 (probado con 3.12)
- `pandas`, `numpy`
- `Pillow` — generación de PNG en `heatmap_kwh.py`
- `pyarrow` — conversión Parquet de CKW; además `order_by_user.py` de CKW hace `import pyarrow` aunque no se use Parquet
- `grep` del sistema — solo para `order_by_user.py --user-id` en CKW, Fluvius y SAVE

```bash
pip install pandas numpy pillow pyarrow
```

No hay `requirements.txt`: cada script se ejecuta de forma independiente con `python3 <script> [args]`.

## Convenciones comunes

### Flujo de procesamiento

1. **Ingesta / ordenado por usuario** — convierte el formato original y agrupa registros en un fichero por `id` (`order_by_user.py`, `json_to_csv.py`, `parquet_to_csv.py`).
2. **Zona horaria** (solo SAVE) — `add_timestamp_local.py` convierte el epoch UTC a `Europe/London`.
3. **Columnas temporales / ISO** — `add_iso_columns.py` normaliza nombres y añade `weekday`, `iso_week`, `iso_year`, `hora`, `minutos`.
4. **Fusión de lecturas** (solo Elec-tariffs) — `merge_read_types.py` pasa de `Read Type`/`Read Value` a columnas `Active Import (kW)` / `Active Export (kW)`.
5. **Corrección de timestamps y malla temporal** — `fix_timestamps.py` repara fechas inválidas por interpolación con vecinos y añade las filas que faltan en la rejilla; las filas nuevas se marcan con `imp=1`.
6. **Imputación de huecos** — `apply_locf.py` rellena los valores vacíos con la media de vecinos **reales** de la misma franja semanal (`weekday + hora + minuto`). Pese al nombre, **no es LOCF clásico** (arrastre de la última observación).
7. **Visualización** — `heatmap_kwh.py` genera un mapa de calor día × slot (PNG y, opcionalmente, HTML interactivo).

### Columnas y carpetas de salida

| Concepto | Convención |
|---|---|
| Identificador | `id` (CKW, LCL, Fluvius, HEAPO, SAVE), `MPRN_Anon` (Elec-tariffs), `meterID` (Eslovaquia), `EAN` (Fluvius raw), `bmg_id` (SAVE raw) |
| Tiempo | `timestamp` en casi todos; `Read Date and End Time` (Elec-tariffs), `timestamp_local` (SAVE) |
| Valor | `value_kwh` (CKW, LCL, HEAPO), `offtake_kwh`/`injection_kwh` (Fluvius), `Active Import (kW)`/`Active Export (kW)` (Elec-tariffs), `consumption_kwh` (Eslovaquia), `energy` acumulado en Wh (SAVE) |
| Calidad | `imp` = 0 (dato real), 1 (reparado, añadido o imputado). Es acumulativo: `apply_locf.py` conserva los `imp=1` previos |
| `ordered_files/` | Un CSV por usuario, normalizado y ordenado por tiempo |
| `locf_files/` | Copia de `ordered_files/` con huecos imputados |
| `csv_output/` | CSV por medidor generados por `json_to_csv.py` (Eslovaquia) |
| `*.iso_years.csv` | Informe de cobertura por año ISO: `file, iso_year, complete, expected_days, present_days, present_days_pct, missing_days, missing_days_pct, expected_rows, present_rows, added_rows, imputed_rows` |
| `heatmap.png` | PNG generado por los `run_pipeline.py` con heatmap; el `heatmap_kwh.py` suelto guarda en `/tmp` si no se da `--save` |

### Rejilla temporal, años ISO y DST

| Dataset | Paso | Años que se completan | Cambio de hora |
|---|---|---|---|
| CKW | 15 min | **Fijos 2021 y 2022** (constante) | Timestamps naive; horas repetidas colapsan en la rejilla |
| LCL | 30 min | Todos los años ISO con ≥ `--min-days-pct` (75 %) | Hora local naive; duplicados ordenados de forma estable |
| Fluvius | 15 min | **2024 siempre** + otros con ≥ 75 % | Hora local belga naive: otoño duplica timestamps (se conservan y luego se promedian en el heatmap); primavera añade slots inexistentes que se imputan |
| Elec-tariffs | 30 min | **2024 siempre** + otros con ≥ 75 % | Timestamps `dd-mm-YYYY HH:MM`, naive |
| Eslovaquia | 15 min | Años ISO con ≥ 75 % (`ISO_YEAR=None`) | No modelado: `json_to_csv.py` enumera 15 min desde medianoche |
| SAVE | 15 min | Años ISO con ≥ 75 % | Hora local UK naive (`Europe/London` aplicada solo en `add_timestamp_local.py`) |
| HEAPO | 15 min | Años ISO con ≥ 75 % | Hora UTC naive (se elimina el offset `+00:00`) |

La malla se construye de lunes de la semana ISO 1 a lunes de la semana ISO 1 del año siguiente (`pandas.Timestamp.fromisocalendar`), con `freq` de 15 o 30 min e `inclusive="left"` → 96 o 48 slots/día, 364/371 días por año ISO. Los días sin lecturas se dejan vacíos y se pintan en gris en el heatmap.

### Paralelismo, saltos y escritura

- `--workers`/`-w`: `add_iso_columns.py` y `add_timestamp_local.py` usan **4** por defecto; `fix_timestamps.py`, `apply_locf.py` y los `run_pipeline.py` usan **8**. `order_by_user.py` es secuencial y limita descriptores abiertos con `--max-open`.
- `--limit-files N`: procesa solo los primeros N ficheros (pruebas). No todos los orquestadores lo propagan a todos los pasos (ver limitaciones).
- `--force`/`-f`: rehace salidas existentes. El comportamiento incremental sin `--force` es omitir ficheros ya procesados, detectando columnas en la cabecera o la existencia del fichero de salida.
- Los CSV se escriben a `*.tmp` y se renombran con `.replace()` (escritura atómica). Los globs excluyen `._*`, `*.tmp`, `*.bak`, `*.iso_years.csv`, `__MACOSX`, `__pycache__` y las carpetas de salida.
- El orden de ficheros suele ser **natural** (`1, 2, 10`, separando dígitos con `re.split(r"(\d+)", ...)`); en varios `heatmap_kwh.py` se usa `sorted()` simple.
- `fix_timestamps.py` **siempre sobrescribe** su entrada (no tiene `--output-dir` ni `--force`): trabajar sobre copias si se quiere conservar el original.

## Pipelines y scripts por dataset

### CKW Smart Meter (Suiza)

**Datos:** `CKW_SMART_METER/2021/` y `2022/` contienen un Parquet por día. Tras la conversión, el esquema es `id,timestamp,value_kwh,weekday,iso_week,iso_year,hora,minutos,imp`. Hay ~4.966 ficheros en `ordered_files/` y ~4.898 en `locf_files/`.

#### `run_pipeline.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `--data-dir` | `.` | Carpeta con los días (relativa, absoluta o `~`) |
| `--years` | todos | Años a procesar (`nargs="*"`) |
| `--workers` | `8` | Procesos en paralelo |
| `--force` | `False` | Rehacer salidas ISO, orden y LOCF |

Secuencia: `parquet_to_csv.py` (por carpeta, **sin** `-o` ni `--delete-source`) → `add_iso_columns.py <dir> -w <workers> [-f]` → `order_by_user.py --input-dir <data-dir> --output-dir <ordered_dir> [--years ...] [--force]` → `fix_timestamps.py <ordered_dir> -w <workers>` → `apply_locf.py <ordered_dir> -o <locf_dir> -w <workers> [-f]`. Cualquier paso que devuelva código != 0 aborta el flujo.

```bash
python3 CKW_SMART_METER_SCRIPTS/run_pipeline.py --data-dir CKW_SMART_METER --force
```

#### `parquet_to_csv.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `.` | Archivo `.parquet` o carpeta a convertir |
| `-o`, `--output-dir` | `None` | Directorio de destino (por defecto, junto al original) |
| `--delete-source` | `False` | Borrar el Parquet tras convertirlo con éxito |

Secuencial; `rglob("*.parquet")`; `to_csv(index=False)`. Sin `-o` escribe `<stem>.csv` al lado del Parquet. Sobrescribe CSV existentes sin aviso.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `.` | CSV o carpeta |
| `-o`, `--output-dir` | `None` | Directorio de destino (por defecto, en sitio) |
| `-w`, `--workers` | `4` | Procesos en paralelo |
| `-f`, `--force` | `False` | Reprocesar aunque ya tenga las columnas |

Lee por bloques de 250.000 filas; añade `weekday, iso_week, iso_year, hora, minutos` (`int64`); **descarta filas con timestamp inválido**. El salto de «ya procesado» solo se aplica en sitio y sin `-f`; con `-o` los nombres se aplanan (posible colisión entre subcarpetas).

#### `order_by_user.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `--input-dir` | `.` | Carpeta con los ficheros diarios |
| `--output-dir` | `<input-dir>/ordered_files` | Carpeta de salida |
| `--years` | todos | Años a procesar |
| `--chunk-rows` | `500000` | Filas por bloque |
| `--max-open` | `128` | Ficheros de usuario abiertos a la vez (LRU) |
| `--limit-files` | `None` | Solo los primeros N días |
| `--force` | `False` | Rehacer ficheros existentes |
| `--user-id` | `None` | Regenerar solo ese id |
| `--progress-every` | `1` | Mostrar progreso cada N días |

Solo considera «días» los CSV con **stem numérico** (`1.csv`, `2021.csv`). Genera `<id>.csv` en `ordered_files/`, con temporales `.<id>.<pid>.tmp`. Los ids deben cumplir `[A-Za-z0-9_.-]+`. Requiere `pyarrow` en tiempo de importación.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `ordered_files` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos en paralelo |

Siempre en sitio. Repara timestamps inválidos interpolando con vecinos y añade la malla de **15 min de los años ISO 2021 y 2022** (constantes en el código). Filas nuevas: `value_kwh=""`, `imp=1`, columnas ISO recalculadas; copian los metadatos de la primera fila del grupo. Sort final por `id, timestamp`.

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `ordered_files` | CSV o carpeta |
| `-o`, `--output-dir` | `None` | Por defecto `locf_files/` junto a la entrada |
| `--in-place` | `False` | Sobrescribir la entrada (incompatible con `-o`) |
| `-w`, `--workers` | `8` | Procesos en paralelo |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas existentes |

Imputación media de vecinos del mismo `weekday+hora+minuto`, por grupo de `id`; `imp` acumulativo (`int8`). Resumen con nuevas imputaciones / ya imputadas / sin imputar / timestamps inválidos. ⚠️ En este dataset hay un error en la rama «ya procesado» (ver [limitaciones](#limitaciones-y-discrepancias-conocidas)).

#### `heatmap_kwh.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `csv_path` (posicional) | obligatorio | CSV a visualizar |
| `--save` | `/tmp/heatmap_<stem>.png` | Ruta del PNG |
| `--html` | `None` | Generar además HTML interactivo |
| `--no-show` | `False` | No abrir el visor |
| `--iso-year` | año con más datos | Solo `2021` o `2022` (`choices`) |

Versión reducida: columna de valor `value_kwh` y paso de 15 min fijos, sin `--id`, `--value-col`, `--agg` ni `--list-years`. Agrupa duplicados por `(timestamp, id)` con `mean`, suma entre ids, rellena el año ISO completo y normaliza colores con p95.

### LCL / London Low Carbon (Reino Unido)

**Datos:** `LCL/CC_LCL-FullData.csv` (columnas `LCLid`, `DateTime`, `KWH/hh (per half hour) `, `stdorToU`); ~5.561 ficheros en `ordered_files/` y `locf_files/`. Resolución de 30 min.

#### `run_pipeline.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `--data-dir` | automática (`CC_LCL-FullData.csv`, si no `LCL/`) | CSV o carpeta de entrada |
| `--ordered-dir` | `<raíz>/ordered_files` | Ficheros por id |
| `--locf-dir` | `<raíz>/locf_files` | Salida imputada |
| `--workers` | `8` | Procesos en paralelo |
| `--min-days-pct` | `75.0` | Cobertura mínima para completar un año ISO |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--force` | `False` | Rehacer order, ISO y LOCF |
| `--skip-order` | `False` | Usar `ordered_files` existente |
| `--heatmap` | `""` (activo) | Ruta CSV de entrada del heatmap; sin valor usa `locf_files` |
| `--no-heatmap` | — | Desactivar el heatmap final |
| `--heatmap-html`, `--heatmap-id`, `--heatmap-year` | `None` | HTML, filtro de id y año del heatmap |

Orden: `order_by_user.py <data-dir> -o <ordered_dir> [--limit-files] [--force]` (se omite si `ordered_files` ya tiene CSV y no hay `--force`) → `add_iso_columns.py <ordered_dir> -w <workers> [-f]` → `fix_timestamps.py <ordered_dir> -w <workers> --min-days-pct <pct> [--limit-files]` → `apply_locf.py <ordered_dir> -o <locf_dir> -w <workers> [--limit-files] [--force]` → `heatmap_kwh.py <target> --save <raíz>/heatmap.png --no-show [flags]`.

#### `order_by_user.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../LLC` | CSV o carpeta |
| `-o`, `--output-dir` | `<ruta>/ordered_files` | Carpeta de salida |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--user-id` | `None` | Regenerar solo ese id |
| `-f`, `--force` | `False` | Rehacer existentes |

Renombra `LCLid→id`, `DateTime→timestamp`, `KWH/hh*→value_kwh`; bloques de 500.000 filas, LRU de 128 ficheros, temporales `.<id>.<pid>.tmp` y `.<id>.<pid>.s.tmp`, orden final por timestamp. `Null/NULL/null` → celda vacía. IDs inválidos se omiten.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../LLC` | CSV o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-w`, `--workers` | `4` | Procesos |
| `-f`, `--force` | `False` | Reprocesar |

Esquema de salida: `id,timestamp,value_kwh,stdorToU,weekday,iso_week,iso_year,hora,minutos` + extras. Conserva solo filas con timestamp, valor e id válidos; `value_kwh` a float.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../LLC/ordered_files` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--min-days-pct` | `75.0` | Umbral de días presentes por año ISO |

En sitio. Importa utilidades de `apply_locf.py`. Malla de 30 min; años ISO con ≥ umbral; `imp=1` en filas reparadas/añadidas; reporte de cobertura en memoria (este script no escribe `.iso_years.csv`).

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../LLC/ordered_files` | CSV o carpeta |
| `-o`, `--output-dir` | `locf_files/` junto a la entrada | Destino |
| `--in-place` | `False` | Sobrescribir entrada |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas |

Imputa `value_kwh` con vecinos del mismo slot semanal; conserva `imp` previo; `format(value, ".12g")`.

#### `heatmap_kwh.py`

Opciones comunes de la [sección de visualización](#visualización-mapas-de-calor), con estos valores propios:

- `csv_path` por defecto `../LLC/ordered_files`
- `--value-col` = `value_kwh`, `--png-height` = `12`, 48 slots/día
- `--id` filtra por `id`; `--iso-year` por defecto el año con más datos
- `--list-years` muestra cobertura ISO (días, slots, imputados) y sale sin generar imagen

```bash
python3 LCL_SCRIPTS/heatmap_kwh.py LCL/locf_files --iso-year 2013 --save mapa.png --no-show
```

### Fluvius (Bélgica)

**Datos:** CSV originales en neerlandés en `Fluvius/` (≈2.400 hogares, 15 min, 2024). Traducción de columnas:

| Original | Normalizada |
|---|---|
| `EAN_ID` | `id` |
| `Datum` | `date` |
| `Datum_Startuur` | `timestamp` |
| `Volume_Afname_KWh` | `offtake_kwh` |
| `Volume_Injectie_KWh` | `injection_kwh` |
| `Warmtepomp_Indicator` / `Elektrisch_Voertuig_Indicator` / `PV_Installatie_Indicator` | `heat_pump_indicator` / `electric_vehicle_indicator` / `pv_installation_indicator` |
| `Contract_Categorie` | `contract_category` (`Residentieel→Residential`, `Niet-residentieel→Non-residential`, `Professioneel→Professional`, `Kleinverbruik→Small consumption`) |

Los timestamps traen sufijo `Z` (`2024-01-01T00:00:00.000Z`): se elimina sin convertir zona, conservando la hora local belga. En otoño hay dos filas con el mismo timestamp local (CEST y CET): se conservan y el heatmap las promedia.

#### `run_pipeline.py`

Mismos argumentos que el orquestador de LCL (`--data-dir` por defecto `../Fluvius`, `--ordered-dir`, `--locf-dir`, `--workers 8`, `--min-days-pct 75`, `--limit-files`, `--force`, `--skip-order`, `--heatmap`/`--no-heatmap`, `--heatmap-html`, `--heatmap-id`, `--heatmap-year`). Secuencia: order → ISO → fix → LOCF → heatmap (`<raíz>/heatmap.png`).

#### `order_by_user.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Fluvius` | CSV o carpeta |
| `-o`, `--output-dir` | `<ruta>/ordered_files` | Destino |
| `--chunk-rows` | `250000` | Filas por bloque |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--user-id` | `None` | Regenerar solo ese EAN (usa `grep`) |
| `-f`, `--force` | `False` | Rehacer existentes |

Traduce columnas y valores antes de agrupar. Orden estable por timestamp (`mergesort`) para preservar las dos horas repetidas de octubre.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Fluvius` | CSV o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-w`, `--workers` | `4` | Procesos |
| `-f`, `--force` | `False` | Reprocesar |

Bloques de 250.000 filas; salida `id,date,timestamp,offtake_kwh,injection_kwh,heat_pump_indicator,electric_vehicle_indicator,pv_installation_indicator,contract_category,weekday,iso_week,iso_year,hora,minutos` + extras. Descarta timestamps inválidos.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Fluvius/ordered_files` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--min-days-pct` | `75.0` | Umbral para años ISO distintos de 2024 |

En sitio. Completa **2024 siempre** y otros años con ≥ umbral. Malla de 15 min en hora de reloj (incluye los slots inexistentes de marzo); filas nuevas con `offtake_kwh`/`injection_kwh` vacíos e `imp=1`, copiando indicadores y categoría del primer registro del id.

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Fluvius/ordered_files` | CSV o carpeta |
| `-o`, `--output-dir` | `locf_files/` junto a la entrada | Destino |
| `--in-place` | `False` | Sobrescribir entrada |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas |

Imputa por separado `offtake_kwh` e `injection_kwh` con vecinos del mismo `weekday+hora+minuto`, dentro de cada `id`.

#### `heatmap_kwh.py`

Opciones comunes; valores propios: `csv_path` = `../Fluvius/ordered_files`, `--value-col` = `offtake_kwh` (no `injection_kwh`), `--png-height` = `6`, 96 slots/día, `--id` filtra por EAN, `--iso-year` por defecto el año con más datos.

### Elec-tariffs.ie (Irlanda)

**Datos:** `Elec-tariffs.ie/SM Data 2.0/MPRN_*.csv` (~2.989 contadores, 30 min). Formato original: `MPRN_Anon`, `Read Date and End Time` (`dd-mm-YYYY HH:MM` o `dd-mm-yy HH:MM`, también con `/`), `Read Type`, `Read Value`. Tras `merge_read_types.py`: `Active Import (kW)` y `Active Export (kW)`.

#### `run_pipeline.py`

**Sin argumentos CLI.** Usa `workers = 8` fijos y detecta automáticamente la carpeta con CSV dentro de `Elec-tariffs.ie/` (normalmente `SM Data 2.0`). Orden: `order_by_user.py <data-dir> -o <ordered_dir>` → `merge_read_types.py <ordered_dir>` → `add_iso_columns.py <ordered_dir>` → `fix_timestamps.py <ordered_dir> -w 8` → `apply_locf.py <ordered_dir> -o <locf_dir> -w 8`. No incluye heatmap.

```bash
cd Elec-tariffs_SCRIPTS && python3 run_pipeline.py
```

#### `order_by_user.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Elec-tariffs.ie` | CSV o carpeta |
| `-o`, `--output-dir` | `<ruta>/ordered_files` | Destino |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--user-id` | `None` | Regenerar solo ese MPRN |
| `-f`, `--force` | `False` | Rehacer existentes |

Exige `MPRN_Anon` y `Read Date and End Time` en la cabecera del primer fichero. Agrupa en bloques consecutivos, bloques de 500.000 filas, ordena por fecha con `mergesort` y escribe `<MPRN>.csv`. Fechas no válidas quedan al final y se contabilizan.

#### `merge_read_types.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Elec-tariffs.ie` | CSV o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-f`, `--force` | `False` | Reprocesar archivos ya fusionados |

Reconoce exactamente `Active Import Interval (kW)` y `Active Export Interval (kW)` (tras `strip`). Agrupa por todas las demás columnas y suma ambos tipos en las columnas nuevas, rellenando NaN con `0.0`. Carga el CSV completo en memoria.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Elec-tariffs.ie` | CSV o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-f`, `--force` | `False` | Reprocesar |

Añade las cinco columnas temporales desde `Read Date and End Time` (acepta `-` y `/`, años de 2 y 4 dígitos). Bloques de 250.000 filas; descarta filas con fecha inválida.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Elec-tariffs.ie/ordered_files` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--min-days-pct` | `75.0` | Umbral para años ISO distintos de 2024 |
| `--report` | `<entrada>.iso_years.csv` | Ruta del informe de cobertura |
| `--no-report` | `False` | No generar el informe |

En sitio. Completa 2024 siempre y otros años con ≥ umbral, malla de 30 min, `imp=1` en filas reparadas/añadidas, actualiza columnas ISO y escribe el informe con las 12 columnas estándar.

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../Elec-tariffs.ie/ordered_files` | CSV o carpeta |
| `-o`, `--output-dir` | `locf_files/` junto a la entrada | Destino |
| `--in-place` | `False` | Sobrescribir entrada |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas |

Acepta tanto el formato fusionado (`Active Import (kW)` / `Active Export (kW)`) como el original (`Read Value` + `Read Type`). Imputa celdas vacías con vecinos del mismo slot semanal dentro de cada MPRN.

#### `heatmap_kwh.py`

Opciones comunes, más las específicas de este dataset:

- `csv_path` por defecto `../Elec-tariffs.ie/SM Data 2.0/ordered_files`
- `--export` usa `Active Export (kW)` en vez de `Active Import (kW)`
- `--read-type` (defecto `Import`) filtra el tipo cuando se usa `Read Value`
- `--iso-year` por defecto `2024`; `--png-height` = `12`, 48 slots/día
- `--value-col` detecta automáticamente la columna de valor; `--list-years` inspecciona cobertura ISO

### Eslovaquia (Bendík, 2023)

**Datos:** `Eslovaquia-dataset/Dataset of 15-minute values .../repository/meters_*_measurement.json` (1.001 ficheros, 1.000 medidores, año ISO 2016). Cada JSON es una lista de registros diarios con `meterID`, `year`, `month`, `day`, arrays `consumption`, `laggingReactivePower`, `leadingReactivePower` (96 valores) y totales diarios.

#### `run_pipeline.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `--json-dir` | automática | Carpeta con `meters_*_measurement.json` |
| `--csv-dir` | `Eslovaquia-dataset/csv_output` | CSV por medidor |
| `--locf-dir` | `Eslovaquia-dataset/locf_files` | Salida imputada |
| `--workers` | `8` | Procesos |
| `--min-days-pct` | `75.0` | Cobertura mínima por año ISO |
| `--limit-files` | `None` | Solo los primeros N medidores/ficheros |
| `--force` | `False` | Rehacer json, ISO y LOCF |
| `--skip-json` | `False` | Usar `csv_output` existente |
| `--heatmap` | `""` (activo) | Ruta de **entrada** del heatmap; sin valor usa `locf_files` |
| `--no-heatmap` | — | Desactivar heatmap |
| `--heatmap-html`, `--heatmap-id`, `--heatmap-year` | `None` | HTML, `meterID` y año ISO del heatmap |

Secuencia: `json_to_csv.py <json-dir> --output <csv-dir> [--limit] [--overwrite]` → `add_iso_columns.py <csv-dir> -w <workers> [-f]` → `fix_timestamps.py <csv-dir> -w <workers> --min-days-pct <pct> [--limit-files]` → `apply_locf.py <csv-dir> -o <locf-dir> -w <workers> [--limit-files] [--force]` → `heatmap_kwh.py <target> --save Eslovaquia-dataset/heatmap.png --no-show [flags]`.

#### `json_to_csv.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `None` | Directorio de entrada (alternativa a `--input`) |
| `--input`, `-i` | `.../repository` | Directorio con los JSON |
| `--output`, `-o` | `<input>/csv_output` | Destino de los CSV |
| `--single-file`, `-s` | `None` | Escribir todo en un único CSV |
| `--limit` | `None` | Solo los primeros N medidores |
| `--overwrite`, `-f` | `False` | Sobrescribir salidas existentes |

Genera `meters_<id>.csv` con 10 columnas: `meterID,timestamp,consumption_kwh,laggingReactivePower_kvarh,leadingReactivePower_kvarh,lowConsumptionSum_kwh,highConsumptionSum_kwh,maxConsumption_kw,laggingReactivePowerSum_kvarh,leadingReactivePowerSum_kvarh`. Un intervalo por fila (`00:00`, `00:15`, …), con timestamps locales naive; los totales diarios se repiten en cada fila del día. Días sin lecturas generan una sola fila a las `00:00`.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `Eslovaquia-dataset/csv_output` | CSV o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-w`, `--workers` | `4` | Procesos |
| `-f`, `--force` | `False` | Reprocesar |

Bloques de 250.000 filas; añade las cinco columnas ISO; descarta timestamps inválidos; avisa si un CSV contiene más de un `meterID`.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `csv_output` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--min-days-pct` | `75.0` | Umbral `>=` de días presentes por año ISO |

En sitio. Completa los años ISO que superen el umbral (no hay año forzado). Malla de 15 min; filas nuevas con `consumption_kwh` y totales diarios vacíos e `imp=1`. **No escribe** el informe de cobertura: lo calcula en memoria.

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `csv_output` | CSV o carpeta |
| `-o`, `--output-dir` | `locf_files/` junto a la entrada | Destino |
| `--in-place` | `False` | Sobrescribir entrada |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas |

Imputa **solo** `consumption_kwh` con vecinos del mismo `weekday+hora+minuto` por `meterID`; las columnas reactivas y los totales diarios no se imputan. Conserva `imp` previo.

#### `heatmap_kwh.py`

Opciones comunes, con: `csv_path` = `Eslovaquia-dataset/locf_files`, `--id` filtra por `meterID`, `--value-col` = `consumption_kwh`, `--png-height` = `6`, 96 slots/día, `--iso-year` por defecto el año con más datos, `--list-years` para cobertura ISO.

### SAVE (Reino Unido)

**Datos:** `SAVE/save/csv/nax-*.csv` (restrictivo; ~3.770 hogares, 15 min, 2017–2018). Columnas: `bmg_id`, `received_timestamp`, `recorded_timestamp` (epoch UTC), `energy` (**acumulado en Wh**), `timestamp_local` (hora UK `Europe/London`, naive). El pipeline genera `ordered_files/`, `locf_files/` (con `true_wh`, el delta por intervalo) e `iso_years.csv`.

#### `run_pipeline.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `--data-dir` | automática (`../SAVE/save/csv`, si no `../SAVE/save`) | CSV o carpeta |
| `--ordered-dir` | `<raíz>/ordered_files` | Ficheros por id |
| `--locf-dir` | `<raíz>/locf_files` | Salida imputada |
| `--workers` | `8` | Procesos |
| `--min-days-pct` | `75.0` | Cobertura mínima por año ISO |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--local-timestamp` | `auto` | `auto` detecta si falta `timestamp_local`; `always` fuerza; `never` omite |
| `--force` | `False` | Rehacer order, ISO y LOCF |
| `--skip-order` | `False` | Usar `ordered_files` existente |
| `--heatmap` / `--no-heatmap` | `""` (activo) / — | Entrada del heatmap / desactivarlo |
| `--heatmap-html`, `--heatmap-id`, `--heatmap-year` | `None` | HTML, id y año del heatmap |
| `--heatmap-no-delta` | `False` | No convertir `energy` acumulado a delta en el heatmap |

Secuencia: order → `add_timestamp_local.py` (condicional) → ISO → fix → LOCF → heatmap (`<raíz>/heatmap.png`).

#### `order_by_user.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../SAVE/save/csv` | CSV o carpeta |
| `-o`, `--output-dir` | `<ruta>/ordered_files` | Destino |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--user-id` | `None` | Regenerar solo ese id |
| `-f`, `--force` | `False` | Rehacer existentes |
| `--max-open` | `128` | Ficheros abiertos a la vez |
| `--chunk-rows` | `500000` | Filas por bloque |

Prioriza `nax-*.csv`; ignora ficheros `survey`, `response` y `time_use`. Normaliza `bmg_id→id` y ordena por `timestamp_local` con desempate `recorded_timestamp`.

#### `add_timestamp_local.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `.` | CSV, CSV.GZ o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-w`, `--workers` | `4` | Procesos |
| `-f`, `--force` | `False` | Reprocesar aunque exista la columna |
| `--source` | `recorded_timestamp` | Columna epoch UTC de origen |
| `--tz` | `Europe/London` | Zona horaria IANA destino |

Añade `timestamp_local` con formato `YYYY-MM-DD HH:MM:SS` (naive), detectando automáticamente si el epoch está en segundos o milisegundos. Soporta `.gz`.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `.` | CSV/CSV.GZ o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-w`, `--workers` | `4` | Procesos |
| `-f`, `--force` | `False` | Reprocesar |
| `--time-col` | `timestamp_local` (fallback `recorded_timestamp`) | Columna temporal de origen |

Añade `weekday, iso_week, iso_year, hora, minutos`. Si la columna es epoch numérico la interpreta como UTC; por eso se recomienda usar ya `timestamp_local`.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `../SAVE/save/ordered_files` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--min-days-pct` | `75.0` | Umbral de días presentes por año ISO |
| `--report` | `<entrada>.iso_years.csv` | Informe de cobertura |
| `--no-report` | `False` | No generar informe |

En sitio; repara `timestamp_local`, completa malla de 15 min para años ISO con ≥ umbral, deja `energy` vacío e `imp=1` en las filas nuevas, y actualiza columnas ISO.

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `ordered_files` | CSV o carpeta |
| `-o`, `--output-dir` | `locf_files/` junto a la entrada | Destino |
| `--in-place` | `False` | Sobrescribir entrada |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas |

Como `energy` es acumulado, calcula primero los deltas por intervalo, estima los huecos con vecinos del mismo slot (`(weekday, hora, minuto)`) y **reconstruye el acumulado** para mantener la monotonicidad. Escribe `energy`, `true_wh` (delta) e `imp`.

#### `heatmap_kwh.py`

Opciones comunes, con: `csv_path` = `locf_files`, `--value-col` resuelve `true_wh` → `energy` → otras; por defecto convierte acumulados en deltas salvo `--no-delta`; usa `timestamp_local`, `--png-height` = `6`, 96 slots/día, `--id` filtra por id/bmg_id, `--list-years` para cobertura ISO.

### HEAPO (Suiza)

**Datos:** `heapo/smart_meter_data/15min/*.csv` (~2.815 ficheros) separados por `;` con `Household_ID;Group;AffectsTimePoint;Timestamp;kWh_received_Total;kWh_received_HeatPump;kWh_received_Other;...`. El timestamp trae offset `+00:00` que se elimina (hora UTC naive). También hay `cumulative_counters/`, `daily/`, `monthly/` y `overview/`. Solo hogares con bomba de calor.

**No hay `run_pipeline.py` ni `order_by_user.py`**: hay que ejecutar los cuatro scripts manualmente. Los CSV de `15min/` ya vienen por hogar, por lo que no se necesita agrupación.

#### `add_iso_columns.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `heapo/smart_meter_data/15min` | CSV o carpeta |
| `-o`, `--output-dir` | `None` (en sitio) | Destino |
| `-w`, `--workers` | `4` | Procesos |
| `-f`, `--force` | `False` | Reprocesar |

Lee con `sep=";"`, renombra a `id,timestamp,value_kwh,heat_pump_kwh,other_kwh,group,affects_timepoint`, calcula `value_kwh` a partir del total o, si falta, de la suma de componentes, y añade las cinco columnas ISO. Escribe CSV con `,`.

#### `fix_timestamps.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `heapo/smart_meter_data/15min` | CSV o carpeta |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `--min-days-pct` | `75.0` | Umbral de días presentes por año ISO |
| `--report` | `<carpeta>/ordered_files.iso_years.csv` | Informe de cobertura |
| `--no-report` | `False` | No generar informe |

En sitio; malla de 15 min en UTC naive; años ISO con ≥ umbral; filas nuevas vacías con `imp=1`.

#### `apply_locf.py`

| Argumento | Defecto | Descripción |
|---|---|---|
| `path` (posicional) | `heapo/smart_meter_data/15min` | CSV o carpeta |
| `-o`, `--output-dir` | `<carpeta>/locf_files` | Destino |
| `--in-place` | `False` | Sobrescribir entrada |
| `-w`, `--workers` | `8` | Procesos |
| `--limit-files` | `None` | Solo los primeros N ficheros |
| `-f`, `--force` | `False` | Rehacer salidas |

Imputa `value_kwh` con vecinos del mismo slot semanal; si `value_kwh` falta pero hay componentes, usa `heat_pump_kwh + other_kwh` como valor real. No imputa las componentes por separado.

#### `heatmap_kwh.py`

Opciones comunes; `csv_path` = `heapo/smart_meter_data/15min`, `--value-col` = `value_kwh`, `--png-height` = `6`, 96 slots/día, `--list-years` calcula completitud por slots (criterio más estricto que el de días).

```bash
python3 heapo_scripts/add_iso_columns.py heapo/smart_meter_data/15min -o heapo/smart_meter_data/15min/ordered_files
python3 heapo_scripts/fix_timestamps.py heapo/smart_meter_data/15min/ordered_files -w 8
python3 heapo_scripts/apply_locf.py heapo/smart_meter_data/15min/ordered_files -o heapo/smart_meter_data/15min/locf_files -w 8
python3 heapo_scripts/heatmap_kwh.py heapo/smart_meter_data/15min/locf_files --save mapa.png --no-show
```

## Visualización: mapas de calor

Todos los `heatmap_kwh.py` (salvo la versión reducida de CKW) comparten estas opciones:

| Opción | Defecto | Descripción |
|---|---|---|
| `csv_path` (posicional) | depende del dataset | CSV o carpeta de CSV a visualizar |
| `--save` | `/tmp/heatmap_<stem>.png` | Ruta del PNG |
| `--html` | `None` | Generar además un HTML interactivo (tooltip con fecha, ISO, slot y valor real/normalizado) |
| `--no-show` | `False` | Generar el PNG sin abrir el visor del sistema |
| `--png-width` / `--png-height` | `6` / `6` o `12` | Tamaño lógico de cada celda del PNG |
| `--png-scale` | `3` | Sobremuestreo para antialiasing |
| `--id` | `None` | Filtrar por usuario/contador |
| `--value-col` | propio de cada dataset | Columna de valor |
| `--agg` | `sum` | `sum` o `mean` para agregar varios ids en el mismo slot |
| `--date-from` / `--date-to` | `None` | Rango de fechas `YYYY-MM-DD`, inclusive |
| `--iso-year` | año con más datos (2024 en Elec-tariffs) | Año ISO a mostrar |
| `--list-years` | `False` | Imprimir cobertura por año ISO y salir (sin imagen) |
| `--vmax` | `None` | Tope fijo de la escala de color |
| `--percentile` | `95` | Percentil usado como techo de color si no hay `--vmax` |
| `--cell-width` / `--cell-height` | `11` / `5` | Tamaño de celda en el HTML |

Características comunes:

- Eje X: días del año ISO (etiquetas `W01`, `W02`, …); eje Y: slots del día (15 o 30 min, `00:00` … `23:45`/`23:30`).
- Los duplicados de mismo timestamp/id se promedian; después se agrega entre ids con `--agg`.
- El año ISO se rellena hasta su semana final; los días/slots sin lecturas quedan vacíos y se pintan en gris.
- La barra de color muestra el valor **normalizado 0–1** (`valor / vmax`, recortado a 1); el tooltip y el caption muestran los kWh reales. Por defecto `vmax = p95` de los valores finitos.
- El PNG se guarda con Pillow (`dpi=(150,150)`, paleta YlOrRd de 9 paradas); sin `--save` va a `/tmp` y se avisa por consola.
- `--list-years` informa de la cobertura por año ISO (días, slots, imputados) y **no** genera PNG/HTML.
- Requiere `Pillow`. En entornos sin `DISPLAY`/`WAYLAND_DISPLAY`, el visor no se abre: usar `--no-show`.

```bash
python3 Fluvius_SCRIPTS/heatmap_kwh.py Fluvius/locf_files --iso-year 2024 --save mapa.png --html mapa.html --no-show
python3 esl-scripts/heatmap_kwh.py Eslovaquia-dataset/locf_files --id 1000 --list-years
```

## Limitaciones y discrepancias conocidas

- **CKW `apply_locf.py`**: en la rama «Ya procesado (omitido)» se devuelven 6 valores pero `main()` desempaqueta 7 → `ValueError`. Afecta a ejecuciones incrementales sin `-f` cuando la salida ya existe. Corrección mínima: añadir un `0` antes de `None` en ese `return`.
- **`--force` no se propaga a `fix_timestamps.py` en ningún pipeline**: ese script siempre reescribe en sitio. En CKW tampoco llega a la conversión Parquet, que siempre reconvierte y no borra el original.
- **`--limit-files` no se propaga por igual**: en los orquestadores de LCL, Fluvius, Eslovaquia y SAVE no llega a `add_iso_columns.py` (ni al heatmap); en Eslovaquia `add_iso_columns.py` procesa todos los CSV aunque el resto esté limitado.
- **`--heatmap RUTA` es la ruta de entrada**, no de salida (LCL, Fluvius, Eslovaquia, SAVE): el PNG siempre se guarda en `<raíz>/heatmap.png` (o en `Eslovaquia-dataset/heatmap.png`). `--no-heatmap` y `--heatmap` comparten destino; el último flag indicado gana.
- **Imputación «LOCF»**: ningún `apply_locf.py` aplica LOCF clásico; todos usan media de vecinos del mismo `weekday+hora+minuto`. Las filas sin vecinos reales quedan sin imputar y se cuentan.
- **DST**: las rejillas son de hora de reloj naive (sin `tz_localize`). En otoño los timestamps repetidos se colapsan en CKW y se conservan/ prommedian en Fluvius, LCL y SAVE; en primavera se añaden slots inexistentes que después se imputan. El cambio de hora no se modela explícitamente en Eslovaquia ni HEAPO.
- **Pérdida de filas**: `add_iso_columns.py` descarta filas con timestamps no parseables en CKW, LCL, Fluvius, Elec-tariffs, Eslovaquia y SAVE (solo las cuenta en el resumen). `order_by_user.py` omite ids que no cumplen `[A-Za-z0-9_.-]+`.
- **Escritura destructiva**: `fix_timestamps.py` y `add_iso_columns.py` en modo in-place sobrescriben sin backup. Usar copias de los datos originales.
- **`order_by_user.py`** asume que las filas de un mismo id son contiguas dentro de cada bloque leído; si no lo están, el archivo del usuario puede escribirse en varios tramos (se ordena al final, pero el proceso es menos eficiente). CKW solo considera ficheros diarios con nombre numérico.
- **Textos de ayuda desactualizados**: el help de `--min-days-pct` en `esl-scripts/fix_timestamps.py` menciona «distinto de 2024», pero `ISO_YEAR = None`; la descripción de `esl-scripts/apply_locf.py` menciona «reactive power» aunque solo imputa `consumption_kwh`; en CKW `fix_timestamps.py` el `-w` no tiene texto de ayuda y años/paso están fijos en el código.
- **Rendimiento**: los datasets tienen miles de ficheros y decenas de GB. Usar `--limit-files` para probar, `--workers` para paralelizar y procesar por carpeta/año. Los heatmap leen por bloques de 1.000.000 de filas; `apply_locf.py` y `merge_read_types.py` cargan cada CSV completo en memoria.
