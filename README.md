# Labelización anatómica venosa (`labelling/`)

Modelos que asignan **etiquetas anatómicas lateralizadas (0–9)** a las segmentaciones
venosas de nnUNet (**entrada 0–6**). Es el paso posterior a la segmentación bruta: no
decide *qué es vaso*, sino *qué vaso es cada estructura* y a qué lado pertenece.

La identidad de un vaso venoso cerebral depende sobre todo de **dónde está en el
espacio** (posición relativa a la línea media / al seno sagital superior), no de su
textura local. Por eso las features más discriminativas son geométricas.

> Nota: nada de esta carpeta lo importa el pipeline de producción (`veinomics/`,
> `segment.py`). Es un módulo independiente de labelización/experimentación.

---

## Las dos variantes

| | **`trained_model/`** — modelo entrenado (por componentes) | **`geolabel_planes/`** — semiautomático por planos |
|---|---|---|
| Script | `labelling_model.py` | `geolabel.py` |
| Granularidad | **componente conexa** (1 CC = 1 etiqueta) | **por vóxel** |
| Clasificador | `HistGradientBoostingClassifier` | `HistGradientBoostingClassifier` |
| Features clave | 26 por CC: centroide físico, centroide **relativo al SSS**, forma (PCA), histograma de labels nnUNet, bbox | por vóxel: one-hot de clase de entrada + **distancia con signo al plano medio-sagital** (PCA sobre estructuras de línea media, robusto a inclinación de cabeza), lateralidad, altura, AP, radio, distancias a Galeno/SSS |
| Post-proceso | voto mayoritario de GT por CC | limpieza de componentes < 30 vóxeles + relleno de huecos por vecino más cercano |
| CLI | no (solo `__main__` que entrena) | sí: `train` / `predict` / `predict_folder` |
| Modelo salida | `best_labelling_model.pkl` | `geolabel_model.pkl` |
| Doc detallada | `LABELLING_MODEL_EXPLAINED.md` | `GeoLabel_technical_description.docx` |

**¿Cuál usar?** `geolabel_planes/` es la variante vigente y la usada para generar
figuras/métricas y auto-etiquetar casos nuevos (mejor lateralidad gracias al plano
medio-sagital por PCA). `trained_model/` es el enfoque alternativo a nivel de
componente conexa.

---

## Esquema de labels

**Entrada (nnUNet TopBrain, 0–6):**

| 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Fondo | VOG (Vena de Galeno) | STS (Seno transverso) | ICV (Vena cerebral interna) | RBVR (Rosenthal dcha) | LBVR (Rosenthal izq) | SSS (Seno sagital superior) |

> `geolabel.py` usa una convención de entrada propia (`INPUT_CLASSES=[1..7]`, `SSS_INPUT=5`);
> `labelling_model.py` asume `6=SSS`. Ver la cabecera de cada script.

**Salida (Ground Truth lateralizado, 0–9):**

| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| Vein of Galen | Straight sinus | Internal cerebral vein | Basal vein of Rosenthal | Superior sagittal sinus | Transverse-sigmoid (R) | Transverse-sigmoid (L) | Cortical veins (R) | Cortical veins (L) |

---

## Uso

Todos los comandos se ejecutan **desde la raíz del repo**. Los scripts esperan los
datos en `segments/` (entradas nnUNet) y `segments_labellized_cleaned/` (GT), que
permanecen en la raíz del repositorio (no dentro de `labelling/`).

### Semiautomático por planos (`geolabel_planes/`)

```powershell
# Entrenar (guarda geolabel_model.pkl + geolabel_metrics.json)
py -3.10 labelling/geolabel_planes/geolabel.py train

# Predecir un caso
py -3.10 labelling/geolabel_planes/geolabel.py predict --input segments\0001.nii.gz --output 0001_pred.nii.gz

# Predecir una carpeta entera
py -3.10 labelling/geolabel_planes/geolabel.py predict_folder --in_folder segments --out_folder segments_pred
```

Scripts auxiliares (cargan `geolabel.py` y el modelo por `importlib`):

```powershell
py -3.10 labelling/geolabel_planes/_autolabel.py        # auto-etiqueta los IDs de _todo_ids.txt -> segments_autolabeled/
py -3.10 labelling/geolabel_planes/metrics_excel.py     # metricas por caso/clase -> geolabel_metrics.xlsx
py -3.10 labelling/geolabel_planes/plot_metrics.py      # figuras de publicacion -> figuras_geolabel/
py -3.10 labelling/geolabel_planes/render_all_labels.py # render 3D GT vs prediccion (test)
py -3.10 labelling/geolabel_planes/render_errors.py     # peores casos por clase debil (lee geolabel_metrics.xlsx)
py -3.10 labelling/geolabel_planes/render_more.py       # render de casos nuevos sin GT
py -3.10 labelling/geolabel_planes/_make_docx.py        # regenera GeoLabel_technical_description.docx
```

### Modelo entrenado por componentes (`trained_model/`)

```powershell
# Entrena y guarda best_labelling_model.pkl (usa cache features_cache.pkl)
py -3.10 labelling/trained_model/labelling_model.py
```

Ver `trained_model/LABELLING_MODEL_EXPLAINED.md` para el detalle de funciones y features.

---

## Artefactos (repo *code-only*)

Este repo es **solo código**: los modelos entrenados y las salidas regenerables
**no se versionan** (ver `.gitignore`). Se quedan en tu disco local pero no van a
GitHub. Para regenerarlos, ejecuta los comandos de arriba.

Archivos que **sí** se versionan:

| Archivo | Rol |
|---|---|
| `geolabel_planes/geolabel.py` + scripts `.py` | Código del modelo y de figuras/métricas |
| `geolabel_planes/geolabel_metrics.json` | Métricas de test vigentes (`test_ids`, per_class, per_case, global) |
| `geolabel_planes/geolabel_metrics_v1.json` | Métricas del baseline v1 — necesarias para las figuras de ablación |
| `geolabel_planes/_todo_ids.txt` | Lista de IDs a auto-etiquetar / renderizar |
| `trained_model/labelling_model.py` + `LABELLING_MODEL_EXPLAINED.md` | Código y doc del modelo por componentes |

Ignorados por git (quedan en local, se regeneran con los scripts):

- `*.pkl` — modelos entrenados (`geolabel_model.pkl`, `best_labelling_model.pkl`).
  Regenerar con `geolabel.py train` / `labelling_model.py`.
- `figuras_geolabel/`, `*.xlsx`, `*.docx` — figuras y reportes (los generan
  `plot_metrics.py`, `render_*.py`, `metrics_excel.py`, `_make_docx.py`).

### Carpeta de archivo: `labelling_archive/` (fuera del repo)

Artefactos antiguos/redundantes que **no** se borraron pero se sacaron del repo
limpio (también gitignorada):

- `geolabel_model_v1.pkl`, `geolabel_model_v2.pkl` — versiones previas.
- `geolabel_metrics_v2.json`, `geolabel_metrics.xlsx`, `GeoLabel_technical_description.docx`.
- `figuras_geolabel/` — figuras ya generadas.
- `best_labelling_model.pth` — intento legacy en PyTorch (sin usar).
- `features_cache.pkl` — caché de features del modelo por componentes.

---

## Qué NO está aquí

Estas utilidades operan sobre el GT y **no** pertenecen a ningún modelo, por lo que
se dejaron en la raíz del repo:

- `check_labels.py` — inspección de volúmenes por label.
- `compute_panels.py` + `panel_*.csv` / `panels_BCD_all.csv` — cálculo de paneles B/C/D.
- Scripts diagnósticos de un solo uso: `_diag_class4.py`, `_fix0189.py`, `_scan*.py`,
  `fix_segments.py`, `remove_small_islands.py`.
