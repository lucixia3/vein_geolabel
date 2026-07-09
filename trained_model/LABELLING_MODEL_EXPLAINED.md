# Explicación detallada: `labelling_model.py`

## ¿Qué hace este script?

Entrena un **clasificador de componentes conexas** para asignar etiquetas anatómicas a segmentos vasculares cerebrales. En lugar de clasificar vóxel a vóxel (como haría una U-Net de parches), opera a nivel de **componente conexa**: cada región continua del volumen segmentado recibe una única etiqueta anatómica.

---

## Motivación del diseño

| Enfoque alternativo (U-Net de parches) | Este enfoque (componentes conexas) |
|---|---|
| Clasifica vóxeles localmente | Clasifica regiones enteras |
| No tiene contexto global | Usa posición global en mm |
| Dificultad para distinguir L/D (ej. senos transversos) | La posición relativa al SSS es clave para lateralidad |
| Necesita mucho dato | Funciona bien con ~73 volúmenes |

La identidad de un vaso venoso cerebral depende de **dónde está en el espacio**, no de cómo se ve localmente. Por eso las features más discriminativas son las coordenadas físicas, no la textura.

---

## Etiquetas usadas

### Entrada (nnUNet TopBrain, labels 0–6)
| Valor | Estructura |
|---|---|
| 0 | Background |
| 1 | VOG (Vena de Galeno) |
| 2 | STS (Seno Transverso) |
| 3 | ICV (Vena Cerebral Interna) |
| 4 | RBVR (Vena de Rosenthal derecha) |
| 5 | LBVR (Vena de Rosenthal izquierda) |
| 6 | SSS (Seno Sagital Superior) |

### Salida (Ground Truth, labels 0–9)
9 clases anatómicas vasculares más el fondo (0).

---

## Flujo del pipeline

```
Carpeta segments/          Carpeta segments_labellized_cleaned/
(segmentaciones nnUNet)    (GT anatómicas)
         │                          │
         └──────────┬───────────────┘
                    │
              find_pairs()
              (empareja por nombre de archivo)
                    │
              load_dataset()
              (con caché en features_cache.pkl)
                    │
     ┌──────────────▼──────────────┐
     │  extract_component_features │  ← por cada volumen
     │  (26 features por CC)       │
     └──────────────┬──────────────┘
                    │
              get_gt_labels()
              (voto mayoritario de GT por CC)
                    │
         Train/Val split (80/20)
                    │
     HistGradientBoostingClassifier
     (max_iter=500, max_depth=6)
                    │
         Evaluación en validación
         (classification_report + macro F1)
                    │
         Guardado → best_labelling_model.pkl
```

---

## Descripción detallada de cada función

### `vox_to_phys(vox_coords, affine)`
Convierte coordenadas en vóxeles a coordenadas físicas en mm aplicando la matriz afín del NIfTI. Permite que las features espaciales sean independientes de la resolución del volumen.

---

### `extract_component_features(seg_vol, affine)`

**Función central.** Detecta todas las componentes conexas en el volumen segmentado y extrae un vector de 26 features por componente.

#### Paso a paso:
1. Calcula el centroide físico del **SSS** (seno sagital superior, label 6). Si no existe, usa el centro geométrico del volumen.
2. Etiqueta las componentes conexas con `scipy.ndimage.label`.
3. Usa `ndimage.find_objects` para obtener bounding boxes de cada CC (eficiente: evita escanear el volumen completo por cada CC).
4. Por cada CC con ≥ 10 vóxeles:
   - Calcula centroide en vóxeles y lo convierte a mm.
   - Calcula histograma de labels nnUNet presentes en la CC (fracción de cada label 0–6).
   - Aplica **PCA** a las coordenadas de los vóxeles para obtener descriptores de forma (eigenvalores = elongación; eigenvector principal = orientación).
   - Calcula el tamaño del bounding box relativo al tamaño del volumen.

#### Vector de features (26 dimensiones):
| Índices | Feature | Descripción |
|---|---|---|
| 0–2 | `centroid_phys` | Posición absoluta en mm (x, y, z) |
| 3–5 | `centroid_rel` | Centroide − centroide del SSS → **clave para lateralidad** |
| 6–8 | `centroid_norm` | Centroide / tamaño imagen, rango [0, 1] |
| 9 | `log10_volume` | Logaritmo del número de vóxeles (escala el volumen) |
| 10–16 | `hist` | Fracción de cada label nnUNet (0–6) en la CC |
| 17–19 | `eigvals_n` | Eigenvalores de PCA normalizados por vol^(1/3) → forma |
| 20–22 | `\|principal\|` | Cosenos absolutos del eigenvector principal con ejes x/y/z → orientación |
| 23–25 | `bbox_fracs` | Tamaño bounding box / tamaño volumen → extensión relativa |

---

### `get_gt_labels(cc_vol, cc_ids, label_vol, slices)`
Asigna una etiqueta GT a cada CC por **voto mayoritario**: toma los vóxeles de la CC en el volumen GT y devuelve la etiqueta más frecuente (ignorando fondo = 0).

---

### `find_pairs(seg_dir, label_dir)`
Empareja archivos de segmentación con sus GT correspondientes por nombre numérico:
- Segmentación: `0001.nii.gz`
- GT: `0001_labeled.nii.gz`

---

### `_process_one_volume(args)` y `load_dataset(pairs, seg_dir, label_dir)`

- `_process_one_volume`: función de nivel superior (necesaria para ser serializable por `multiprocessing`) que carga un par seg/GT, extrae features y labels.
- `load_dataset`: gestiona la extracción paralela con un **sistema de caché en disco** (`features_cache.pkl`):
  - Si un volumen ya fue procesado, lo recupera del caché → evita recomputar en cada ejecución.
  - Los volúmenes nuevos se procesan en paralelo con `multiprocessing.Pool` (hasta 4 workers).

---

### `predict_volume(model, seg_vol, affine)`
Función de inferencia: dado un volumen segmentado y un modelo entrenado, devuelve un volumen del mismo tamaño donde cada componente conexa tiene asignada su etiqueta anatómica predicha.

---

## Entrenamiento del clasificador

```python
HistGradientBoostingClassifier(
    max_iter=500,        # hasta 500 árboles
    max_depth=6,         # profundidad máxima por árbol
    learning_rate=0.05,  # tasa de aprendizaje baja → mejor generalización
    min_samples_leaf=10, # evita sobreajuste en hojas pequeñas
    l2_regularization=0.1,
    random_state=42,
)
```

Se eligió `HistGradientBoosting` (implementación de scikit-learn de LightGBM) porque:
- Maneja bien features tabulares con ~73 volúmenes de entrenamiento.
- Es robusto a escala y no requiere normalización.
- Nativo en scikit-learn, sin dependencias externas.

---

## División train/val

- **Seed fija (42)** para reproducibilidad.
- **80% train / 20% validación** a nivel de volumen (no de CC), para evitar data leakage entre CCs del mismo paciente.

---

## Métricas de evaluación

- `classification_report`: precision, recall y F1 por clase anatómica.
- **Macro F1**: media del F1 por clase → equivalente aproximado al Dice medio por clase, la métrica estándar en segmentación.

---

## Archivos de entrada/salida

| Archivo | Descripción |
|---|---|
| `segments/` | Segmentaciones nnUNet (labels 0–6) |
| `segments_labellized_cleaned/` | Ground truth anatómico (labels 0–9) |
| `features_cache.pkl` | Caché de features extraídas (generado automáticamente) |
| `best_labelling_model.pkl` | Modelo entrenado (salida final) |

---

## Resumen en una frase

`labelling_model.py` entrena un clasificador de boosting sobre features espaciales y morfológicas de componentes conexas vasculares para asignar etiquetas anatómicas precisas (izquierda/derecha, tipo de vaso) a segmentaciones nnUNet, salvando el resultado como `best_labelling_model.pkl`.
