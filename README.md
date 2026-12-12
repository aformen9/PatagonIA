# PatagonIA

> Análisis y clasificación de riesgo de incendio en la Patagonia argentina
> a partir de datos satelitales y ambientales públicos.

**Licenciatura en Ciencia de Datos · UCA Rosario · 2026**
Materia A: *Minería de Datos y Big Data* · Materia B: *IA y Aprendizaje Automático I* · Materia C: *IA y Aprendizaje Automático II*

🔗 **Aplicación desplegada (IA 1):** https://patagonia.streamlit.app/  
🔥 **Aplicación desplegada (IA 2, pronóstico mensual y alertas):** https://patagon-ia.streamlit.app/

---

## Descripción general

PatagonIA construye un dataset geoespacial sobre una grilla hexagonal H3 (resolución 5, ~253 km² por celda) sobre la Patagonia argentina, integrando fuentes de datos públicas y gratuitas.

Ese dataset es el punto de partida compartido para **tres trabajos académicos con enfoques distintos**:

| | Minería de Datos y Big Data | IA y Aprendizaje Automático I | IA y Aprendizaje Automático II |
|---|---|---|---|
| **Pregunta** | ¿Qué perfiles ambientales caracterizan zonas con focos? | ¿Se puede clasificar el riesgo de un hexágono con variables ambientales? | ¿Habrá al menos un foco en cada zona de ~11 km el mes que viene? |
| **Enfoque** | No supervisado — descubrimiento de patrones | Supervisado + no supervisado | Supervisado espacio-temporal (pronóstico) |
| **Técnicas** | K-Means + Apriori (KNIME) | RF, XGBoost, K-Means (sklearn + xgboost) | CNN, LSTM, CNN + LSTM (Keras) vs. persistencia, climatología y XGBoost |
| **Rol del dataset** | Entra como caja negra ya construida | Se reconstruye desde la fuente y se modela | Se rearma como cubo mensual 2012-2026 sobre grilla regular de 0,1° |
| **Entregable** | `.knwf` + paper académico PDF | Notebooks + app Streamlit + paper IEEE | Scripts + notebook + informe + app con alertas por Telegram |
| **Carpeta** | `knime/` (informe en `knime/informe_mdbd/`) | `notebooks/` + `app/` | `ia2/` |

> **Nota sobre la relación entre ambos trabajos.** La reconstrucción del dataset realizada para la materia de IA reveló dos problemas en la fuente original (ver *Hallazgos de ingeniería de datos*) que **invierten la conclusión de dominio** obtenida en el trabajo de Minería. No se trata de un error metodológico de aquel trabajo, sino de incompletitud de la descarga original de datos. Ambos trabajos se conservan en el repositorio, y la discrepancia está documentada y cuantificada en el paper de IA.

---

## Fuentes de datos

| Fuente | Contenido | Acceso |
|--------|-----------|--------|
| [NASA FIRMS VIIRS](https://firms.modaps.eosdis.nasa.gov/) | Focos de calor históricos 2012–2023 (375 m) | API key gratuita |
| [NASA POWER](https://power.larc.nasa.gov/) | Normales climáticas (temp, precip, viento, humedad) | API REST sin cuenta |
| [OpenTopoData / SRTM](https://www.opentopodata.org/) | Elevación del terreno | API REST |
| [ESA WorldCover 2021](https://esa-worldcover.org/) | Cobertura vegetal dominante | GeoTIFF descarga directa |
| [IGN Argentina](https://datos.gob.ar/dataset/ign) | Rutas y asentamientos | Shapefile descarga directa |

**IA 2** usa además: FIRMS VIIRS **2024-2026** por API (archivo estándar hasta agosto de 2026 y tiempo casi real después), NASA POWER **mensual** 2012-2026 y ETOPO1 (para las variantes con clima y elevación), y [Natural Earth](https://www.naturalearthdata.com/) para la máscara de Argentina y los límites provinciales.

---

## Hallazgos de ingeniería de datos

Al reconstruir el dataset desde la fuente original aparecieron dos problemas que condicionaron todo el trabajo posterior:

1. **Contaminación por *flaring*.** El 56,7 % de las detecciones correspondían a antorchas de gas de la cuenca de Vaca Muerta, no a incendios: 561 hexágonos con actividad persistente los doce años, ~78–80 % nocturna y confianza del sensor inferior al 1,5 %. Se excluyeron mediante filtro geográfico explícito (`lat > -39.5 & lon > -70`), tras verificar que un filtro por firma espectral no discriminaba la población (16,69 % vs. 16,57 % de positivos).

2. **Omisión del 28 % del dataset.** La descarga original de FIRMS (ID 767267) contenía 1.980 hexágonos; al re-descargar el archivo completo (ID 775078) aparecieron 2.542. Los 562 faltantes correspondían sistemáticamente al corredor andino húmedo —precipitación 1.038 mm vs. 430 mm, humedad 83 % vs. 62 %—, que es justamente la zona de mayor actividad acumulada.

**Consecuencia:** el perfil de mayor riesgo no es cálido/seco/bajo sino húmedo/boscoso/remoto. Bajo agregación decenal domina la disponibilidad de combustible, no la meteorología puntual: la estepa se prende con facilidad pero cada evento es pequeño; el bosque andino arde con más dificultad pero genera eventos extensos y persistentes.

---

## Resultados (IA y Aprendizaje Automático I)

Dataset final: **1.981 hexágonos H3**, 8 predictoras ambientales, sin variables derivadas del fuego.

| Tarea | Modelo seleccionado | Métrica |
|---|---|---|
| Regresión (`n_focos`) | RandomForest sobre `log1p` | MAE = 59,4 ± 5,6 (CV 5-fold) |
| Clasificación (`riesgo_alto`) | XGBoost | F1 = 0,60 ± 0,07 · AUC-PR = 0,65 |
| Clustering | K-Means (k=3) | Cluster andino: 24,2 % riesgo vs. 6,5 % estepa |

**Umbral de decisión en producción:** 0,386 (recall 0,72 · precisión 0,46), elegido por criterio de dominio —un falso negativo cuesta más que un falso positivo— y no por maximización de F1.

El patrón contraintuitivo se confirma por **tres métodos independientes**: correlación de Pearson, clustering no supervisado (que nunca ve el target) y clasificación supervisada.

---

## Resultados (IA y Aprendizaje Automático II)

IA 2 pasa de describir **dónde** hay actividad a pronosticar **dónde y cuándo**: para cada zona de 0,1° (~11 km) y cada mes, la probabilidad de que haya al menos un foco el mes siguiente. Cubo de **8.057 zonas × 179 meses** (2012-01 a 2026-11); entrenamiento 2012-2021, validación 2022-2023 y **test 2024-2026**, que el modelo nunca vio. Solo el 0,53 % de las zonas-mes del test tiene fuego, así que se evalúa con PR-AUC (el azar da ≈ 0,005).

| Modelo | Entrada | PR-AUC test |
|---|---|---|
| Persistencia | ¿hubo foco el mes anterior? | 0,060 |
| Climatología | frecuencia histórica del mes | 0,098 |
| XGBoost | atributos tabulares del vecindario | 0,149 |
| LSTM | secuencia de 6 meses de la celda | 0,140 |
| CNN + LSTM | secuencia de 6 parches 15 × 15 | 0,145 |
| **CNN** | **parche 15 × 15 del último mes** | **0,154** |

Redes: ensamble de 3 semillas (42, 7, 2026). Con el umbral elegido en validación (recall 0,70), la CNN anticipa 7 de cada 10 zonas con fuego del test.

- **Contra la climatología gana con certeza; contra el XGBoost empata.** Con un *bootstrap* de los 35 meses de test, el intervalo del 95 % de la diferencia CNN − climatología es [+0,042; +0,071] y el de CNN − XGBoost, [−0,008; +0,019], que incluye el cero.
- **Validación espacial:** el mapa se divide en bloques de 2° × 2° repartidos en 5 grupos, se entrena sin un grupo y se mide en él, cinco veces. La CNN le gana a la climatología en los 5 grupos y al XGBoost en 4.
- **Qué mira la red:** al borrarle partes de la entrada, lo que más usa es la historia de fuego del lugar; después, el foco del último mes en la celda y, con menos peso, la vecindad, que es lo que aporta la convolución.
- **Lo que no mejoró:** agregar clima (NASA POWER) o memoria temporal (LSTM).

**En producción:** la CNN genera el mapa de riesgo del mes (se recalcula solo el día 3 de cada mes con GitHub Actions) y un bot de Telegram cruza cada hora los focos nuevos de FIRMS con ese mapa: 🔴 alarma si el foco cae en zona de riesgo alto, 🟠 aviso si no. Antes de cada pronóstico, el anterior se compara con los focos que efectivamente hubo (**seguimiento mensual**): en los 35 meses de test la red le gana a la climatología en todos. Tests automáticos, versiones fijadas, imagen de Docker y ficha del modelo (`ia2/MODEL_CARD.md`). La app, el bot y la actualización corren desde este repo: los workflows están en `.github/workflows/ia2-*.yml` y trabajan sobre la carpeta `ia2/`.

**La app** (`ia2/app/app.py`) se recorre como una presentación de 14 páginas de pantalla completa con un índice lateral: pronóstico del mes, mapa de riesgo, tu localidad (con el porqué del riesgo de cada zona), estacionalidad, la serie 2012-2026, provincias, lo que mira la red, máquina del tiempo (pronóstico contra realidad en 2024-2026), alertas en vivo, qué hacer con el pronóstico, el hilo de las tres materias, cómo funciona, seguimiento mensual y límites. Las palabras subrayadas con puntos abren una explicación a fondo.

---

## Estructura del repositorio

```
PatagonIA/
├── notebooks/                        ← construcción del dataset + TPs de IA
│   ├── 01_firms_a_h3.py              ← focos VIIRS 2012-2023 → agregación H3 res 5
│   ├── 02_elevacion_clima.py         ← elevación + clima NASA POWER
│   ├── 03_vegetacion_esa.py          ← cobertura vegetal ESA WorldCover 2021
│   ├── 04_distancias_ign.py          ← distancias a asentamientos y rutas (IGN)
│   ├── 05_join_final.py              ← integración del dataset final
│   ├── 06_eda_tp1.ipynb              ← TP1: análisis exploratorio
│   ├── 07_regresion_tp2.ipynb        ← TP2: modelos de regresión
│   ├── 08_clasificacion_tp3.ipynb    ← TP3: clasificación + clustering
│   └── 09_*.ipynb                    ← TP4: entrenamiento final y serialización
│
├── knime/                            ← Minería de Datos y Big Data
│   ├── PatagonIA_Mineria.knwf        ← workflow K-Means + Apriori
│   ├── results_knime/                ← figuras del workflow
│   └── informe_mdbd/                 ← artículo académico (PDF)
│
├── app/                              ← TP4: app Streamlit
│   ├── app.py
│   └── models/                       ← Pipeline serializado (.joblib)
│
├── ia2/                              ← IA y Aprendizaje Automático II (trabajo final)
│   ├── 01_…07_*.py                   ← pipeline: FIRMS → grilla, clima, baselines, redes, resultados,
│   │                                    incertidumbre (05b), exportación y oclusión
│   ├── patagonia.py                  ← cubo de datos, recortes, splits y métricas
│   ├── PatagonIA_IA2_final.ipynb     ← notebook para Colab (corre todo, con salidas)
│   ├── app/                          ← app Streamlit, bot de alertas, actualización y seguimiento mensual
│   ├── salida/                       ← modelos entrenados, predicciones y métricas
│   ├── informe/                      ← informe en LaTeX y PDF
│   ├── tests/                        ← pytest (corren en GitHub Actions)
│   ├── Dockerfile                    ← imagen de la app
│   └── MODEL_CARD.md                 ← ficha del modelo
│
├── data/
│   ├── raw/                          ← datos crudos por fuente (no versionados)
│   ├── processed/                    ← patagonia_dataset.csv (entregable compartido)
│   └── static/                       ← grilla H3, variables estáticas
│
├── src/                              ← funciones reutilizables
│   ├── data.py                       ← carga y preprocesamiento
│   ├── viz.py                        ← visualización
│   └── modelos.py                    ← definición y evaluación de modelos
│
├── requirements.txt
├── .gitignore
└── README.md
```

El pipeline de construcción del dataset (`notebooks/01` a `05`) es neutral — no pertenece a ninguna materia en particular.

---

## Instalación

```bash
git clone https://github.com/aformen9/PatagonIA.git
cd PatagonIA
pip install -r requirements.txt
```

### Credenciales necesarias

**NASA Earthdata** (FIRMS) — crear cuenta en https://urs.earthdata.nasa.gov
Guardar en `~/.netrc`:
```
machine urs.earthdata.nasa.gov login TU_USUARIO password TU_PASSWORD
```

El resto de las fuentes no requieren cuenta.

---

## Ejecución

**Reconstruir el dataset desde las fuentes:**
```bash
# Ejecutar en orden — cada script depende del anterior
python notebooks/01_firms_a_h3.py
python notebooks/02_elevacion_clima.py
python notebooks/03_vegetacion_esa.py
python notebooks/04_distancias_ign.py
python notebooks/05_join_final.py
```
Output: `data/processed/patagonia_dataset.csv`

**Reproducir el análisis de IA:** abrir los notebooks `06` a `09` en orden.

**Ejecutar la aplicación localmente:**
```bash
streamlit run app/app.py
```

**IA 2:** abrir `ia2/PatagonIA_IA2_final.ipynb` en Google Colab (con `ENTRENAR = False` usa las redes ya entrenadas y corre en ~10 min), o localmente:
```bash
cd ia2
pip install -r requirements.txt   # Python 3.12 o 3.13
streamlit run app/app.py         # app de pronóstico y alertas
streamlit run app/demo_focos.py   # misma app con focos simulados
python -m pytest -q tests
docker build -t patagonia-ia2 . && docker run --rm -p 8501:8501 patagonia-ia2   # app en Docker
```
Detalle completo en [`ia2/README.md`](ia2/README.md).

---

## Variables del modelo

Ocho predictoras ambientales, todas previas al fenómeno:

| Variable | Descripción | Fuente |
|---|---|---|
| `elevacion` | Elevación media del hexágono (m) | OpenTopoData |
| `temp_media` | Temperatura media anual (°C) | NASA POWER |
| `precip_anual` | Precipitación anual (mm) | NASA POWER |
| `viento_medio` | Velocidad media del viento (m/s) | NASA POWER |
| `humedad_relativa` | Humedad relativa media (%) | NASA POWER |
| `dist_asentamiento_km` | Distancia al asentamiento más cercano | IGN |
| `dist_ruta_km` | Distancia a la ruta más cercana | IGN |
| `cobertura_veg` | Cobertura vegetal dominante (categórica) | ESA WorldCover |

**Excluidas por *data leakage*:** `brillo_*`, `frp_*`, `pct_noche`, `pct_verano`, `pct_conf_alta`, `n_anios_activo`, `mes_pico` — todas derivan de las mismas detecciones VIIRS que definen el target. Incluirlas produciría métricas artificialmente altas sin capacidad predictiva real.

---

## Decisiones metodológicas

| Decisión | Elegido | Descartado | Por qué |
|---|---|---|---|
| Grilla espacial | H3 resolución 5 (~253 km²) | Grilla cuadrada lat/lon | Vecindades equidistantes; una grilla lat/lon se deforma con la latitud |
| Exclusión de *flaring* | Filtro geográfico | Filtro por firma espectral | El espectral no discriminaba la población (16,69 % vs. 16,57 %) |
| Target de clasificación | `n_focos > 150` | Percentil arbitrario | Coincide con el límite superior IQR (119,5); deja 13,68 % de positivos |
| Transformación del target | `log1p(n_focos)` | Eliminar outliers | Reduce asimetría de 5,81 a 0,74 preservando los eventos extremos reales |
| Criterio de selección (regresión) | MAE | RMSE | La varianza del RMSE entre particiones (~38) supera la diferencia entre modelos (~6) |
| Métrica de optimización (clasificación) | AUC-PR | Accuracy | Con 13,68 % de prevalencia, el Dummy alcanza 86,3 % de accuracy sin detectar un solo positivo |
| Balanceo de clases | `scale_pos_weight ≈ 6,3` | Submuestreo | Derivado del cociente negativos/positivos (1.710 / 271) |
| Selección de *k* | k = 3 | Solo método del codo | Convergencia de codo, silueta e índice de Davies-Bouldin |
| Serialización | Pipeline completo | Solo el modelo | Evita *training-serving skew* entre entrenamiento e inferencia |

**Decisiones de IA 2**

| Decisión | Elegido | Descartado | Por qué |
|---|---|---|---|
| Grilla espacial | Regular de 0,1° (~11 km) | H3 de IA 1 | La convolución necesita una grilla regular (un tensor); además da más resolución |
| Target | Al menos un foco en la zona el mes siguiente | Cantidad de focos | Un solo incendio genera cientos de detecciones; importa si hay fuego, no cuántos píxeles |
| Partición | Temporal por años (2012-21 / 22-23 / 24-26) + bloques espaciales | Aleatoria | Una partición aleatoria filtra el futuro y zonas vecinas al entrenamiento |
| Desbalance (0,5 % positivos) | Submuestreo de negativos (8 % por época) + corrección de probabilidades | Pesos de clase | Entrena más rápido y la corrección devuelve probabilidades calibradas |
| Métrica | PR-AUC + recall en umbral de validación | Accuracy / ROC-AUC | Con 0,5 % de positivos el accuracy no informa y el ROC-AUC queda inflado |
| *Flaring* y fuentes fijas | Mismo filtro geográfico de IA 1 + celdas con ≥ 3 detecciones de tipo 1/2 | Usar el campo `type` | Los datos en tiempo casi real no traen `type` |
| Modelo en producción | CNN (elegida en validación) | CNN + LSTM | La recurrencia no mejoró y la CNN es más simple, rápida y fácil de exportar (TFLite 117 KB) |

---

## Limitaciones conocidas

- **Variables estáticas.** El modelo usa promedios de doce años, sin meteorología del día: estima propensión estructural, no riesgo actual.
- **Filtro de *flaring* geográfico.** Un filtro rectangular no distingue una antorcha de gas de un incendio forestal genuino dentro de esa zona. Se declara como área de cobertura no confiable.
- **Precisión del 46 %** en el umbral operativo: más de la mitad de las alertas de riesgo alto serían falsas si se usaran como disparador automático. La herramienta es de **priorización territorial con supervisión humana**, no de alerta automática.
- **Sin extrapolación garantizada.** El dataset solo contiene hexágonos con actividad previa. La aplicación valida las combinaciones de entrada mediante distancia de Mahalanobis respecto de la envolvente de entrenamiento, pero eso mitiga el riesgo, no lo elimina.
- **No escala directamente a otras regiones.** El umbral de 150 focos y el filtro de *flaring* están calibrados al régimen de fuego patagónico.

**De IA 2:**

- **Detecciones, no incendios confirmados.** Las etiquetas incluyen quemas agrícolas y se pierden focos bajo nubes o humo. No hay un registro público de incendios confirmados con coordenadas desde 2012.
- **Cambio de fuente en 2026.** Desde fines de agosto los focos salen de datos en tiempo casi real (S-NPP y, desde noviembre, NOAA-20), que pueden contar menos que el archivo definitivo; hay un hueco del 28 al 31 de agosto. El seguimiento mensual mide si el rendimiento cambia.
- **Batch, no tiempo real.** El pronóstico es mensual; las alertas consultan cada hora, pero el VIIRS pasa pocas veces por día y FIRMS publica dentro de las 3 horas.
- **Solo la Argentina.** Los focos de Chile entran como contexto, pero esas celdas no se predicen.
- **Horizonte mensual.** Sirve para priorizar dónde mirar en el mes, no para avisar el riesgo de un día puntual.
- **Precisión baja en el umbral operativo**, por la rareza del fenómeno: es una herramienta de **apoyo con supervisión humana** y no reemplaza al Servicio Nacional de Manejo del Fuego.

---

## Stack

Python 3.11 · pandas · numpy · scikit-learn · xgboost · matplotlib · seaborn · h3 · streamlit · joblib · KNIME (Minería)

IA 2: Python 3.12 · TensorFlow / Keras · TensorFlow Lite · pydeck · Altair · pytest · GitHub Actions · Docker · API de Telegram · Google Colab

---

## Autores

| Nombre | Participación |
|--------|---------------|
| Juan Cruz Chocobares | IA y AA I · Minería de Datos · IA y AA II |
| Agustín Formenti | IA y AA I · Minería de Datos · IA y AA II |
| Andrés Morenico | IA y AA I· Minería de Datos |
| Lorenzo Mendes | Minería de Datos |
| Victoria Ortiz | IA y AA II |

Facultad de Química e Ingeniería, Pontificia Universidad Católica Argentina (UCA), Rosario.

---
