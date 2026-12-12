# PatagonIA · IA y Aprendizaje Automático II — Trabajo final

**Pronóstico mensual de focos de incendio en la Patagonia argentina con redes convolucionales y recurrentes**
Grupo 3 · Juan Cruz Chocobares, Agustín Formenti y Victoria Ortiz · UCA Rosario, 2026

| | |
|---|---|
| 📄 Informe | [`informe/informe_final_IA2_G3.pdf`](informe/informe_final_IA2_G3.pdf) |
| 📓 Notebook (ejecutado) | [`PatagonIA_IA2_final.ipynb`](PatagonIA_IA2_final.ipynb) · [abrir en Colab](https://colab.research.google.com/github/aformen9/PatagonIA/blob/main/ia2/PatagonIA_IA2_final.ipynb) |
| 🔥 App | [patagon-ia.streamlit.app](https://patagon-ia.streamlit.app/) |
| 🧾 Ficha del modelo | [`MODEL_CARD.md`](MODEL_CARD.md) |
| ✅ Tests | ![tests](https://github.com/aformen9/PatagonIA/actions/workflows/ia2-tests.yml/badge.svg) |

Continuación de PatagonIA (IA 1). Pregunta: a partir de los últimos 6 meses de
focos (y clima) alrededor de una zona, ¿qué probabilidad hay de que haya al
menos un foco ahí el mes siguiente? Datos: focos VIIRS de NASA FIRMS y clima
de NASA POWER, enero de 2012 a noviembre de 2026, en una grilla de 0,1°.
Partición temporal: entrenamiento 2012-2021, validación 2022-2023, test
enero de 2024 a noviembre de 2026.

## Resultados en una línea

En test, la CNN que mira el último mes alcanza una PR-AUC de 0,154 (el azar
vale 0,0053): le gana con certeza a la climatología de cada celda (0,098),
empata con un XGBoost (0,149; el IC 95 % de la diferencia por *bootstrap* de
meses incluye el cero) y supera a la CNN + LSTM, porque la recurrencia no
aporta. Agregar clima no mejora el pronóstico de años nuevos. Detalle y
discusión en el informe.

## Dónde vive cada cosa

Este trabajo forma parte del repo de PatagonIA junto con Minería (`knime/`) e
IA 1 (`notebooks/` + `app/`). La app (archivo principal `ia2/app/app.py`), el
bot de Telegram y la actualización mensual del riesgo corren desde este repo
con los workflows de la raíz:

| Workflow | Qué hace | Cuándo |
|---|---|---|
| `.github/workflows/ia2-alertas.yml` | Busca focos nuevos en FIRMS y manda alarmas por Telegram | Cada hora, y un resumen diario |
| `.github/workflows/ia2-riesgo-mensual.yml` | Compara el pronóstico anterior con lo observado (seguimiento), baja los focos del mes, pronostica el mes en curso y actualiza el mapa | El día 3 de cada mes |
| `.github/workflows/ia2-tests.yml` | Corre los tests | Con cada cambio en `ia2/` |
| `.github/workflows/ia2-docker.yml` | Construye la imagen de Docker y comprueba que la app levanta | Con cada cambio en la app o el Dockerfile |

## Cómo correrlo

En Colab (recomendado): abrir el notebook y ejecutar todo. Con
`ENTRENAR = False` usa las redes ya entrenadas de `salida/` y no necesita GPU;
con `True` reentrena todo (varias horas con GPU T4).

Localmente (Python 3.12 o 3.13):

```bash
pip install -r requirements.txt
python 01_firms_a_grilla.py          # ajustar RAW, RAW_NUEVO y SALIDA al principio del script (el notebook ya lo hace)
python 02c_clima_a_grilla.py data/power
python 02b_mascara_argentina.py
CLIMA=0 python 03_baselines.py       # también CLIMA=1 y CLIMA=anom
SEMILLA=42 CLIMA=0 python 04_redes.py cnn   # cnn, cnn_lstm, lstm; CLIMA=0|crudo|anom; semillas 42, 7, 2026
python 04b_espacial.py
python 05_resultados.py
python 05b_incertidumbre.py
python 06_exportar_app.py cnn_solo_fuego_s42   # la CNN elegida en validación
python 07_oclusion.py                # qué mira la red
python app/monitoreo.py              # seguimiento: arranca la serie con los meses de test
python informe/completar.py          # vuelca los números de salida/ en el informe
pytest -q tests
```

## Estructura

| Archivo | Qué hace |
|---|---|
| `01_firms_a_grilla.py` | Focos FIRMS 2012-2026 → (179, 180, 140): solo vegetación, sin flaring ni fuentes fijas |
| `01b_firms_api_colab.py` | Descarga (en Colab, con MAP_KEY) los focos de 2024 a hoy |
| `02_clima_power_colab.py` | Descarga (en Colab) clima mensual NASA POWER 2012-2023 y elevación ETOPO1 |
| `02d_clima_power_reciente_colab.py` | Descarga (en Colab) clima 2024-2026 |
| `02c_clima_a_grilla.py` | Interpola el clima a la grilla de 0,1° |
| `02b_mascara_argentina.py` | Celdas argentinas (Natural Earth) |
| `patagonia.py` | Cubo, particiones, recorte de parches, climatología, métricas |
| `03_baselines.py` | Persistencia, climatología, XGBoost |
| `04_redes.py` | CNN, LSTM, CNN + LSTM (TimeDistributed) |
| `04b_espacial.py` | Evaluación en bloques espaciales no vistos |
| `05_resultados.py` | Tablas y figuras |
| `05b_incertidumbre.py` | IC por *bootstrap* de meses, Brier skill score, XGBoost recalibrado y recall en el top-k % |
| `06_exportar_app.py` | Verifica el modelo guardado, lo convierte a TFLite y genera el mapa de riesgo |
| `07_oclusion.py` | Qué mira la CNN: PR-AUC al borrarle partes de la entrada y mapas de oclusión |
| `app/` | App Streamlit, alertas por Telegram, actualización mensual, "por qué" de cada zona, seguimiento (`monitoreo.py`) |
| `tests/` | Tests de particiones, fuga, alertas, explicación y seguimiento (`pip install -r requirements-tests.txt`) |
| `Dockerfile`, `requirements-app.txt` | Imagen de la app con versiones fijas |
| `informe/` | Informe en LaTeX: `plantilla.tex` + `completar.py` → `informe_final_IA2_G3.tex` (ningún número se tipea a mano) |

## Docker

La app también corre en un contenedor, sin instalar Python ni dependencias:

```bash
cd ia2
docker build -t patagonia-ia2 .
docker run --rm -p 8501:8501 patagonia-ia2
# abrir http://localhost:8501
```

La imagen (`Dockerfile`, `requirements-app.txt`) trae solo la app y los archivos
que muestra: no incluye TensorFlow ni los datos crudos. El pronóstico se
recalcula en GitHub Actions; para ver el mapa nuevo hay que reconstruir la imagen.

## App y alertas

1. Pedir una clave gratuita de FIRMS (https://firms.modaps.eosdis.nasa.gov/api/map_key/).
2. Crear un bot de Telegram con @BotFather y obtener el token y el chat id.
3. Cargar `FIRMS_MAP_KEY`, `TELEGRAM_TOKEN` y `TELEGRAM_CHAT_ID` como *secrets*
   del repositorio (Settings → Secrets and variables → Actions).
4. `streamlit run app/app.py` para el mapa (o desplegarlo en Streamlit Cloud).

Trabajo académico: no reemplaza al Servicio Nacional de Manejo del Fuego.
