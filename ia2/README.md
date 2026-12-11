# PatagonIA · IA y Aprendizaje Automático II — Trabajo final

**Pronóstico mensual de focos de incendio en la Patagonia argentina con redes convolucionales y recurrentes**
Grupo 3 · Juan Cruz Chocobares, Agustín Formenti y Victoria Ortiz · UCA Rosario, 2026

Continuación de PatagonIA (IA 1). Datos: enero de 2012 a noviembre de 2026;
entrenamiento 2012-2021, validación 2022-2023, test 2024-2026. Pregunta: a partir de los últimos 6 meses de
focos (y clima) alrededor de una zona, ¿qué probabilidad hay de que haya al
menos un foco ahí el mes siguiente?

> **Dónde vive cada cosa.** Este trabajo forma parte del repo de PatagonIA
> junto con Minería (`knime/`) e IA 1 (`notebooks/` + `app/`). La app pública
> ([patagonia-ia.streamlit.app](https://patagonia-ia.streamlit.app), archivo
> principal `ia2/app/app.py`), el bot de Telegram y la actualización mensual
> del riesgo corren desde este repo, con los workflows
> `.github/workflows/ia2-alertas.yml` e `ia2-riesgo-mensual.yml` de la raíz.
> Los de `ia2/.github/workflows/` son la versión para un repo propio y acá no
> se ejecutan.

## Cómo correrlo

En Colab (recomendado, con GPU T4): abrir `PatagonIA_IA2_final.ipynb` y
ejecutar todo. Localmente:

```bash
pip install tensorflow scikit-learn xgboost xarray scipy matplotlib pandas
unzip data/fire_archive_SV-C2_775078.zip -d data/
python 01_firms_a_grilla.py          # 2012-2023 (archivo) + 2024-2026 (data/firms_2024_en_adelante.csv); ajustar RAW/SALIDA
unzip data/power_crudo.zip -d data/power && unzip data/power_reciente.zip -d data/power
python 02c_clima_a_grilla.py data/power
python 02b_mascara_argentina.py
CLIMA=0 python 03_baselines.py       # también CLIMA=1 y CLIMA=anom
SEMILLA=42 CLIMA=0 python 04_redes.py cnn_lstm   # cnn, lstm; CLIMA=0|crudo|anom
python 04b_espacial.py
python 05_resultados.py
python 06_exportar_app.py cnn_lstm_solo_fuego_s42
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
| `06_exportar_app.py` | Mapa de riesgo y modelo TFLite para la app |
| `app/` | App Streamlit, alertas por Telegram, actualización mensual |
| `.github/workflows/alertas.yml` | Corre las alertas cada hora |
| `tests/` | Tests de particiones, fuga y alertas |
| `informe/` | Informe en LaTeX |

## App y alertas

1. Pedir una clave gratuita de FIRMS (https://firms.modaps.eosdis.nasa.gov/api/map_key/).
2. Crear un bot de Telegram con @BotFather y obtener el token y el chat id.
3. Cargar `FIRMS_MAP_KEY`, `TELEGRAM_TOKEN` y `TELEGRAM_CHAT_ID` como *secrets*
   del repositorio (Settings → Secrets and variables → Actions).
4. `streamlit run app/app.py` para el mapa (o desplegarlo en Streamlit Cloud).

Trabajo académico: no reemplaza al Servicio Nacional de Manejo del Fuego.
