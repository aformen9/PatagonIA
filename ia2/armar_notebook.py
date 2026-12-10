"""Arma el notebook de Colab que corre todo el trabajo de punta a punta.

El notebook no duplica código: llama a los scripts numerados (que son los que
se testean) y entre celda y celda explica qué hace cada paso y por qué.
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
celdas = [
    md("""# PatagonIA · IA y Aprendizaje Automático II — Trabajo final
**Pronóstico mensual de focos de incendio en la Patagonia argentina con redes convolucionales y recurrentes**

Grupo 3 · Juan Cruz Chocobares, Agustín Formenti y Victoria Ortiz · UCA Rosario, 2026

Pregunta: a partir de los últimos 6 meses de focos (y clima) alrededor de una
zona, ¿qué probabilidad hay de que haya al menos un foco ahí el mes siguiente?

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `01_firms_a_grilla.py` | Focos FIRMS 2012-2026 → pila de mapas mensuales (179 × 180 × 140) |
| 1b | `01b_firms_api_colab.py` | Focos 2024-2026 por la API de FIRMS (pide la MAP_KEY) |
| 2 | `02_clima_power_colab.py`, `02d_clima_power_reciente_colab.py` + `02c_clima_a_grilla.py` | Clima mensual NASA POWER 2012-2026 y elevación → misma grilla |
| 2b | `02b_mascara_argentina.py` | Celdas argentinas (las que se predicen) |
| 3 | `03_baselines.py` | Persistencia, climatología y XGBoost |
| 4 | `04_redes.py` | CNN, LSTM y CNN + LSTM, con y sin clima, 3 semillas |
| 4b | `04b_espacial.py` | Evaluación en zonas no vistas (5 bloques espaciales) |
| 5 | `05_resultados.py` | Tablas y figuras |
| 6 | `06_exportar_app.py` | Modelo para la app (Keras y TFLite) + mapa de riesgo |

**Entorno de ejecución → Cambiar tipo de entorno → T4 GPU** antes de empezar.

**Modo rápido (por defecto):** `ENTRENAR = False` reconstruye los datos, corre
las líneas de base y muestra los resultados de las redes ya entrenadas, que
vienen guardadas en `salida/` (unos 10 minutos). Con `ENTRENAR = True` se
reentrenan las 21 redes y la evaluación espacial (varias horas en una T4)."""),
    code("""ENTRENAR = False   # True: reentrena todas las redes (varias horas)

# Código y datos: desde el repositorio o desde el zip subido a la sesión
import os
REPO = "https://github.com/aformen9/PatagonIA.git"
CARPETA = "PatagonIA/ia2"
if os.path.exists("/content/PatagonIA_IA2_final.zip"):
    !unzip -o -q /content/PatagonIA_IA2_final.zip -d /content
    %cd /content/patagonia_ia2
else:
    !git clone -q {REPO}
    %cd {CARPETA}
!pip -q install xgboost
import tensorflow as tf
print("GPU:", tf.config.list_physical_devices("GPU"))"""),
    md("""## 1. Focos → mapas mensuales
Grilla regular de 0,1° (~11 km): las convoluciones necesitan filas y columnas,
y los hexágonos H3 de IA 1 no lo son. Solo focos de tipo 0 (vegetación); las
celdas con volcanes o fuentes fijas se excluyen siempre, porque los datos de
tiempo casi real no traen el tipo. El flaring de Vaca Muerta se saca con el
mismo filtro geográfico de IA 1. 2012-2023 sale del archivo histórico; 2024 a
noviembre de 2026, de la API (`01b_firms_api_colab.py`, ya bajado en
`data/firms_2024_en_adelante.csv`)."""),
    code("""!unzip -o -q data/fire_archive_SV-C2_775078.zip -d data/
import importlib.util, matplotlib
spec = importlib.util.spec_from_file_location("paso1", "01_firms_a_grilla.py")
paso1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(paso1)
from pathlib import Path
paso1.RAW = Path("data/fire_archive_SV-C2_775078.csv")
paso1.RAW_NUEVO = Path("data/firms_2024_en_adelante.csv")
paso1.SALIDA = Path("salida/focos_mensuales.npz")
paso1.main()"""),
    md("""## 2. Clima y máscara
El clima se bajó con `02_clima_power_colab.py` y `02d_clima_power_reciente_colab.py`
(NASA POWER, sin cuenta) y está guardado crudo en `data/`. Acá se interpola a la grilla."""),
    code("""!unzip -o -q data/power_crudo.zip -d data/power
!unzip -o -q data/power_reciente.zip -d data/power
!python 02c_clima_a_grilla.py data/power
!python 02b_mascara_argentina.py"""),
    md("""## 3. Líneas de base
Partición **temporal**: se entrena con 2012-2021, se elige el umbral en
2022-2023 y se mide una sola vez en enero de 2024 a noviembre de 2026 (el uso real: pronosticar años
que el modelo no vio). Métrica principal: **PR-AUC**, porque solo ~0,7 % de
las celdas-mes tiene focos y la ROC-AUC se ve optimista con tantos negativos."""),
    code("""!CLIMA=0 python 03_baselines.py
!CLIMA=1 python 03_baselines.py
!CLIMA=anom python 03_baselines.py"""),
    md("""## 4. Redes
Cada muestra: los últimos 6 meses de un recuadro de 15 × 15 celdas centrado en
la celda a predecir (forma `(6, 15, 15, canales)`). Variantes, cambiando una
sola cosa por vez:

* **CNN + LSTM** (arquitectura propuesta): la misma CNN mira cada mes
  (`TimeDistributed`) y una LSTM recorre los 6 meses.
* **CNN**: solo el último mes. ¿Aporta la historia? *Resultó la mejor: es la
  que usa la app.*
* **LSTM**: sin convolución (valor de la celda + promedio del recuadro). ¿Aporta
  la forma espacial?
* Con clima crudo, con clima como anomalía y sin clima.

3 semillas por configuración (42, 7, 2026)."""),
    code("""# Arquitecturas (sin clima: 3 canales = focos, tierra, climatología)
import importlib.util
spec = importlib.util.spec_from_file_location("redes", "04_redes.py")
redes = importlib.util.module_from_spec(spec); spec.loader.exec_module(redes)
for nombre in ("cnn", "cnn_lstm"):
    redes.construir(nombre, 3).summary()"""),
    code("""if ENTRENAR:
    for s in (42, 7, 2026):
        for modelo, clima in [("cnn_lstm", "0"), ("cnn_lstm", "anom"), ("cnn", "0"),
                              ("cnn", "anom"), ("lstm", "0"), ("lstm", "anom"),
                              ("cnn_lstm", "crudo")]:
            !SEMILLA={s} CLIMA={clima} python 04_redes.py {modelo}
else:
    print("Se usan las redes ya entrenadas de salida/ (ENTRENAR = False)")"""),
    md("""### 4b. ¿Funciona en zonas que no vio?
Bloques de 2° × 2° repartidos en 5 grupos: se entrena con 2012-2021 de 4
grupos y se mide en 2024-2026 del grupo restante. Compara climatología,
XGBoost, CNN y CNN + LSTM con las mismas particiones."""),
    code("""if ENTRENAR:
    !rm -f salida/espacial.json
    !python 04b_espacial.py
import json, pandas as pd
esp = pd.DataFrame(json.load(open("salida/espacial.json")))
display(esp)"""),
    md("## 5. Resultados"),
    code("""!python 05_resultados.py
from IPython.display import Image, Markdown, display
display(Markdown(open("salida/tabla_test.md").read()))
for f in ["curvas_pr", "pr_auc_por_mes", "calibracion", "mapa_mes_test"]:
    display(Image(f"salida/figuras/{f}.png"))"""),
    md("""## 6. Exportar para la app
Verifica que el modelo guardado reproduce las predicciones de test, genera el
mapa de riesgo del mes siguiente al último dato y lo exporta a TFLite."""),
    code("""!python 06_exportar_app.py cnn_solo_fuego_s42   # la CNN elegida en validación
!python salida_figura_pronostico.py
display(Image("salida/figuras/pronostico_vigente.png"))
!python -m pytest -q tests"""),
]
nb = nbf.v4.new_notebook(cells=celdas, metadata={
    "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "PatagonIA_IA2_final.ipynb")
print("Notebook armado")
