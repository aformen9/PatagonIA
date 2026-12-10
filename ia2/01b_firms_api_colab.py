"""PatagonIA · IA 2 — Paso 1b (en Colab): focos FIRMS de 2024 a hoy por la API.

El archivo histórico (775078) llega a 2023. Para los meses siguientes se usa la
API por área de FIRMS, que entrega como máximo 5 días por pedido:
  * VIIRS_SNPP_SP (estándar, trae la columna `type`) hasta la última fecha
    publicada, que FIRMS informa en /api/data_availability;
  * VIIRS_SNPP_NRT (tiempo casi real, sin `type`) para lo más reciente.

Necesita la MAP_KEY gratuita de FIRMS. Se pide con getpass: la escribe la
persona en la celda y no queda guardada en el notebook.

Salida: firms_2024_en_adelante.csv (se descarga) para 01_firms_a_grilla.py.
"""
import io
import os
import time
from datetime import date, timedelta
from getpass import getpass

import pandas as pd
import requests

INICIO = date(2024, 1, 1)
FIN = date(2026, 11, 30)          # último mes completo
CAJA = "-76,-56,-62,-38"          # oeste, sur, este, norte
URL = "https://firms.modaps.eosdis.nasa.gov/api"

# Se guarda solo en la memoria de esta sesión de Colab, para no pedirla de nuevo
# si hay que volver a correr la celda.
clave = os.environ.get("FIRMS_MAP_KEY") or getpass("MAP_KEY de FIRMS: ").strip()
os.environ["FIRMS_MAP_KEY"] = clave
DIAS_MAX = 5                      # máximo que acepta la API por pedido

disp = pd.read_csv(f"{URL}/data_availability/csv/{clave}/ALL")
sp = disp[disp["data_id"] == "VIIRS_SNPP_SP"].iloc[0]
ultimo_sp = date.fromisoformat(str(sp["max_date"]))
print(f"VIIRS_SNPP_SP publicado hasta {ultimo_sp}; después se usa NRT")

partes, d = [], INICIO
while d <= FIN:
    dias = min(DIAS_MAX, (FIN - d).days + 1)
    fuente = "VIIRS_SNPP_SP" if d + timedelta(days=dias - 1) <= ultimo_sp \
        else "VIIRS_SNPP_NRT"
    url = f"{URL}/area/csv/{clave}/{fuente}/{CAJA}/{dias}/{d:%Y-%m-%d}"
    for intento in range(5):
        r = requests.get(url, timeout=180)
        if r.ok and r.text.startswith("latitude"):
            break
        print(f"  {d} {fuente}: reintento ({r.status_code} {r.text[:80]})")
        time.sleep(10 * (intento + 1))
    else:
        raise RuntimeError(f"Falló {d} {fuente}")
    df = pd.read_csv(io.StringIO(r.text))
    df["fuente"] = fuente
    partes.append(df)
    print(f"{d} +{dias}d {fuente}: {len(df):,} focos")
    d += timedelta(days=dias)
    time.sleep(1)

todo = pd.concat(partes, ignore_index=True)
todo.to_csv("/content/firms_2024_en_adelante.csv", index=False)
print(f"Total: {len(todo):,} focos de {INICIO} a {FIN}")
print(todo.groupby("fuente").size())
from google.colab import files  # noqa: E402
files.download("/content/firms_2024_en_adelante.csv")
