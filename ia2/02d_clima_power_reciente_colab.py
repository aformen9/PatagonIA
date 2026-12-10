"""PatagonIA · IA 2 — Paso 2d (en Colab): clima de NASA POWER de 2024 a hoy.

Extiende la descarga de 02_clima_power_colab.py (2012-2023):
  * 2024-2025: endpoint mensual regional (años completos).
  * 2026: el endpoint mensual solo acepta años completos, así que se baja el
    diario y se agrega a mensual igual que POWER: la temperatura máxima es el
    máximo del mes y el resto, el promedio.
  * Control: para 2023 se baja también el diario y se compara contra el
    mensual oficial, para verificar que la agregación coincide.

Escribe JSON con la misma forma que el mensual ({PARAM}_{caja}_{periodo}.json)
para que 02c_clima_a_grilla.py los lea sin cambios.
"""
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SALIDA = Path("/content/power_reciente")
PARAMETROS = {"T2M_MAX": "max", "PRECTOTCORR": "mean", "RH2M": "mean",
              "WS10M": "mean", "GWETTOP": "mean", "GWETROOT": "mean"}
CAJAS = [(-56, -47, -76, -69), (-56, -47, -69, -62),
         (-47, -38, -76, -69), (-47, -38, -69, -62)]
FIN_2026 = "20261130"
BASE = "https://power.larc.nasa.gov/api/temporal/{}/regional"


def pedir(frecuencia: str, param: str, caja: tuple, ini, fin) -> dict:
    s, n, o, e = caja
    params = {"parameters": param, "community": "AG", "latitude-min": s,
              "latitude-max": n, "longitude-min": o, "longitude-max": e,
              "start": ini, "end": fin, "format": "JSON"}
    for intento in range(5):
        try:
            r = requests.get(BASE.format(frecuencia), params=params,
                             timeout=600)
            r.raise_for_status()
            return r.json()
        except Exception as err:
            print(f"  {param} {caja} {frecuencia}: reintento por {err}")
            time.sleep(20 * (intento + 1))
    raise RuntimeError(f"No se pudo bajar {param} {caja}")


def diario_a_mensual(datos: dict, param: str, agg: str) -> dict:
    """Convierte la respuesta diaria al formato mensual (claves AAAAMM)."""
    for feat in datos["features"]:
        serie = pd.Series(feat["properties"]["parameter"][param], dtype=float)
        serie.index = pd.to_datetime(serie.index, format="%Y%m%d")
        serie = serie.replace(-999.0, np.nan)
        mensual = serie.groupby(serie.index.strftime("%Y%m")).agg(agg)
        feat["properties"]["parameter"][param] = {
            k: (None if np.isnan(v) else round(float(v), 4))
            for k, v in mensual.items()}
    return datos


SALIDA.mkdir(parents=True, exist_ok=True)

# Control de la agregación con 2023 (una caja, dos variables).
for p in ("T2M_MAX", "PRECTOTCORR"):
    oficial = pedir("monthly", p, CAJAS[3], 2023, 2023)
    propio = diario_a_mensual(pedir("daily", p, CAJAS[3], "20230101",
                                    "20231231"), p, PARAMETROS[p])
    a = np.array([[v for k, v in f["properties"]["parameter"][p].items()
                   if not k.endswith("13")] for f in oficial["features"]])
    b = np.array([list(f["properties"]["parameter"][p].values())
                  for f in propio["features"]], dtype=float)
    print(f"Control {p}: diferencia media |mensual oficial - agregado| = "
          f"{np.nanmean(np.abs(a - b)):.3f}")

for p, agg in PARAMETROS.items():
    for k, caja in enumerate(CAJAS):
        f1 = SALIDA / f"{p}_{k}_2024_2025.json"
        if not f1.exists():
            f1.write_text(json.dumps(pedir("monthly", p, caja, 2024, 2025)))
        f2 = SALIDA / f"{p}_{k}_2026.json"
        if not f2.exists():
            d = pedir("daily", p, caja, "20260101", FIN_2026)
            f2.write_text(json.dumps(diario_a_mensual(d, p, agg)))
        print(f"{p} caja {k} ok")

with zipfile.ZipFile("/content/power_reciente.zip", "w",
                     zipfile.ZIP_DEFLATED) as z:
    for f in SALIDA.iterdir():
        z.write(f, f.name)
print("Listo")
from google.colab import files  # noqa: E402
files.download("/content/power_reciente.zip")
