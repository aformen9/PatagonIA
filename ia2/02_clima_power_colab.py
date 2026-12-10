"""PatagonIA · IA 2 — Paso 2 (descarga, en Colab): clima mensual de NASA POWER.

TerraClimate era la primera opción, pero su servidor THREDDS devolvía
respuestas vacías (diciembre de 2026). NASA POWER sirve el reanálisis MERRA-2
mensual por región, sin cuenta, a 0,5° x 0,625°. Es más grueso que nuestra
grilla de 0,1°: el paso 2c lo interpola.

Este script SOLO baja los datos crudos (JSON) y la elevación, los comprime y
los descarga. El procesamiento está en 02c_clima_a_grilla.py.

Variables mensuales (MERRA-2 vía POWER):
    T2M_MAX      temperatura máxima a 2 m (°C)
    PRECTOTCORR  precipitación (mm/día, promedio del mes)
    RH2M         humedad relativa a 2 m (%)
    WS10M        viento a 10 m (m/s)
    GWETTOP      humedad del suelo superficial (0-1)
    GWETROOT     humedad del suelo en la zona de raíces (0-1)
"""
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

SALIDA = Path("/content/power")
PARAMETROS = ["T2M_MAX", "PRECTOTCORR", "RH2M", "WS10M", "GWETTOP",
              "GWETROOT"]
# La API regional acepta cajas de hasta 10° de lado: 4 cajas cubren la región.
CAJAS = [(-56, -47, -76, -69), (-56, -47, -69, -62),
         (-47, -38, -76, -69), (-47, -38, -69, -62)]
URL = "https://power.larc.nasa.gov/api/temporal/monthly/regional"


def bajar(parametro: str, caja: tuple[int, int, int, int]) -> dict:
    """Una variable, una caja, 2012-2023."""
    s, n, o, e = caja
    params = {"parameters": parametro, "community": "AG",
              "latitude-min": s, "latitude-max": n,
              "longitude-min": o, "longitude-max": e,
              "start": 2012, "end": 2023, "format": "JSON"}
    for intento in range(5):
        try:
            r = requests.get(URL, params=params, timeout=300)
            r.raise_for_status()
            return r.json()
        except Exception as err:
            print(f"  {parametro} {caja}: reintento por {err}")
            time.sleep(15 * (intento + 1))
    raise RuntimeError(f"No se pudo bajar {parametro} {caja}")


def bajar_elevacion() -> np.ndarray:
    """Elevación ETOPO1 del centro de cada celda de 0,1° (OpenTopoData)."""
    lats = -38.0 - 0.1 * (np.arange(180) + 0.5)
    lons = -76.0 + 0.1 * (np.arange(140) + 0.5)
    puntos = [(la, lo) for la in lats for lo in lons]
    elev = np.full(len(puntos), np.nan, dtype=np.float32)
    for i in range(0, len(puntos), 100):
        lote = "|".join(f"{la:.3f},{lo:.3f}" for la, lo in puntos[i:i + 100])
        for intento in range(5):
            r = requests.get("https://api.opentopodata.org/v1/etopo1",
                             params={"locations": lote}, timeout=60)
            if r.status_code == 200:
                vals = [x["elevation"] for x in r.json()["results"]]
                elev[i:i + len(vals)] = np.array(vals, dtype=np.float32)
                break
            time.sleep(3 * (intento + 1))
        time.sleep(1.1)  # límite público: 1 llamada por segundo
        if i % 5000 == 0:
            print(f"  elevación {i:,}/{len(puntos):,}")
    return elev.reshape(180, 140)


SALIDA.mkdir(parents=True, exist_ok=True)
for p in PARAMETROS:
    for k, caja in enumerate(CAJAS):
        destino = SALIDA / f"{p}_{k}.json"
        if not destino.exists():
            destino.write_text(json.dumps(bajar(p, caja)))
        print(f"{p} caja {k} ok")
np.save(SALIDA / "elevacion.npy", bajar_elevacion())
with zipfile.ZipFile("/content/power_crudo.zip", "w",
                     zipfile.ZIP_DEFLATED) as z:
    for f in SALIDA.iterdir():
        z.write(f, f.name)
print("Listo")
from google.colab import files  # noqa: E402
files.download("/content/power_crudo.zip")
