"""PatagonIA · IA 2 — Paso 2c: clima de NASA POWER -> grilla de 0,1°.

Lee los JSON crudos que bajó 02_clima_power_colab.py (un archivo por variable y
por caja), arma para cada variable una grilla regular a la resolución de POWER
(0,5° x 0,625°) y la interpola de forma bilineal a los centros de nuestras
celdas de 0,1°. En el borde de la región, donde no hay vecinos para
interpolar, se usa el valor del punto de POWER más cercano.

Por qué interpolar y no repetir el valor del punto: con "vecino más cercano"
el mapa queda en escalones de 5 x 6 celdas, y la CNN vería bordes artificiales
entre bloques que no existen en el terreno.

Entrada: carpeta con {PARAM}_{k}.json y elevacion.npy.
Salida : salida/clima_mensual.npz con `clima` (T, H, W, V), `elevacion`,
         `variables`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

CRUDO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/power")
SALIDA = Path("salida/clima_mensual.npz")
PARAMETROS = ["T2M_MAX", "PRECTOTCORR", "RH2M", "WS10M", "GWETTOP",
              "GWETROOT"]
LAT_MAX, LON_MIN, RES, ALTO, ANCHO = -38.0, -76.0, 0.1, 180, 140
MES_FIN = "202611"   # último mes completo (mismo que el paso 1)
MESES = [f"{a}{m:02d}" for a in range(2012, 2027) for m in range(1, 13)
         if f"{a}{m:02d}" <= MES_FIN]
FALTANTE = -999.0


def leer_puntos(param: str) -> dict[tuple[float, float], np.ndarray]:
    """Junta cajas y períodos: {(lat, lon): serie de todos los meses}.

    Hay un archivo por caja y por período (2012-2023, 2024-2025, 2026); cada
    uno completa los meses que le tocan de la serie del punto.
    """
    puntos = {}
    for archivo in sorted(CRUDO.glob(f"{param}_*.json")):
        datos = json.loads(archivo.read_text())
        for feat in datos["features"]:
            lon, lat = feat["geometry"]["coordinates"][:2]
            serie = feat["properties"]["parameter"][param]
            v = np.array([np.nan if serie.get(m) is None else serie[m]
                          for m in MESES], dtype=float)
            v[v == FALTANTE] = np.nan
            clave = (round(lat, 4), round(lon, 4))
            if clave in puntos:
                puntos[clave] = np.where(np.isnan(puntos[clave]), v,
                                         puntos[clave])
            else:
                puntos[clave] = v
    return puntos


def a_grilla_regular(puntos: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordena los puntos en una grilla (lat ascendente, lon ascendente).

    Returns:
        lats (nlat,), lons (nlon,), valores (T, nlat, nlon).
    """
    lats = np.array(sorted({k[0] for k in puntos}))
    lons = np.array(sorted({k[1] for k in puntos}))
    val = np.full((len(MESES), len(lats), len(lons)), np.nan)
    for (la, lo), serie in puntos.items():
        val[:, np.searchsorted(lats, la), np.searchsorted(lons, lo)] = serie
    return lats, lons, val


def interpolar(lats: np.ndarray, lons: np.ndarray, val: np.ndarray
               ) -> np.ndarray:
    """Bilineal a los centros de 0,1°; vecino más cercano fuera del rango."""
    cl = LAT_MAX - RES * (np.arange(ALTO) + 0.5)
    co = LON_MIN + RES * (np.arange(ANCHO) + 0.5)
    la2, lo2 = np.meshgrid(cl, co, indexing="ij")
    # Se recorta al rango de POWER: afuera equivale a vecino más cercano.
    pts = np.column_stack([np.clip(la2.ravel(), lats[0], lats[-1]),
                           np.clip(lo2.ravel(), lons[0], lons[-1])])
    out = np.empty((len(MESES), ALTO, ANCHO), dtype=np.float32)
    for t in range(len(MESES)):
        capa = val[t]
        if np.isnan(capa).any():
            # Puntos sin dato (p. ej. humedad de raíces sobre el mar): se
            # copian del punto válido más cercano, para que la interpolación
            # en la costa no mezcle tierra con un valor inventado.
            _, (ii, jj) = distance_transform_edt(np.isnan(capa),
                                                 return_indices=True)
            capa = capa[ii, jj]
        f = RegularGridInterpolator((lats, lons), capa, method="linear")
        out[t] = f(pts).reshape(ALTO, ANCHO)
    return out


def main() -> None:
    """Procesa todas las variables y guarda el cubo de clima."""
    capas = []
    for p in PARAMETROS:
        lats, lons, val = a_grilla_regular(leer_puntos(p))
        print(f"{p}: {len(lats)} x {len(lons)} puntos de POWER, "
              f"faltantes {np.isnan(val).mean():.2%}")
        capas.append(interpolar(lats, lons, val))
    clima = np.stack(capas, axis=-1)
    elevacion = np.load(CRUDO / "elevacion.npy").astype(np.float32)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA, clima=clima, elevacion=elevacion,
                        variables=np.array(PARAMETROS, dtype="U12"))
    print(f"Clima: {clima.shape}; elevación sin dato: "
          f"{np.isnan(elevacion).sum()} celdas")


if __name__ == "__main__":
    main()
