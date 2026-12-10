"""PatagonIA · IA 2 — Paso 2b: máscara de celdas argentinas.

Marca qué celdas de la grilla de 0,1° tienen su centro dentro de la Argentina
continental (límites de Natural Earth 1:10m). Solo esas celdas se usan como
etiqueta: el mar nunca se quema e inflaría el desbalance, y la decisión del
grupo fue trabajar sobre la Patagonia argentina, como en IA 1.

Las celdas de Chile se conservan como CONTEXTO de entrada (sus focos y su
clima rodean a las celdas de borde), pero nunca como celda a predecir.

Entrada: ne_10m_admin_0_countries.geojson (Natural Earth, dominio público).
Salida : mascara_argentina.npz con `argentina` (H, W) booleano.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Trazo

GEOJSON = Path("data/ne_10m_admin_0_countries.geojson")
SALIDA = Path("salida/mascara_argentina.npz")
LAT_MIN, LAT_MAX = -56.0, -38.0
LON_MIN, LON_MAX = -76.0, -62.0
RES = 0.1


def poligonos_pais(ruta: Path, codigo: str = "ARG") -> list[np.ndarray]:
    """Devuelve los anillos exteriores (lon, lat) del país pedido."""
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    pais = next(f for f in datos["features"]
                if f["properties"].get("ADM0_A3") == codigo)
    geom = pais["geometry"]
    partes = geom["coordinates"] if geom["type"] == "MultiPolygon" \
        else [geom["coordinates"]]
    return [np.asarray(p[0]) for p in partes]  # solo el anillo exterior


def mascara(anillos: list[np.ndarray]) -> np.ndarray:
    """True en las celdas cuyo centro cae dentro de algún anillo."""
    alto = round((LAT_MAX - LAT_MIN) / RES)
    ancho = round((LON_MAX - LON_MIN) / RES)
    lats = LAT_MAX - RES * (np.arange(alto) + 0.5)
    lons = LON_MIN + RES * (np.arange(ancho) + 0.5)
    lon2, lat2 = np.meshgrid(lons, lats)
    puntos = np.column_stack([lon2.ravel(), lat2.ravel()])
    dentro = np.zeros(len(puntos), dtype=bool)
    for anillo in anillos:
        dentro |= Trazo(anillo).contains_points(puntos)
    return dentro.reshape(alto, ancho)


def main() -> None:
    """Calcula y guarda la máscara."""
    argentina = mascara(poligonos_pais(GEOJSON, "ARG"))
    tierra = argentina | mascara(poligonos_pais(GEOJSON, "CHL"))
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA, argentina=argentina, tierra=tierra)
    print(f"Celdas argentinas: {argentina.sum():,} de {argentina.size:,}")
    print(f"Celdas con tierra (Argentina + Chile): {tierra.sum():,}")


if __name__ == "__main__":
    main()
