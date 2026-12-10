"""Prepara los datos livianos que usa la app (carpeta app/datos/).

La app no lee salida/ directamente: este script resume lo que necesita en
dos archivos chicos, así carga rápido y se puede publicar sola.

* historia.npz: focos observados 2012-2026 en formato disperso (solo las
  celdas y meses con focos), la máscara de celdas analizadas y la provincia de
  cada celda.
* prueba.npz: probabilidades de la CNN para cada mes de prueba
  (2024-01 a 2026-11), para la "máquina del tiempo".

Correr desde la raíz del proyecto:  python app/preparar_datos.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
SALIDA = RAIZ / "salida"
DESTINO = AQUI / "datos"
LAT_MAX, LON_MIN, RES = -38.0, -76.0, 0.1
MODELO_PRUEBA = "cnn_solo_fuego_s42"   # el modelo que usa la app


def dentro_de_anillo(x: np.ndarray, y: np.ndarray, anillo: np.ndarray
                     ) -> np.ndarray:
    """Test de punto en polígono (ray casting) para muchos puntos.

    Args:
        x: Longitudes de los puntos.
        y: Latitudes de los puntos.
        anillo: Vértices (N, 2) del polígono como (lon, lat).

    Returns:
        Booleano por punto.
    """
    dentro = np.zeros(len(x), dtype=bool)
    xs, ys = anillo[:, 0], anillo[:, 1]
    j = len(anillo) - 1
    for i in range(len(anillo)):
        cruza = ((ys[i] > y) != (ys[j] > y)) & (
            x < (xs[j] - xs[i]) * (y - ys[i]) / (ys[j] - ys[i] + 1e-12) + xs[i])
        dentro ^= cruza
        j = i
    return dentro


def provincia_por_celda(lat: np.ndarray, lon: np.ndarray
                        ) -> tuple[np.ndarray, list[str]]:
    """Índice de provincia de cada punto (o la más cercana si cae en la costa)."""
    geo = json.loads((AQUI / "geo" / "provincias.geojson").read_text())
    nombres = [f["properties"]["nombre"] for f in geo["features"]]
    idx = np.full(len(lat), -1, dtype=np.int8)
    for k, f in enumerate(geo["features"]):
        g = f["geometry"]
        polis = g["coordinates"] if g["type"] == "MultiPolygon" else [
            g["coordinates"]]
        for poli in polis:
            anillo = np.asarray(poli[0])
            en = dentro_de_anillo(lon, lat, anillo)
            for hueco in poli[1:]:
                en &= ~dentro_de_anillo(lon, lat, np.asarray(hueco))
            idx[en & (idx < 0)] = k
    # Celdas de la costa que la simplificación dejó afuera: provincia vecina.
    sin = np.nonzero(idx < 0)[0]
    con = np.nonzero(idx >= 0)[0]
    for i in sin:
        d = (lat[con] - lat[i]) ** 2 + (lon[con] - lon[i]) ** 2
        idx[i] = idx[con[d.argmin()]]
    return idx, nombres


def main() -> None:
    """Genera app/datos/historia.npz y app/datos/prueba.npz."""
    DESTINO.mkdir(exist_ok=True)
    h = np.load(SALIDA / "focos_mensuales.npz")
    m = np.load(SALIDA / "mascara_argentina.npz")
    etiqueta = m["argentina"] & ~h["excluir"]
    focos = h["focos"] * etiqueta[None]          # solo celdas analizadas
    t, f, c = np.nonzero(focos)
    filas, cols = np.nonzero(etiqueta)
    lat = LAT_MAX - RES * (filas + 0.5)
    lon = LON_MIN + RES * (cols + 0.5)
    prov_celda, nombres = provincia_por_celda(lat, lon)
    prov = np.full(etiqueta.shape, -1, dtype=np.int8)
    prov[filas, cols] = prov_celda
    np.savez_compressed(
        DESTINO / "historia.npz", t=t.astype(np.int16), f=f.astype(np.int16),
        c=c.astype(np.int16), n=focos[t, f, c].astype(np.int32),
        meses=h["meses"], etiqueta=etiqueta, provincia=prov,
        provincias=np.array(nombres))
    print(f"historia.npz: {len(t):,} celdas-mes con focos, "
          f"{h['meses'][0]} a {h['meses'][-1]}")

    esp = SALIDA / "espacial.json"
    if esp.exists():                              # validación por bloques
        (DESTINO / "espacial.json").write_text(esp.read_text())

    pred = SALIDA / f"pred_{MODELO_PRUEBA}.npz"
    if pred.exists():
        p = np.load(pred)["test"]
        meses = h["meses"]
        objetivo = [x for x in meses if x[:4] in ("2024", "2025", "2026")]
        n = len(filas)
        if len(p) != len(objetivo) * n:
            sys.exit(f"Predicciones con tamaño inesperado: {len(p)}")
        np.savez_compressed(DESTINO / "prueba.npz",
                            prob=p.reshape(len(objetivo), n).astype(np.float16),
                            meses=np.array(objetivo))
        print(f"prueba.npz: {len(objetivo)} meses ({objetivo[0]} a "
              f"{objetivo[-1]})")


if __name__ == "__main__":
    main()
