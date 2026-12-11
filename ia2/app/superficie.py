"""Convierte la grilla de riesgo en una superficie continua para el mapa.

La CNN predice por celda de 0,1°. Para el mapa, la grilla se suaviza (solo
dentro de la Argentina), se reproyecta a Web Mercator (la proyección de los
mapas web) y se pinta con una escala de color secuencial apta para daltónicos:
la luminosidad sube con el riesgo (de rojo apagado a amarillo casi blanco,
como un brillo sobre el mapa base oscuro), así que se lee también en escala
de grises.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image
from scipy import ndimage

LAT_MAX, LON_MIN, RES = -38.0, -76.0, 0.1

# Escala de color por "veces el umbral" (r = prob / umbral). El umbral es el
# riesgo alto (detecta 7 de cada 10 focos en validación).
R_MIN, R_MAX = 1 / 3, 10.0
PARADAS = [  # (posición 0-1 en escala log de r, color RGB)
    (0.00, (110, 24, 32)),    # moderado: rojo apagado
    (0.32, (196, 52, 28)),    # alto (r = 1): rojo fuego
    (0.55, (240, 104, 30)),   # naranja
    (0.80, (252, 172, 64)),   # ámbar
    (1.00, (255, 236, 186)),  # muy alto: amarillo casi blanco
]


def posicion(r: np.ndarray) -> np.ndarray:
    """Posición en la escala (0-1) para un riesgo relativo al umbral."""
    return np.clip(np.log(np.maximum(r, 1e-9) / R_MIN) / np.log(R_MAX / R_MIN),
                   0, 1)


def colorear(r: np.ndarray) -> np.ndarray:
    """RGBA uint8 para cada valor de riesgo relativo (transparente si es bajo)."""
    t = posicion(r)
    xs = [p for p, _ in PARADAS]
    rgb = np.stack([np.interp(t, xs, [c[k] for _, c in PARADAS])
                    for k in range(3)], axis=-1)
    # Transparente por debajo de 1/4 del umbral; casi opaco desde el umbral.
    alfa = np.clip((r - 0.25) / (1.0 - 0.25), 0, 1) ** 0.8 * 235
    return np.concatenate([rgb, alfa[..., None]], axis=-1).astype(np.uint8)


def _merc(lat: np.ndarray | float) -> np.ndarray:
    """Coordenada y de Web Mercator (radianes) para una latitud en grados."""
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def superficie(prob: np.ndarray, mascara: np.ndarray, umbral: float,
               escala: int = 8, sigma: float = 0.8) -> tuple[str, list[float]]:
    """Imagen PNG (data URL) del riesgo y sus límites [oeste, sur, este, norte].

    Args:
        prob: Probabilidad por celda, forma (filas, columnas).
        mascara: Celdas a pintar (Argentina sin fuentes fijas).
        umbral: Probabilidad que define el riesgo alto.
        escala: Píxeles de salida por celda (horizontal).
        sigma: Suavizado gaussiano en celdas.

    Returns:
        La imagen codificada como data URL y su caja geográfica.
    """
    filas, cols = prob.shape
    m = mascara.astype(float)
    r = np.where(mascara, prob / umbral, 0.0)
    # Convolución normalizada: suaviza sin "diluir" el riesgo en la costa.
    num = ndimage.gaussian_filter(r * m, sigma)
    den = ndimage.gaussian_filter(m, sigma)
    r_suave = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    # Para dibujar se cierran los huecos de una celda (fuentes fijas
    # excluidas): el valor ahí sale de las vecinas.
    dibujo = ndimage.binary_closing(mascara, np.ones((3, 3)), border_value=1)
    m_suave = ndimage.gaussian_filter((dibujo | mascara).astype(float), 0.5)

    lat_n, lat_s = LAT_MAX, LAT_MAX - RES * filas
    lon_o, lon_e = LON_MIN, LON_MIN + RES * cols
    ancho = cols * escala
    alto = int(round(ancho * (_merc(lat_n) - _merc(lat_s))
                     / np.radians(lon_e - lon_o)))
    # Centro de cada píxel de salida en Mercator -> latitud -> fila de la grilla.
    y = _merc(lat_n) - (np.arange(alto) + 0.5) / alto * (_merc(lat_n) - _merc(lat_s))
    lat = np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)
    f = (lat_n - lat) / RES - 0.5
    c = (np.arange(ancho) + 0.5) / escala - 0.5
    ff, cc = np.meshgrid(f, c, indexing="ij")
    campo = ndimage.map_coordinates(r_suave, [ff, cc], order=1, mode="nearest")
    # Borde suave: se desvanece en la costa en vez de cortar en escalones.
    borde = np.clip((ndimage.map_coordinates(m_suave, [ff, cc], order=1) - 0.35)
                    / 0.3, 0, 1)
    rgba = colorear(np.where(borde > 0, campo, 0.0))
    rgba[..., 3] = (rgba[..., 3] * borde).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return url, [lon_o, lat_s, lon_e, lat_n]


def degradado_css() -> str:
    """Gradiente CSS de la leyenda, consistente con la escala del mapa."""
    pasos = ", ".join(f"rgb{c} {p * 100:.0f}%" for p, c in PARADAS)
    return f"linear-gradient(90deg, {pasos})"
