"""Localidades de referencia de la Patagonia argentina.

Sirven para nombrar las zonas de riesgo en la app ("cerca de Esquel"). Las
coordenadas son aproximadas (centro de cada localidad, a ~1 km).
"""
from __future__ import annotations

import numpy as np

# (nombre, provincia, latitud, longitud)
LOCALIDADES: list[tuple[str, str, float, float]] = [
    # Buenos Aires (sur)
    ("Bahía Blanca", "Buenos Aires", -38.72, -62.27),
    ("Médanos", "Buenos Aires", -38.83, -62.69),
    ("Hilario Ascasubi", "Buenos Aires", -39.38, -62.65),
    ("Pedro Luro", "Buenos Aires", -39.50, -62.68),
    ("Stroeder", "Buenos Aires", -40.18, -62.62),
    ("Carmen de Patagones", "Buenos Aires", -40.80, -62.98),
    # La Pampa (sur)
    ("La Adela", "La Pampa", -38.98, -64.08),
    # Neuquén
    ("Neuquén", "Neuquén", -38.95, -68.06),
    ("Cutral Có", "Neuquén", -38.93, -69.23),
    ("Zapala", "Neuquén", -38.90, -70.07),
    ("Loncopué", "Neuquén", -38.07, -70.62),
    ("Aluminé", "Neuquén", -39.24, -70.92),
    ("Junín de los Andes", "Neuquén", -39.95, -71.07),
    ("San Martín de los Andes", "Neuquén", -40.16, -71.35),
    ("Villa La Angostura", "Neuquén", -40.76, -71.65),
    ("Piedra del Águila", "Neuquén", -40.05, -70.07),
    # Río Negro
    ("Cipolletti", "Río Negro", -38.94, -67.99),
    ("General Roca", "Río Negro", -39.03, -67.58),
    ("Villa Regina", "Río Negro", -39.10, -67.08),
    ("Choele Choel", "Río Negro", -39.29, -65.66),
    ("Río Colorado", "Río Negro", -38.99, -64.10),
    ("Viedma", "Río Negro", -40.81, -63.00),
    ("San Antonio Oeste", "Río Negro", -40.73, -64.95),
    ("Valcheta", "Río Negro", -40.68, -66.17),
    ("Sierra Grande", "Río Negro", -41.61, -65.36),
    ("Los Menucos", "Río Negro", -40.84, -68.09),
    ("Maquinchao", "Río Negro", -41.25, -68.70),
    ("Ingeniero Jacobacci", "Río Negro", -41.33, -69.55),
    ("San Carlos de Bariloche", "Río Negro", -41.13, -71.31),
    ("El Bolsón", "Río Negro", -41.96, -71.53),
    # Chubut
    ("Lago Puelo", "Chubut", -42.07, -71.60),
    ("El Maitén", "Chubut", -42.05, -71.17),
    ("Cholila", "Chubut", -42.51, -71.45),
    ("Esquel", "Chubut", -42.91, -71.32),
    ("Trevelin", "Chubut", -43.09, -71.46),
    ("Corcovado", "Chubut", -43.54, -71.46),
    ("Tecka", "Chubut", -43.49, -70.81),
    ("Gobernador Costa", "Chubut", -44.05, -70.60),
    ("Gan Gan", "Chubut", -42.52, -68.28),
    ("Paso de Indios", "Chubut", -43.86, -69.04),
    ("Puerto Madryn", "Chubut", -42.77, -65.04),
    ("Trelew", "Chubut", -43.25, -65.31),
    ("Rawson", "Chubut", -43.30, -65.10),
    ("Gaiman", "Chubut", -43.29, -65.49),
    ("Alto Río Senguer", "Chubut", -45.04, -70.82),
    ("Río Mayo", "Chubut", -45.69, -70.26),
    ("Sarmiento", "Chubut", -45.59, -69.07),
    ("Comodoro Rivadavia", "Chubut", -45.86, -67.48),
    # Santa Cruz
    ("Caleta Olivia", "Santa Cruz", -46.44, -67.53),
    ("Pico Truncado", "Santa Cruz", -46.79, -67.96),
    ("Las Heras", "Santa Cruz", -46.54, -68.93),
    ("Perito Moreno", "Santa Cruz", -46.59, -70.93),
    ("Los Antiguos", "Santa Cruz", -46.55, -71.62),
    ("Bajo Caracoles", "Santa Cruz", -47.44, -70.93),
    ("Puerto Deseado", "Santa Cruz", -47.75, -65.90),
    ("Gobernador Gregores", "Santa Cruz", -48.75, -70.25),
    ("Puerto San Julián", "Santa Cruz", -49.31, -67.73),
    ("El Chaltén", "Santa Cruz", -49.33, -72.89),
    ("Puerto Santa Cruz", "Santa Cruz", -50.02, -68.52),
    ("El Calafate", "Santa Cruz", -50.34, -72.27),
    ("Río Gallegos", "Santa Cruz", -51.62, -69.22),
    ("Río Turbio", "Santa Cruz", -51.53, -72.30),
    # Tierra del Fuego
    ("Río Grande", "Tierra del Fuego", -53.79, -67.70),
    ("Tolhuin", "Tierra del Fuego", -54.51, -67.20),
    ("Ushuaia", "Tierra del Fuego", -54.80, -68.30),
]


def mas_cercana(lat: np.ndarray, lon: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Localidad más cercana a cada punto.

    Args:
        lat: Latitudes de los puntos (grados).
        lon: Longitudes de los puntos (grados).

    Returns:
        Nombre de la localidad, provincia y distancia aproximada en km.
    """
    nombres = np.array([l[0] for l in LOCALIDADES])
    provincias = np.array([l[1] for l in LOCALIDADES])
    la = np.array([l[2] for l in LOCALIDADES])
    lo = np.array([l[3] for l in LOCALIDADES])
    lat = np.asarray(lat)[:, None]
    lon = np.asarray(lon)[:, None]
    # Distancia equirectangular: suficiente para distancias de decenas de km.
    dx = (lon - lo) * 111.32 * np.cos(np.radians((lat + la) / 2))
    dy = (lat - la) * 110.57
    d = np.hypot(dx, dy)
    i = d.argmin(axis=1)
    return nombres[i], provincias[i], d[np.arange(len(i)), i]
