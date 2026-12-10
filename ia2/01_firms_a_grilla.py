"""PatagonIA · IA 2 — Paso 1: focos FIRMS -> pila de mapas mensuales.

Toma el archivo histórico de NASA FIRMS (VIIRS, descarga 775078, 2012-2023) y,
si existe, el CSV de 2024 en adelante bajado por la API (01b_firms_api_colab.py),
los recorta a la Patagonia, saca el flaring de Vaca Muerta y las fuentes fijas
(volcanes, industrias) y cuenta los focos de cada celda de una grilla regular
de 0,1° por mes.

Fuentes fijas: el archivo histórico trae la columna `type` (1 = volcán,
2 = otra fuente fija), pero los datos de tiempo casi real (NRT) no. Para que
el modelo vea lo mismo al entrenar y en producción, se arma una máscara con
las celdas donde el histórico registró al menos 3 detecciones de tipo 1 o 2,
y esas celdas se excluyen siempre, con o sin columna `type`.

Salida: un arreglo `focos` de forma (T, H, W), (179, 180, 140) hasta 2026-11, donde cada
"imagen" es un mes y cada píxel la cantidad de focos en esa celda. Es la entrada
de la CNN (un mapa) y de la CNN + LSTM (la secuencia de mapas).

Por qué una grilla cuadrada y no H3: las convoluciones necesitan una grilla
regular (filas y columnas), y los hexágonos no lo son.

Uso en Colab:
    1. Subir `fire_archive_SV-C2_775078.csv` a Drive.
    2. Ajustar RAW y SALIDA, y correr el script (o pegarlo en una celda).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Parámetros ------------------------------------------------------------
RAW = Path("/content/drive/MyDrive/PatagonIA/fire_archive_SV-C2_775078.csv")
RAW_NUEVO = Path("data/firms_2024_en_adelante.csv")   # opcional (01b)
SALIDA = Path("/content/drive/MyDrive/PatagonIA/focos_mensuales.npz")

LAT_MIN, LAT_MAX = -56.0, -38.0  # mismo recorte que IA 1
LON_MIN, LON_MAX = -76.0, -62.0
RES = 0.1  # grados por celda (~11 km de lado)
ANIO_INI = 2012
MES_FIN = "2026-11"   # último mes completo con datos
MIN_FUENTE_FIJA = 3   # detecciones de tipo 1/2 para marcar una celda

# Tipo de detección de FIRMS: 0 = presunto incendio de vegetación,
# 1 = volcán activo, 2 = otra fuente fija en tierra, 3 = costa afuera.
# Solo nos interesan los incendios.
SOLO_VEGETACION = True

# Flaring de Vaca Muerta: mismo filtro geográfico que en IA 1 (src/data.py).
FLARING_LAT_MAX, FLARING_LON_MIN = -39.5, -70.0


def cargar_focos(rutas: list[Path]) -> pd.DataFrame:
    """Lee los CSV de FIRMS y los recorta a la Patagonia y al período.

    Args:
        rutas: CSV del archivo histórico y, opcionalmente, el de la API.

    Returns:
        DataFrame con un foco por fila y columnas `lat`, `lon`, `fecha` y
        `type` (NaN en los datos NRT, que no la traen).
    """
    partes = []
    for ruta in rutas:
        if not Path(ruta).exists():
            continue
        p = pd.read_csv(ruta, usecols=lambda c: c in {
            "latitude", "longitude", "acq_date", "acq_time", "confidence",
            "daynight", "type"})
        print(f"{Path(ruta).name}: {len(p):,} filas")
        partes.append(p)
    df = pd.concat(partes, ignore_index=True)
    df = df.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"])
    df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    if "type" not in df:
        df["type"] = np.nan
    df["fecha"] = pd.to_datetime(df["acq_date"])
    en_caja = (df.lat.between(LAT_MIN, LAT_MAX, inclusive="left")
               & df.lon.between(LON_MIN, LON_MAX, inclusive="left"))
    fin = pd.Timestamp(MES_FIN) + pd.offsets.MonthEnd(0)
    en_periodo = (df.fecha >= f"{ANIO_INI}-01-01") & (df.fecha <= fin)
    df = df[en_caja & en_periodo].copy()
    print(f"Focos en la Patagonia {ANIO_INI} a {MES_FIN}: {len(df):,}")
    print("Por tipo (NaN = sin dato, datos NRT):",
          df["type"].value_counts(dropna=False).sort_index().to_dict())
    return df


def mascara_fuentes_fijas(df: pd.DataFrame) -> np.ndarray:
    """Celdas con al menos MIN_FUENTE_FIJA detecciones de tipo 1 o 2."""
    alto = round((LAT_MAX - LAT_MIN) / RES)
    ancho = round((LON_MAX - LON_MIN) / RES)
    fijo = df[df["type"].isin([1, 2])]
    fila = ((LAT_MAX - fijo.lat.to_numpy()) / RES).astype(int).clip(0, alto - 1)
    col = ((fijo.lon.to_numpy() - LON_MIN) / RES).astype(int).clip(0, ancho - 1)
    cuenta = np.zeros((alto, ancho), dtype=int)
    np.add.at(cuenta, (fila, col), 1)
    return cuenta >= MIN_FUENTE_FIJA


def mascara_flaring(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Marca las celdas del cuadrante de flaring (True = excluir).

    Args:
        lats: Latitud del centro de cada fila de la grilla, forma (H,).
        lons: Longitud del centro de cada columna, forma (W,).

    Returns:
        Máscara booleana de forma (H, W).
    """
    return (lats[:, None] > FLARING_LAT_MAX) & (lons[None, :] > FLARING_LON_MIN)


def a_grilla_mensual(df: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex,
                                                 np.ndarray, np.ndarray]:
    """Cuenta los focos de cada celda en cada mes.

    Args:
        df: Focos con columnas `lat`, `lon` y `fecha`.

    Returns:
        Tupla (focos, meses, lats, lons): `focos` tiene forma (T, H, W) con la
        fila 0 al norte; `meses` son los T meses; `lats` y `lons`, los centros
        de las celdas.
    """
    alto = round((LAT_MAX - LAT_MIN) / RES)    # 180 filas
    ancho = round((LON_MAX - LON_MIN) / RES)   # 140 columnas
    meses = pd.date_range(f"{ANIO_INI}-01", MES_FIN, freq="MS")

    # Índices enteros de cada foco: fila (desde el norte), columna (desde el
    # oeste) y mes (0 = enero del primer año).
    fila = ((LAT_MAX - df.lat.to_numpy()) / RES).astype(int).clip(0, alto - 1)
    col = ((df.lon.to_numpy() - LON_MIN) / RES).astype(int).clip(0, ancho - 1)
    t = ((df.fecha.dt.year - ANIO_INI) * 12 + df.fecha.dt.month - 1).to_numpy()

    focos = np.zeros((len(meses), alto, ancho), dtype=np.int32)
    np.add.at(focos, (t, fila, col), 1)  # suma 1 por foco, acepta repetidos

    lats = LAT_MAX - RES * (np.arange(alto) + 0.5)
    lons = LON_MIN + RES * (np.arange(ancho) + 0.5)
    return focos, meses, lats, lons


def resumen(focos: np.ndarray, meses: pd.DatetimeIndex, excluir: np.ndarray
            ) -> None:
    """Imprime los números que importan para modelar y grafica dos chequeos."""
    validas = ~excluir
    positivos = (focos[:, validas] > 0).mean()
    print(f"Grilla: {focos.shape} (meses, filas, columnas)")
    print(f"Celdas excluidas (flaring + fuentes fijas): {excluir.sum():,} de "
          f"{excluir.size:,}")
    print(f"Celda-mes con al menos un foco: {positivos:.2%}  "
          "<- desbalance a manejar (pesos de clase / focal loss, PR-AUC)")
    por_mes = focos[:, validas].sum(axis=1)
    print("Focos por mes del año (suma de todo el período):")
    print(pd.Series(por_mes, index=meses).groupby(meses.month).sum().to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(meses, por_mes, lw=1)
    ax1.set_title("Focos por mes (sin flaring ni fuentes fijas)")
    total = np.where(excluir, np.nan, np.log1p(focos.sum(axis=0)))
    im = ax2.imshow(total, extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
                    cmap="inferno")
    ax2.set_title(f"log(1 + focos) acumulados {ANIO_INI} a {MES_FIN}")
    fig.colorbar(im, ax=ax2, shrink=0.8)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Corre el paso completo y guarda la pila mensual."""
    df = cargar_focos([RAW, RAW_NUEVO])
    fijas = mascara_fuentes_fijas(df)
    df = df[df["type"].isna() | (df["type"] == 0)]  # solo vegetación
    print(f"Focos de vegetación (tipo 0 o sin tipo): {len(df):,}")
    focos, meses, lats, lons = a_grilla_mensual(df)
    flaring = mascara_flaring(lats, lons)
    excluir = flaring | fijas
    print(f"Celdas de fuentes fijas fuera del flaring: {(fijas & ~flaring).sum()}")
    focos[:, excluir] = 0  # ni flaring ni fuentes fijas cuentan como incendio
    resumen(focos, meses, excluir)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    etiquetas = np.asarray(meses.strftime("%Y-%m"), dtype="U7")
    np.savez_compressed(SALIDA, focos=focos, meses=etiquetas, lats=lats,
                        lons=lons, excluir=excluir, fuentes_fijas=fijas,
                        flaring=flaring)
    print(f"Guardado: {SALIDA}")


if __name__ == "__main__":
    main()
