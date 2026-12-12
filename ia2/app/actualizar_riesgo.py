"""PatagonIA · actualización mensual del mapa de riesgo.

Corre una vez por mes (GitHub Actions, día 3) y produce el pronóstico del mes
en curso con los datos de los 6 meses anteriores. Solo descarga los meses que
todavía no están en el cubo histórico (salida/focos_mensuales.npz):

1. Focos: FIRMS (API por área, de a 5 días): la versión estándar
   VIIRS_SNPP_SP donde ya está publicada y, después, la de tiempo casi real
   (S-NPP hasta el 2026-11-02; desde entonces NOAA-20, mismo instrumento).
2. Clima: NASA POWER diario por región, agregado a mensual igual que el
   producto mensual (temperatura máxima = máximo del mes; el resto, promedio).
3. Se agregan esos meses al cubo histórico y se reutiliza TODO el
   preprocesamiento del entrenamiento (normalización con estadísticas de los
   años de train y climatología de train), así el modelo ve datos con la misma
   escala que cuando aprendió.
4. Predice y reescribe app/modelo/riesgo_actual.npz.
5. Antes de pisar el pronóstico anterior, lo compara con los focos que
   efectivamente hubo ese mes y agrega una fila a app/estado/monitoreo.csv
   (ver app/monitoreo.py).

Requiere FIRMS_MAP_KEY. La descarga necesita internet (no corre en un entorno
sin salida a la red).
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
import patagonia as P  # noqa: E402

HIST = RAIZ / "salida"            # cubo histórico 2012-2023 (pasos 1, 2, 2b)
CAJA = f"{P.LON_MIN},{P.LAT_MIN},{P.LON_MAX},{P.LAT_MAX}"
PARAM = {"T2M_MAX": "max", "PRECTOTCORR": "mean", "RH2M": "mean",
         "WS10M": "mean", "GWETTOP": "mean", "GWETROOT": "mean"}
CAJAS_POWER = [(-56, -47, -76, -69), (-56, -47, -69, -62),
               (-47, -38, -76, -69), (-47, -38, -69, -62)]


def meses_previos(hoy: date, n: int = 6) -> list[str]:
    """Los n meses completos anteriores a `hoy`, como 'AAAA-MM'."""
    primero = hoy.replace(day=1)
    meses = []
    for _ in range(n):
        primero = (primero - timedelta(days=1)).replace(day=1)
        meses.append(f"{primero:%Y-%m}")
    return meses[::-1]


def focos_firms(map_key: str, meses: list[str]) -> pd.DataFrame:
    """Focos de los meses pedidos, en ventanas de 10 días."""
    ini = date.fromisoformat(meses[0] + "-01")
    fin = (date.fromisoformat(meses[-1] + "-01") + timedelta(days=32)
           ).replace(day=1)
    partes, d = [], ini
    while d < fin:
        for fuente in ("VIIRS_SNPP_SP", "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"):
            url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                   f"{map_key}/{fuente}/{CAJA}/5/{d:%Y-%m-%d}")
            r = requests.get(url, timeout=180)
            if r.ok and r.text.startswith("latitude"):
                df = pd.read_csv(io.StringIO(r.text))
                if len(df):
                    partes.append(df)
                    break
        time.sleep(1)
        d += timedelta(days=5)
    df = pd.concat(partes, ignore_index=True)
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    if "type" in df:                      # solo la versión estándar lo trae
        df = df[df["type"] == 0]
    return df[(df.acq_date >= pd.Timestamp(ini))
              & (df.acq_date < pd.Timestamp(fin))].drop_duplicates(
                  ["latitude", "longitude", "acq_date", "acq_time"])


def a_grilla(df: pd.DataFrame, meses: list[str]) -> np.ndarray:
    """Igual que el paso 1: cuenta de focos por celda y mes, sin flaring."""
    alto, ancho = 180, 140
    t = np.array([meses.index(f"{x:%Y-%m}") for x in df.acq_date])
    fila = ((P.LAT_MAX - df.latitude.to_numpy()) / P.RES).astype(int)
    col = ((df.longitude.to_numpy() - P.LON_MIN) / P.RES).astype(int)
    ok = (fila >= 0) & (fila < alto) & (col >= 0) & (col < ancho)
    focos = np.zeros((len(meses), alto, ancho), dtype=np.int32)
    np.add.at(focos, (t[ok], fila[ok], col[ok]), 1)
    excluir = np.load(HIST / "focos_mensuales.npz")["excluir"]
    focos[:, excluir] = 0
    return focos


def clima_power(meses: list[str]) -> np.ndarray:
    """Clima mensual en la grilla de 0,1° a partir de POWER diario."""
    sys.path.insert(0, str(RAIZ))
    from importlib import import_module
    c2 = import_module("02c_clima_a_grilla")
    ini = meses[0].replace("-", "") + "01"
    ult = date.fromisoformat(meses[-1] + "-01")
    fin = ((ult + timedelta(days=32)).replace(day=1) - timedelta(days=1))
    capas = []
    for p, agg in PARAM.items():
        puntos = {}
        for s, n, o, e in CAJAS_POWER:
            r = requests.get(
                "https://power.larc.nasa.gov/api/temporal/daily/regional",
                params={"parameters": p, "community": "AG",
                        "latitude-min": s, "latitude-max": n,
                        "longitude-min": o, "longitude-max": e,
                        "start": ini, "end": f"{fin:%Y%m%d}",
                        "format": "JSON"}, timeout=300)
            r.raise_for_status()
            for feat in r.json()["features"]:
                lon, lat = feat["geometry"]["coordinates"][:2]
                serie = pd.Series(feat["properties"]["parameter"][p])
                serie.index = pd.to_datetime(serie.index, format="%Y%m%d")
                serie = serie.replace(-999.0, np.nan)
                mensual = serie.groupby(serie.index.strftime("%Y-%m")).agg(agg)
                puntos[(round(lat, 4), round(lon, 4))] = mensual.reindex(
                    meses).to_numpy()
        c2.MESES = meses                       # mismo código del paso 2c
        lats, lons, val = c2.a_grilla_regular(puntos)
        capas.append(c2.interpolar(lats, lons, val))
    return np.stack(capas, axis=-1)


def pronosticar(focos_nuevos: np.ndarray, clima_nuevo: np.ndarray | None,
                meses: list[str], mes_objetivo: str, corrida: str) -> None:
    """Agrega los meses nuevos al cubo, predice y guarda el mapa."""
    import tensorflow as tf
    h = np.load(HIST / "focos_mensuales.npz")
    if not meses:                                 # nada nuevo: forma vacía
        focos_nuevos = np.zeros((0,) + h["focos"].shape[1:], h["focos"].dtype)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savez(tmp / "focos_mensuales.npz",
                 focos=np.concatenate([h["focos"], focos_nuevos]),
                 meses=np.concatenate([h["meses"], np.array(meses, "U7")]),
                 lats=h["lats"], lons=h["lons"], excluir=h["excluir"])
        (tmp / "mascara_argentina.npz").write_bytes(
            (HIST / "mascara_argentina.npz").read_bytes())
        modo = "anom" if "_anom" in corrida else ("_clima" in corrida)
        if modo:
            c = np.load(HIST / "clima_mensual.npz")
            np.savez(tmp / "clima_mensual.npz",
                     clima=np.concatenate([c["clima"], clima_nuevo]),
                     elevacion=c["elevacion"], variables=c["variables"])
        cubo = P.cargar_cubo(tmp, con_clima=modo)
    rec = P.Recortador(cubo, 6, 15, clim=P.climatologia(cubo))
    from importlib import util
    spec = util.spec_from_file_location("redes", AQUI / "modelo" / "redes.py")
    redes = util.module_from_spec(spec)
    spec.loader.exec_module(redes)
    meta = json.loads((AQUI / "modelo" / "metricas.json").read_text())
    modelo = redes.construir(meta["arquitectura"], rec.canales)
    modelo.load_weights(AQUI / "modelo" / "modelo.weights.h5")
    t_fin = len(cubo.meses) - 1
    f, c = np.nonzero(cubo.etiqueta)
    idx = np.column_stack([np.full(len(f), t_fin), f, c])
    p = np.concatenate([
        modelo.predict(list(rec(idx[i:i + 2048],
                                mes_objetivo=int(mes_objetivo[5:]))),
                       verbose=0).ravel()
        for i in range(0, len(idx), 2048)])
    q = 0.08                                      # TASA_NEG del entrenamiento
    prob = np.full(cubo.etiqueta.shape, np.nan, dtype=np.float32)
    prob[f, c] = q * p / (q * p + 1 - p)
    umbral = json.loads((AQUI / "modelo" / "metricas.json").read_text())[
        "test"]["umbral"]
    np.savez_compressed(AQUI / "modelo" / "riesgo_actual.npz", prob=prob,
                        etiqueta=cubo.etiqueta, umbral=np.float32(umbral),
                        mes=np.array(mes_objetivo))
    print(f"Riesgo para {mes_objetivo}: media {np.nanmean(prob):.3%}, celdas "
          f"sobre el umbral: {int((prob >= umbral).sum()):,}")


def seguimiento(focos: np.ndarray | None, meses: list[str]) -> None:
    """Evalúa el pronóstico vigente con los focos observados de ese mes.

    El pronóstico guardado es del mes anterior al actual; sus focos acaban de
    descargarse. Si ese mes ya estaba en la historia (test), no se hace nada.
    """
    import monitoreo
    previo = np.load(AQUI / "modelo" / "riesgo_actual.npz")
    mes = str(previo["mes"])
    if focos is None or mes not in meses:
        print(f"Seguimiento: el pronóstico de {mes} no tiene focos nuevos para evaluar")
        return
    etiqueta = previo["etiqueta"].astype(bool)
    f, c = np.nonzero(etiqueta)
    hubo = focos[meses.index(mes)][f, c] > 0
    clim = P.climatologia(P.cargar_cubo(HIST, con_clima=False))
    fila = {"mes": mes, "origen": "produccion",
            "satelite": monitoreo.satelite(mes),
            **monitoreo.evaluar_mes(previo["prob"][f, c], hubo,
                                    float(previo["umbral"]),
                                    clim[int(mes[5:]) - 1][f, c])}
    monitoreo.agregar([fila])
    print(f"Seguimiento {mes}: PR-AUC {fila['pr_auc']:.3f} (climatología "
          f"{fila['pr_auc_clim']:.3f}), recall {fila['recall']:.2f}, "
          f"{fila['positivos']} celdas con foco")


def main() -> None:
    """Pronóstico del mes en curso."""
    hoy = date.today()
    ya = set(np.load(HIST / "focos_mensuales.npz")["meses"].tolist())
    # Solo los meses que faltan en la historia (no se duplican meses).
    meses = [m for m in meses_previos(hoy) if m not in ya]
    print(f"Último mes en la historia: {max(ya)} · meses a descargar: "
          f"{', '.join(meses) or 'ninguno'}")
    corrida = json.loads((AQUI / "modelo" / "metricas.json").read_text())[
        "corrida"]
    focos = (a_grilla(focos_firms(os.environ["FIRMS_MAP_KEY"], meses), meses)
             if meses else None)
    con_clima = "_clima" in corrida or "_anom" in corrida
    clima = clima_power(meses) if (con_clima and meses) else None
    try:
        seguimiento(focos, meses)
    except Exception as e:  # el seguimiento nunca frena el pronóstico
        print(f"Seguimiento: no se pudo evaluar ({e})")
    pronosticar(focos, clima, meses, f"{hoy:%Y-%m}", corrida)


if __name__ == "__main__":
    main()
