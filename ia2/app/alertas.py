"""PatagonIA · alertas de focos en casi tiempo real.

Corre cada hora (GitHub Actions, ver .github/workflows/alertas.yml):

1. Pide a NASA FIRMS los focos VIIRS de las últimas 24 h en la Patagonia.
2. Descarta el flaring de Vaca Muerta (mismo filtro que el modelo) y los
   focos fuera de la Argentina.
3. Ubica cada foco en la grilla de 0,1° y le asigna el riesgo que el modelo
   había pronosticado para esa celda este mes (riesgo_actual.npz).
4. Clasifica: ALARMA si el foco cae en una celda de riesgo alto, AVISO si no.
5. Manda por Telegram solo los focos nuevos (guarda los ya avisados).

Variables de entorno (en GitHub van como *secrets*, nunca en el código):
    FIRMS_MAP_KEY       clave gratuita de FIRMS
    TELEGRAM_TOKEN      token del bot (@BotFather)
    TELEGRAM_CHAT_ID    chat o canal que recibe las alertas

Aclaración que acompaña cada mensaje: es un trabajo académico; no reemplaza
al Servicio Nacional de Manejo del Fuego.
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

AQUI = Path(__file__).parent
RIESGO = AQUI / "modelo" / "riesgo_actual.npz"
YA_AVISADOS = AQUI / "estado" / "avisados.json"
HISTORIAL = AQUI / "estado" / "alertas.csv"

LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, RES = -56.0, -38.0, -76.0, -62.0, 0.1
FLARING_LAT_MAX, FLARING_LON_MIN = -39.5, -70.0
# S-NPP dejó de publicar datos el 2026-11-02: se usa VIIRS de NOAA-20 (mismo
# instrumento) y, si no responde, el de NOAA-21.
FUENTES = ("VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT")
AVISO_LEGAL = ("Trabajo académico (UCA, IA 2). No reemplaza al Servicio "
               "Nacional de Manejo del Fuego: ante un incendio, llamá al 911.")


def focos_recientes(map_key: str, dias: int = 1) -> pd.DataFrame:
    """Focos de FIRMS en la caja de la Patagonia (máximo 5 días por pedido)."""
    caja = f"{LON_MIN},{LAT_MIN},{LON_MAX},{LAT_MAX}"
    for fuente in FUENTES:
        url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
               f"{map_key}/{fuente}/{caja}/{dias}")
        r = requests.get(url, timeout=120)
        if r.ok and r.text.startswith("latitude"):
            df = pd.read_csv(io.StringIO(r.text))
            df.attrs["fuente"] = fuente
            return df
    raise RuntimeError(f"FIRMS respondió: {r.text[:200]}")


def ubicar(df: pd.DataFrame, riesgo: dict) -> pd.DataFrame:
    """Agrega fila, columna, riesgo de la celda y nivel de alerta."""
    df = df.copy()
    df["fila"] = ((LAT_MAX - df.latitude) / RES).astype(int).clip(0, 179)
    df["col"] = ((df.longitude - LON_MIN) / RES).astype(int).clip(0, 139)
    flaring = (df.latitude > FLARING_LAT_MAX) & (df.longitude > FLARING_LON_MIN)
    en_arg = riesgo["etiqueta"][df.fila, df.col]
    df = df[~flaring & en_arg].copy()
    df["riesgo"] = riesgo["prob"][df.fila, df.col]
    df["nivel"] = np.where(df.riesgo >= float(riesgo["umbral"]), "ALARMA",
                           "AVISO")
    df["id"] = (df.latitude.round(4).astype(str) + "_"
                + df.longitude.round(4).astype(str) + "_"
                + df.acq_date.astype(str) + "_" + df.acq_time.astype(str))
    return df


def mensaje(f: pd.Series, mes_riesgo: str, por_que: str = "") -> str:
    """Texto de Telegram para un foco (con el porqué del riesgo, si se pasa)."""
    icono = "🔴 ALARMA" if f.nivel == "ALARMA" else "🟠 Aviso"
    mapa = (f"https://www.google.com/maps?q={f.latitude:.4f},"
            f"{f.longitude:.4f}")
    hora = f"{int(f.acq_time):04d}"
    conf = {"h": "alta", "n": "nominal", "l": "baja"}.get(
        str(f.confidence), str(f.confidence))
    riesgo = ("menos de 1 %" if f.riesgo < 0.01
              else f"{f.riesgo * 100:.0f} %")
    return (f"{icono}: foco detectado por satélite\n"
            f"📍 {f.latitude:.3f}, {f.longitude:.3f} ({mapa})\n"
            f"🕒 {f.acq_date} {hora[:2]}:{hora[2:]} UTC · confianza "
            f"{conf}\n"
            f"Riesgo pronosticado para la celda en {mes_riesgo}: "
            f"{riesgo}\n"
            + (f"Por qué: {por_que[:1].lower() + por_que[1:]}.\n" if por_que else "")
            + f"\n{AVISO_LEGAL}")


def enviar(texto: str, token: str, chat_id: str) -> None:
    """Manda un mensaje por la API de bots de Telegram."""
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": texto,
                            "disable_web_page_preview": True}, timeout=30)
    r.raise_for_status()


def main(enviar_telegram: bool = True, prueba: bool = False) -> pd.DataFrame:
    """Ciclo completo; devuelve los focos nuevos procesados.

    Args:
        enviar_telegram: Si es False, solo procesa (útil para tests).
        prueba: Manda además un resumen de las últimas 24 h aunque no haya
            focos (corrida diaria y corridas manuales).
    """
    riesgo = dict(np.load(RIESGO, allow_pickle=False))
    crudos = focos_recientes(os.environ["FIRMS_MAP_KEY"])
    fuente = crudos.attrs.get("fuente", "?")
    df = ubicar(crudos, riesgo)
    print(f"Fuente: {fuente} · focos en la caja de la Patagonia (sin filtrar): "
          f"{len(crudos)}")
    avisados = set(json.loads(YA_AVISADOS.read_text())) \
        if YA_AVISADOS.exists() else set()
    nuevos = df[~df.id.isin(avisados)].sort_values("riesgo", ascending=False)
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · focos en "
          f"Argentina: {len(df)} · nuevos: {len(nuevos)} · alarmas: "
          f"{(nuevos.nivel == 'ALARMA').sum()}")
    if enviar_telegram and prueba:
        enviar(f"✅ PatagonIA activo · resumen de las últimas 24 h\n"
               f"Satélite: {fuente}\n"
               f"Focos en la Patagonia (con Chile): {len(crudos)}\n"
               f"En zonas analizadas de la Argentina: {len(df)}\n"
               f"En zonas de riesgo alto: {(df.nivel == 'ALARMA').sum()}\n"
               f"Pronóstico vigente: {riesgo['mes']}",
               os.environ["TELEGRAM_TOKEN"], os.environ["TELEGRAM_CHAT_ID"])
    if enviar_telegram and len(nuevos):
        token, chat = os.environ["TELEGRAM_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
        # Para no saturar el canal: todas las alarmas y hasta 5 avisos.
        a_enviar = pd.concat([nuevos[nuevos.nivel == "ALARMA"],
                              nuevos[nuevos.nivel == "AVISO"].head(5)])
        sen = None
        try:  # el porqué es un extra: si falla, el aviso sale igual
            from explicacion import frase_celda, senales
            sen = senales(AQUI / "datos" / "historia.npz", str(riesgo["mes"]))
        except Exception as e:
            print(f"Sin explicación: {e}")
        for _, f in a_enviar.iterrows():
            pq = frase_celda(sen, int(f.fila), int(f.col)) if sen else ""
            enviar(mensaje(f, str(riesgo["mes"]), pq), token, chat)
    YA_AVISADOS.parent.mkdir(exist_ok=True)
    YA_AVISADOS.write_text(json.dumps(sorted(avisados | set(nuevos.id))[-5000:]))
    cols = ["acq_date", "acq_time", "latitude", "longitude", "confidence",
            "riesgo", "nivel"]
    nuevos[cols].to_csv(HISTORIAL, mode="a", index=False,
                        header=not HISTORIAL.exists())
    return nuevos


if __name__ == "__main__":
    import sys
    main(prueba="--resumen" in sys.argv)
