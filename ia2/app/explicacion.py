"""Por qué una zona tiene el riesgo que tiene, en palabras simples.

La CNN mira, para cada zona, un recuadro de 15 × 15 zonas (~165 km) con los
focos del último mes, si hay tierra o mar, y la climatología del mes que se
pronostica. Este módulo resume esas mismas entradas en dos señales que
cualquiera entiende:

* fuego reciente: en cuántas zonas del recuadro hubo focos el mes anterior
  (y si hubo en la zona misma);
* historia: cuántos años, de 2012 a 2025, hubo fuego en ese mismo mes del año
  en la zona o, si no, en el recuadro alrededor.

No es una explicación del interior de la red (como SHAP): describe los datos
que la red recibe. Solo usa numpy, así lo puede usar también el bot.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
LADO = 15                      # recuadro que ve la CNN (zonas)
KM_RECUADRO = 80               # radio aproximado del recuadro, en km
ULTIMO_ANIO_HISTORIA = 2025


def _suma_ventana(grilla: np.ndarray, lado: int = LADO) -> np.ndarray:
    """Suma de cada ventana lado × lado centrada en cada celda (bordes en 0)."""
    m = lado // 2
    p = np.pad(grilla.astype(np.int64), m)
    s = p.cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)))
    n, k = grilla.shape
    return (s[lado:lado + n, lado:lado + k] - s[:n, lado:lado + k]
            - s[lado:lado + n, :k] + s[:n, :k])


def senales(ruta_historia: Path | str, mes_objetivo: str) -> dict:
    """Las dos señales de cada zona para el mes pronosticado.

    Args:
        ruta_historia: app/datos/historia.npz (focos 2012-2026 en disperso).
        mes_objetivo: mes pronosticado, "AAAA-MM".

    Returns:
        Grillas (filas, columnas): ``vecinas`` (zonas con foco en el recuadro
        el mes anterior, o -1 si ese mes no está en la historia), ``propia``
        (hubo foco en la zona el mes anterior), ``anios`` (años con fuego en
        ese mes) y el total de años ``total`` (entero).
    """
    h = np.load(ruta_historia)
    meses = h["meses"].astype(str)
    forma = h["etiqueta"].shape
    anio, mes = map(int, mes_objetivo.split("-"))
    previo = f"{anio - (mes == 1)}-{12 if mes == 1 else mes - 1:02d}"

    ultimo = np.zeros(forma, dtype=bool)
    hay_previo = previo in set(meses)
    if hay_previo:
        sel = meses[h["t"]] == previo
        ultimo[h["f"][sel], h["c"][sel]] = True
    vecinas = _suma_ventana(ultimo) if hay_previo else np.full(forma, -1)

    del_mes = np.array([int(m[5:]) == mes and int(m[:4]) <= ULTIMO_ANIO_HISTORIA
                        for m in meses])
    anios = np.zeros(forma, dtype=np.int16)        # en la zona misma
    anios_rec = np.zeros(forma, dtype=np.int16)    # en el recuadro
    for t in np.flatnonzero(del_mes):
        sel = h["t"] == t
        g = np.zeros(forma, dtype=bool)
        g[h["f"][sel], h["c"][sel]] = True
        anios += g
        anios_rec += _suma_ventana(g) > 0
    total = int(del_mes.sum())
    return {"vecinas": vecinas, "propia": ultimo, "anios": anios,
            "anios_rec": anios_rec, "total": total, "mes": mes,
            "previo": previo}


def frase(vecinas: int, propia: bool, anios: int, total: int, mes: int,
          anios_rec: int = 0) -> str:
    """Una frase corta con el porqué del riesgo de una zona.

    Args:
        vecinas: zonas con foco en el recuadro el mes anterior (-1 = sin dato).
        propia: si hubo foco en la zona misma el mes anterior.
        anios: años (2012-2025) con fuego en la zona en este mes del año.
        total: años de historia de este mes.
        mes: mes pronosticado (1-12).
        anios_rec: años con fuego en este mes en el recuadro alrededor.

    Returns:
        Por ejemplo: "el mes pasado hubo focos en 12 zonas a menos de 80 km;
        en diciembre hubo fuego acá 9 de 14 años".
    """
    partes = []
    if propia:
        partes.append("el mes pasado hubo fuego en esta misma zona")
    elif vecinas > 0:
        z = "zona" if vecinas == 1 else "zonas"
        partes.append(f"el mes pasado hubo focos en {vecinas} {z} a menos de "
                      f"{KM_RECUADRO} km")
    elif vecinas == 0:
        partes.append(f"el mes pasado no hubo focos a menos de {KM_RECUADRO} km")
    nombre = MESES[mes - 1]
    if anios > 0 and anios_rec > anios:
        partes.append(f"en {nombre} hubo fuego acá {anios} de {total} años "
                      f"(cerca, {anios_rec})")
    elif anios > 0:
        partes.append(f"en {nombre} hubo fuego acá {anios} de {total} años")
    elif anios_rec > 0:
        partes.append(f"en {nombre} hubo fuego cerca {anios_rec} de {total} "
                      f"años")
    else:
        partes.append(f"en {nombre} no hubo fuego en la zona ni cerca desde "
                      f"2012")
    texto = "; ".join(partes)
    return texto[:1].upper() + texto[1:]


def frase_celda(s: dict, fila: int, col: int) -> str:
    """La frase de una celda concreta a partir de ``senales``."""
    return frase(int(s["vecinas"][fila, col]), bool(s["propia"][fila, col]),
                 int(s["anios"][fila, col]), s["total"], s["mes"],
                 int(s["anios_rec"][fila, col]))
