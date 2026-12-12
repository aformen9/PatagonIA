"""PatagonIA · seguimiento del modelo en producción.

Cada mes, cuando ya se conocen los focos del mes pronosticado, se compara el
pronóstico con lo que pasó y se agrega una fila a app/estado/monitoreo.csv.
Es lo que permite ver si el rendimiento se sostiene con datos nuevos; en
particular, desde noviembre de 2026 los focos vienen de NOAA-20 y el modelo
se entrenó con S-NPP.

La serie arranca con los 35 meses de test (2024-01 a 2026-11), evaluados con
el mismo modelo que está en la app, para tener contra qué comparar:

    python app/monitoreo.py      # (re)arma las filas de test

Las filas de producción las agrega app/actualizar_riesgo.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
import patagonia as P  # noqa: E402

RUTA = AQUI / "estado" / "monitoreo.csv"
COLUMNAS = ["mes", "origen", "satelite", "celdas", "positivos", "tasa",
            "pr_auc", "pr_auc_clim", "recall", "precision", "celdas_alto"]
CAMBIO_SATELITE = "2026-11"   # desde este mes los focos son de NOAA-20


def satelite(mes: str) -> str:
    """Satélite del que salen los focos de ese mes."""
    return "NOAA-20" if mes >= CAMBIO_SATELITE else "S-NPP"


def evaluar_mes(prob: np.ndarray, hubo: np.ndarray, umbral: float,
                clim: np.ndarray | None = None) -> dict:
    """Métricas de un mes pronosticado contra lo observado.

    Args:
        prob: Probabilidad pronosticada por celda (solo celdas evaluadas).
        hubo: 1 si la celda tuvo al menos un foco ese mes, alineado con `prob`.
        umbral: Umbral de riesgo alto (el de validación).
        clim: Climatología de esas celdas para ese mes (referencia).

    Returns:
        Diccionario con celdas, positivos, tasa, pr_auc, pr_auc_clim, recall,
        precision y celdas_alto. Si el mes no tuvo focos, las métricas que
        dependen de los positivos quedan en NaN.
    """
    hubo = np.asarray(hubo).astype(bool)
    alto = np.asarray(prob) >= umbral
    pos = int(hubo.sum())
    tp = int((alto & hubo).sum())
    sin_pos = pos == 0
    return {
        "celdas": int(len(hubo)), "positivos": pos, "tasa": pos / len(hubo),
        "pr_auc": np.nan if sin_pos else float(average_precision_score(hubo, prob)),
        "pr_auc_clim": (np.nan if sin_pos or clim is None
                        else float(average_precision_score(hubo, clim))),
        "recall": np.nan if sin_pos else tp / pos,
        "precision": tp / alto.sum() if alto.sum() else np.nan,
        "celdas_alto": int(alto.sum()),
    }


def agregar(filas: list[dict], ruta: Path = RUTA) -> pd.DataFrame:
    """Agrega filas al CSV; si un mes ya estaba, lo reemplaza."""
    nuevo = pd.DataFrame(filas, columns=COLUMNAS)
    if ruta.exists():
        viejo = pd.read_csv(ruta, dtype={"mes": str})
        viejo = viejo[~viejo.mes.isin(nuevo.mes)]
        nuevo = pd.concat([viejo, nuevo], ignore_index=True)
    nuevo = nuevo.sort_values("mes").reset_index(drop=True)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    nuevo.to_csv(ruta, index=False, float_format="%.5f")
    return nuevo


def filas_de_test() -> list[dict]:
    """Una fila por mes de test, con el modelo que está en la app."""
    salida = RAIZ / "salida"
    meta = json.loads((AQUI / "modelo" / "metricas.json").read_text())
    cubo = P.cargar_cubo(salida, con_clima=False)
    idx = P.indices(cubo, P.ANIOS_TEST)
    y = P.etiquetas(cubo, idx)
    p = np.load(salida / f"pred_{meta['corrida']}.npz")["test"]
    clim = P.climatologia(cubo)
    filas = []
    for t in np.unique(idx[:, 0]):
        m = idx[:, 0] == t
        mes = str(cubo.meses[t + 1])
        cl = clim[int(mes[5:]) - 1][idx[m, 1], idx[m, 2]]
        filas.append({"mes": mes, "origen": "test", "satelite": satelite(mes),
                      **evaluar_mes(p[m], y[m], meta["test"]["umbral"], cl)})
    return filas


def figura(df: pd.DataFrame, destino: Path) -> None:
    """PR-AUC mensual de la red y de la climatología (figura del informe)."""
    import matplotlib.pyplot as plt
    df = df.dropna(subset=["pr_auc"])
    x = pd.to_datetime(df.mes)
    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    ax.plot(x, df.pr_auc, color="#E4572E", lw=2, label="CNN (la de la app)")
    ax.plot(x, df.pr_auc_clim, color="#8A8F98", lw=1.4, label="Climatología de la celda")
    cambio = x[df.mes >= CAMBIO_SATELITE]
    if len(cambio):
        ax.axvline(cambio.iloc[0], color="#444", ls="--", lw=1)
        ax.text(cambio.iloc[0], ax.get_ylim()[1] * .97, " NOAA-20", va="top", fontsize=8)
    prod = x[df.origen == "produccion"]
    if len(prod):
        ax.axvspan(prod.iloc[0], x.iloc[-1], color="#E4572E", alpha=.08, lw=0)
    ax.set_ylabel("PR-AUC del mes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)


if __name__ == "__main__":
    df = agregar(filas_de_test())
    figura(df, RAIZ / "salida" / "figuras" / "seguimiento.png")
    print(df.tail().to_string(index=False))
    print(f"Guardado: app/estado/monitoreo.csv ({len(df)} meses) y salida/figuras/seguimiento.png")
