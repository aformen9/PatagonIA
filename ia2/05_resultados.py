"""PatagonIA · IA 2 — Paso 5: tablas y figuras de resultados.

Junta las métricas de test de todas las corridas (líneas de base y redes, con
y sin clima) y arma las figuras del informe:

1. Tabla de test: PR-AUC, ROC-AUC, Brier, precisión y recall con el umbral
   elegido en validación.
2. Curvas precisión-recall en test.
3. PR-AUC por mes del año (¿dónde se gana: temporada alta o baja?).
4. Calibración: probabilidad predicha contra frecuencia observada.
5. Mapa de un mes de test: riesgo predicho contra focos reales.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402

S = Path("salida")
FIG = S / "figuras"
BASES = [  # (nombre, archivo de predicciones de 03_baselines.py, modelo)
    ("Persistencia", "pred_baselines_solo_fuego.npz", "Persistencia"),
    ("Climatología", "pred_baselines_solo_fuego.npz", "Climatología"),
    ("XGBoost sin clima", "pred_baselines_solo_fuego.npz", "XGBoost"),
    ("XGBoost clima crudo", "pred_baselines_clima.npz", "XGBoost"),
    ("XGBoost clima anomalía", "pred_baselines_anom.npz", "XGBoost"),
]
REDES = [  # (nombre, prefijo de 04_redes.py)
    ("LSTM sin clima", "lstm_solo_fuego"),
    ("LSTM clima anomalía", "lstm_anom"),
    ("CNN sin clima", "cnn_solo_fuego"),
    ("CNN clima anomalía", "cnn_anom"),
    ("CNN + LSTM clima crudo", "cnn_lstm_clima"),
    ("CNN + LSTM clima anomalía", "cnn_lstm_anom"),
    ("CNN + LSTM sin clima", "cnn_lstm_solo_fuego"),
]
SEMILLAS = (42, 7, 2026)
PRINCIPAL = "CNN sin clima"
RECURRENTE = "CNN + LSTM sin clima"
COLOR = {PRINCIPAL: "#B4472B", RECURRENTE: "#E8A33D",
         "XGBoost sin clima": "#2B6CB4", "Climatología": "#777777"}


def cargar() -> tuple[P.Cubo, np.ndarray, np.ndarray, dict, dict]:
    """Cubo, índices, etiquetas y predicciones.

    Para las redes, `pred[nombre]` es el promedio de las 3 semillas (ensamble)
    y `pred[nombre]["semillas"]` guarda cada una por separado, para reportar
    media y desvío entre semillas.
    """
    cubo = P.cargar_cubo(S, con_clima=False)
    idx_v, idx_t = P.indices(cubo, P.ANIOS_VAL), P.indices(cubo, P.ANIOS_TEST)
    y = {"val": P.etiquetas(cubo, idx_v), "test": P.etiquetas(cubo, idx_t)}
    pred = {}
    for nombre, archivo, clave in BASES:
        if (S / archivo).exists():
            d = np.load(S / archivo)
            pred[nombre] = {"test": d[f"{clave}_test"], "val": d[f"{clave}_val"]}
    for nombre, pref in REDES:
        sem = [np.load(S / f"pred_{pref}_s{s}.npz") for s in SEMILLAS
               if (S / f"pred_{pref}_s{s}.npz").exists()]
        if sem:
            pred[nombre] = {"test": np.mean([d["test"] for d in sem], axis=0),
                            "val": np.mean([d["val"] for d in sem], axis=0),
                            "semillas": [{"test": d["test"], "val": d["val"]}
                                         for d in sem]}
    return cubo, idx_v, idx_t, y, pred


def tabla(y: dict, pred: dict) -> str:
    """Tabla markdown de test, con el umbral de validación (recall 0,70).

    Para las redes: PR-AUC media ± desvío entre semillas y, aparte, la del
    ensamble (promedio de las 3 probabilidades).
    """
    filas = ["| Modelo | PR-AUC (media ± desvío, 3 semillas) | PR-AUC ensamble"
             " | ROC-AUC | Brier | Precisión | Recall |",
             "|---|---|---|---|---|---|---|"]
    res = {}
    for nombre, p in pred.items():
        u = P.umbral_para_recall(y["val"], p["val"], 0.7)
        r = P.evaluar(y["test"], p["test"], u)
        if "semillas" in p:
            v = [P.evaluar(y["test"], s["test"])["pr_auc"] for s in p["semillas"]]
            r["pr_auc_semillas"] = v
            ind = f"{np.mean(v):.3f} ± {np.std(v):.3f}"
        else:
            ind = "—"
        res[nombre] = r
        filas.append(f"| {nombre} | {ind} | {r['pr_auc']:.3f} | "
                     f"{r['roc_auc']:.3f} | {r['brier']:.4f} | "
                     f"{r['precision']:.3f} | {r['recall']:.2f} |")
    filas.append(f"| Azar (tasa de positivos) | — | {y['test'].mean():.4f} | 0,5 "
                 "| — | — | — |")
    (S / "tabla_test.json").write_text(json.dumps(res, indent=2,
                                                  ensure_ascii=False))
    return "\n".join(filas)


def por_region(cubo: P.Cubo, idx_t: np.ndarray, y: dict, pred: dict) -> str:
    """PR-AUC de test por región.

    El noreste (al norte de -41,5° y al este de -66°) es zona agrícola del
    valle del río Negro y el sur bonaerense: tiene el 7,5 % de las celdas pero
    el 38 % de los focos de test, muchos de ellos probablemente quemas agrícolas.
    Separarlo muestra si el modelo solo aprende esa zona o también la
    cordillera boscosa y la estepa.
    """
    lat = P.LAT_MAX - P.RES * (idx_t[:, 1] + 0.5)
    lon = P.LON_MIN + P.RES * (idx_t[:, 2] + 0.5)
    regiones = {"Noreste agrícola": (lat > -41.5) & (lon > -66),
                "Cordillera (oeste de -70,5°)": lon < -70.5}
    regiones["Resto (sin noreste)"] = ~regiones["Noreste agrícola"]
    yt = y["test"]
    filas = ["| Modelo | " + " | ".join(regiones) + " |",
             "|---|" + "---|" * len(regiones)]
    for nombre in ("Climatología", "XGBoost sin clima", RECURRENTE, PRINCIPAL):
        if nombre in pred:
            v = [average_precision_score(yt[m], pred[nombre]["test"][m])
                 for m in regiones.values()]
            filas.append(f"| {nombre} | " + " | ".join(f"{x:.3f}" for x in v)
                         + " |")
    filas.append("| Tasa de positivos | " + " | ".join(
        f"{yt[m].mean():.4f}" for m in regiones.values()) + " |")
    filas.append("| % de los focos de test | " + " | ".join(
        f"{yt[m].sum() / yt.sum():.0%}" for m in regiones.values()) + " |")
    return "\n".join(filas)


def figuras(cubo: P.Cubo, idx_t: np.ndarray, y: dict, pred: dict) -> None:
    """Las cuatro figuras del informe."""
    FIG.mkdir(exist_ok=True)
    yt = y["test"]

    # Curvas precisión-recall
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for nombre in ("Climatología", "XGBoost sin clima", RECURRENTE, PRINCIPAL):
        if nombre in pred:
            pr, rc, _ = precision_recall_curve(yt, pred[nombre]["test"])
            ax.plot(rc, pr, label=nombre, color=COLOR[nombre], lw=2)
    ax.axhline(yt.mean(), ls="--", color="gray", lw=1)
    ax.text(0.6, yt.mean() + 0.01, "azar", color="gray")
    ax.set(xlabel="Recall", ylabel="Precisión", ylim=(0, 0.6),
           title="Curva precisión-recall en test (2024-2026)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "curvas_pr.png", dpi=130)

    # PR-AUC por mes del año
    mes = cubo.mes[idx_t[:, 0] + 1]
    fig, ax = plt.subplots(figsize=(8, 4))
    for nombre in ("Climatología", "XGBoost sin clima", RECURRENTE, PRINCIPAL):
        if nombre not in pred:
            continue
        v = [average_precision_score(yt[mes == m], pred[nombre]["test"][mes == m])
             if yt[mes == m].sum() > 0 else np.nan for m in range(1, 13)]
        ax.plot(range(1, 13), v, marker="o", label=nombre, color=COLOR[nombre])
    ax.set(xticks=range(1, 13), xlabel="Mes a predecir", ylabel="PR-AUC",
           title="PR-AUC por mes del año (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pr_auc_por_mes.png", dpi=130)

    # Calibración
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for nombre in ("XGBoost sin clima", RECURRENTE, PRINCIPAL):
        if nombre not in pred:
            continue
        p = pred[nombre]["test"]
        b = np.quantile(p, np.linspace(0.5, 1, 11))
        cls = np.clip(np.digitize(p, b[1:-1]), 0, 9)
        sel = p >= b[0]
        xs = [p[sel & (cls == k)].mean() for k in range(10)]
        ys = [yt[sel & (cls == k)].mean() for k in range(10)]
        ax.plot(xs, ys, marker="o", label=nombre, color=COLOR[nombre])
    lim = 0.35
    ax.plot([0, lim], [0, lim], ls="--", color="gray")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Probabilidad predicha",
           ylabel="Frecuencia observada",
           title="Calibración (mitad superior del riesgo)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "calibracion.png", dpi=130)

    # Mapa de un mes de test con mucha actividad
    if PRINCIPAL in pred:
        t_obj = idx_t[:, 0] + 1
        meses_t = np.unique(t_obj)
        pos_mes = [yt[t_obj == t].sum() for t in meses_t]
        t_sel = meses_t[int(np.argmax(pos_mes))]
        sel = t_obj == t_sel
        riesgo = np.full(cubo.etiqueta.shape, np.nan)
        riesgo[idx_t[sel, 1], idx_t[sel, 2]] = pred[PRINCIPAL]["test"][sel]
        fig, ax = plt.subplots(1, 2, figsize=(10, 6))
        ext = [P.LON_MIN, P.LON_MAX, P.LAT_MIN, P.LAT_MAX]
        im = ax[0].imshow(riesgo, extent=ext, cmap="YlOrRd", vmax=0.3)
        fig.colorbar(im, ax=ax[0], shrink=0.7, label="Probabilidad de foco")
        ff, cc = idx_t[sel & (yt == 1), 1], idx_t[sel & (yt == 1), 2]
        ax[0].scatter(P.LON_MIN + P.RES * (cc + 0.5),
                      P.LAT_MAX - P.RES * (ff + 0.5), s=4, c="k",
                      label="foco real")
        ax[0].legend(loc="lower left")
        ax[0].set_title(f"Riesgo predicho (CNN) para {cubo.meses[t_sel]}")
        real = np.where(cubo.etiqueta, np.log1p(cubo.focos[t_sel]), np.nan)
        ax[1].imshow(real, extent=ext, cmap="inferno")
        ax[1].set_title(f"Focos observados en {cubo.meses[t_sel]} (log)")
        fig.tight_layout()
        fig.savefig(FIG / "mapa_mes_test.png", dpi=130)
    plt.close("all")


def main() -> None:
    """Imprime la tabla y guarda las figuras."""
    cubo, _, idx_t, y, pred = cargar()
    texto = tabla(y, pred)
    regiones = por_region(cubo, idx_t, y, pred)
    print(texto, "\n\nPR-AUC por región (test):\n" + regiones, sep="")
    (S / "tabla_test.md").write_text(texto)
    (S / "tabla_regiones.md").write_text(regiones)
    figuras(cubo, idx_t, y, pred)
    print(f"Figuras en {FIG}")


if __name__ == "__main__":
    main()
