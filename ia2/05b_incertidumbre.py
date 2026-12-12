"""PatagonIA · IA 2 — Paso 5b: incertidumbre y lectura operativa de test.

No reentrena nada: usa las predicciones de test guardadas por 03 y 04.

1. Intervalos de confianza de la PR-AUC por *bootstrap* de meses: se
   remuestrean los 35 meses de test con reposición (todas las celdas de un mes
   entran o salen juntas, porque los focos de un mismo mes están
   correlacionados). También el IC de la DIFERENCIA entre modelos, que es lo
   que decide si "le gana" o "empata".
2. Brier skill score: cuánto mejora el Brier respecto de pronosticar siempre
   la tasa de positivos de validación (0 = igual, negativo = peor).
3. XGBoost recalibrado: regresión isotónica ajustada en validación. Sirve
   para separar "ordena bien" de "sus probabilidades son legibles".
4. Recall si solo se puede revisar el k % de las celdas de mayor riesgo
   (lectura operativa para brigadas).

Salida: salida/incertidumbre.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402

S = Path("salida")
SEMILLAS = (42, 7, 2026)
N_BOOT = 1000
TOP_K = (0.01, 0.05, 0.10)


def ensamble(config: str, particion: str) -> np.ndarray:
    """Promedio de las probabilidades de las 3 semillas de una configuración."""
    return np.mean([np.load(S / f"pred_{config}_s{s}.npz")[particion]
                    for s in SEMILLAS], axis=0)


def bootstrap_meses(y: np.ndarray, preds: dict[str, np.ndarray],
                    meses: np.ndarray, pares: list[tuple[str, str]],
                    n: int = N_BOOT, semilla: int = 0) -> dict:
    """IC 95 % de la PR-AUC de cada modelo y de la diferencia de cada par.

    Args:
        y: Etiquetas de test.
        preds: Probabilidades por modelo, alineadas con `y`.
        meses: Mes (índice t) de cada muestra; es la unidad que se remuestrea.
        pares: (a, b) para los que se reporta PR-AUC(a) - PR-AUC(b).
        n: Réplicas.
        semilla: Semilla del generador.

    Returns:
        {"modelos": {nombre: {pr_auc, ic}}, "diferencias": {"a - b": {dif, ic, p_mayor}}}
    """
    grupos = [np.nonzero(meses == m)[0] for m in np.unique(meses)]
    rng = np.random.default_rng(semilla)
    muestras = {k: [] for k in preds}
    for _ in range(n):
        sel = np.concatenate([grupos[i] for i in
                              rng.integers(0, len(grupos), len(grupos))])
        if y[sel].sum() == 0:
            continue
        for k, p in preds.items():
            muestras[k].append(average_precision_score(y[sel], p[sel]))
    muestras = {k: np.array(v) for k, v in muestras.items()}
    ic = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    out = {"n_meses": len(grupos), "n_boot": int(len(next(iter(muestras.values())))),
           "modelos": {k: {"pr_auc": float(average_precision_score(y, p)),
                           "ic95": ic(muestras[k])} for k, p in preds.items()},
           "diferencias": {}}
    for a, b in pares:
        d = muestras[a] - muestras[b]
        out["diferencias"][f"{a} - {b}"] = {
            "dif": out["modelos"][a]["pr_auc"] - out["modelos"][b]["pr_auc"],
            "ic95": ic(d), "p_mayor": float(np.mean(d > 0))}
    return out


def recall_top_k(y: np.ndarray, p: np.ndarray, k: float) -> float:
    """Fracción de los focos que caen en el k % de celdas con más riesgo."""
    orden = np.argsort(-p)[: int(round(k * len(y)))]
    return float(y[orden].sum() / y.sum())


def main() -> None:
    cubo = P.cargar_cubo(S, con_clima=False)
    idx_v, idx_t = P.indices(cubo, P.ANIOS_VAL), P.indices(cubo, P.ANIOS_TEST)
    yv, yt = P.etiquetas(cubo, idx_v), P.etiquetas(cubo, idx_t)

    base = np.load(S / "pred_baselines_solo_fuego.npz")
    iso = IsotonicRegression(out_of_bounds="clip").fit(base["XGBoost_val"], yv)
    test = {"CNN": ensamble("cnn_solo_fuego", "test"),
            "CNN + LSTM": ensamble("cnn_lstm_solo_fuego", "test"),
            "LSTM": ensamble("lstm_solo_fuego", "test"),
            "XGBoost": base["XGBoost_test"],
            "Climatología": base["Climatología_test"]}
    for k, p in test.items():
        assert len(p) == len(yt), (k, len(p), len(yt))

    res = {"global": bootstrap_meses(
        yt, test, idx_t[:, 0],
        [("CNN", "XGBoost"), ("CNN", "CNN + LSTM"), ("CNN", "LSTM"),
         ("CNN", "Climatología"), ("XGBoost", "Climatología")])}

    # Por región (mismas definiciones que 05_resultados.py).
    lat = P.LAT_MAX - P.RES * (idx_t[:, 1] + 0.5)
    lon = P.LON_MIN + P.RES * (idx_t[:, 2] + 0.5)
    noreste = (lat > -41.5) & (lon > -66)
    regiones = {"Noreste agrícola": noreste, "Cordillera": lon < -70.5,
                "Resto (incluye cordillera)": ~noreste}
    res["regiones"] = {}
    for nombre, m in regiones.items():
        r = bootstrap_meses(yt[m], {k: test[k][m] for k in ("CNN", "XGBoost")},
                            idx_t[m, 0], [("CNN", "XGBoost")])
        res["regiones"][nombre] = r["diferencias"]["CNN - XGBoost"]

    # Calibración: Brier y Brier skill score contra la tasa de validación.
    ref = brier_score_loss(yt, np.full(len(yt), yv.mean()))
    brier = {k: brier_score_loss(yt, np.clip(p, 0, 1)) for k, p in test.items()}
    brier["XGBoost recalibrado"] = brier_score_loss(
        yt, iso.predict(base["XGBoost_test"]))
    res["brier_referencia"] = float(ref)
    res["brier"] = {k: {"brier": float(v), "bss": float(1 - v / ref)}
                    for k, v in brier.items()}

    res["recall_top_k"] = {k: {f"{int(q * 100)}%": recall_top_k(yt, p, q)
                               for q in TOP_K}
                           for k, p in test.items()
                           if k in ("CNN", "XGBoost", "Climatología")}

    (S / "incertidumbre.json").write_text(json.dumps(res, indent=2,
                                                     ensure_ascii=False))
    g = res["global"]
    for k, v in g["modelos"].items():
        print(f"{k:14s} PR-AUC {v['pr_auc']:.3f}  IC95 [{v['ic95'][0]:.3f}, {v['ic95'][1]:.3f}]")
    for k, v in g["diferencias"].items():
        print(f"{k:28s} {v['dif']:+.3f}  IC95 [{v['ic95'][0]:+.3f}, {v['ic95'][1]:+.3f}]  P(>0) {v['p_mayor']:.2f}")
    for k, v in res["regiones"].items():
        print(f"Región {k:26s} CNN - XGBoost {v['dif']:+.3f}  IC95 [{v['ic95'][0]:+.3f}, {v['ic95'][1]:+.3f}]")
    for k, v in res["brier"].items():
        print(f"Brier {k:20s} {v['brier']:.5f}  BSS {v['bss']:+.1%}")
    for k, v in res["recall_top_k"].items():
        print(f"Recall top-k {k:14s} {v}")
    print("Guardado: salida/incertidumbre.json")


if __name__ == "__main__":
    main()
