"""PatagonIA · IA 2 — Paso 3: líneas de base.

Antes de entrenar redes hay que saber qué número tienen que superar. Tres
referencias, de la más ingenua a la más fuerte:

1. Persistencia: "el mes que viene se quema lo que se quemó este mes".
   Puntaje = log(1 + focos del mes actual en la celda).
2. Climatología: "la probabilidad histórica de foco de esta celda en este mes
   del año", calculada solo con los años de entrenamiento. Es el equivalente
   al "promedio del departamento" del trabajo de cultivos: lo que diría alguien
   que conoce la historia del lugar.
3. XGBoost tabular: el modelo de IA 1 adaptado al problema mensual, con
   variables rezagadas de la celda y de su vecindad (y del clima, si está).

Todas se evalúan igual: se entrena con 2012-2021, se elige el umbral en
2022-2023 y se mide una sola vez en 2024-2026.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402

CARPETA = Path("salida")
_CLIMA = __import__("os").environ.get("CLIMA", "0")
CON_CLIMA = {"0": False, "1": True, "crudo": True, "anom": "anom"}[_CLIMA]
SUFIJO = {"0": "_solo_fuego", "1": "_clima", "crudo": "_clima",
          "anom": "_anom"}[_CLIMA]
HISTORIA = 6


def tabla(cubo: P.Cubo, idx: np.ndarray, clim: np.ndarray
          ) -> tuple[np.ndarray, list[str]]:
    """Variables tabulares por muestra (lo que vería un modelo clásico).

    Por cada mes de la historia: focos (log) en la celda, en la vecindad 3x3
    y en la 15x15 (la misma ventana que ve la CNN). Más el mes a predecir
    (seno y coseno), la climatología de la celda y, si hay clima, el valor
    de cada variable en la celda en el último mes.
    """
    fl = np.log1p(cubo.focos)
    v3 = uniform_filter(fl, size=(1, 3, 3), mode="constant")
    v15 = uniform_filter(fl, size=(1, 15, 15), mode="constant")
    t, f, c = idx.T
    cols, nombres = [], []
    for lag in range(HISTORIA):
        for nombre, arr in (("celda", fl), ("vec3", v3), ("vec15", v15)):
            cols.append(arr[t - lag, f, c])
            nombres.append(f"{nombre}_lag{lag}")
    mes = cubo.mes[t + 1]
    ang = 2 * np.pi * (mes - 1) / 12
    cols += [np.sin(ang), np.cos(ang), clim[mes - 1, f, c]]
    nombres += ["mes_sin", "mes_cos", "climatologia"]
    for k, nombre in enumerate(cubo.nombres_dinamico[1:], start=1):
        cols.append(cubo.dinamico[t, f, c, k])
        nombres.append(f"{nombre}_lag0")
    for k, nombre in enumerate(cubo.nombres_estatico[1:], start=1):
        cols.append(cubo.estatico[f, c, k])
        nombres.append(nombre)
    return np.column_stack(cols).astype(np.float32), nombres


def main() -> None:
    """Corre las tres líneas de base y guarda las métricas."""
    cubo = P.cargar_cubo(CARPETA, con_clima=CON_CLIMA)
    clim = P.climatologia(cubo)
    part = {n: P.indices(cubo, a, HISTORIA) for n, a in
            (("train", P.ANIOS_TRAIN), ("val", P.ANIOS_VAL),
             ("test", P.ANIOS_TEST))}
    y = {n: P.etiquetas(cubo, i) for n, i in part.items()}

    puntajes: dict[str, dict[str, np.ndarray]] = {}
    for n, i in part.items():
        t, f, c = i.T
        puntajes.setdefault("Persistencia", {})[n] = np.log1p(cubo.focos[t, f, c])
        puntajes.setdefault("Climatología", {})[n] = clim[cubo.mes[t + 1] - 1, f, c]

    x = {n: tabla(cubo, i, clim)[0] for n, i in part.items()}
    pos = y["train"].mean()
    xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=(1 - pos) / pos,
                        eval_metric="aucpr", early_stopping_rounds=30,
                        n_jobs=-1, random_state=42)
    xgb.fit(x["train"], y["train"], eval_set=[(x["val"], y["val"])],
            verbose=False)
    puntajes["XGBoost"] = {n: xgb.predict_proba(x[n])[:, 1] for n in part}

    resultados = {}
    for modelo, p in puntajes.items():
        umbral = P.umbral_para_recall(y["val"], p["val"], recall=0.7)
        resultados[modelo] = {"val": P.evaluar(y["val"], p["val"]),
                              "test": P.evaluar(y["test"], p["test"], umbral)}
        r = resultados[modelo]["test"]
        print(f"{modelo:13s} PR-AUC test {r['pr_auc']:.3f} | ROC-AUC "
              f"{r['roc_auc']:.3f} | recall {r['recall']:.2f} con precisión "
              f"{r['precision']:.2f} (umbral de val para recall 0,70)")
    print(f"Azar (tasa de positivos en test): {y['test'].mean():.4f}")

    nombres = tabla(cubo, part["val"][:1], clim)[1]
    imp = sorted(zip(nombres, xgb.feature_importances_), key=lambda z: -z[1])
    print("Variables más importantes del XGBoost:",
          ", ".join(f"{n} {v:.2f}" for n, v in imp[:8]))
    sufijo = SUFIJO
    (CARPETA / f"baselines{sufijo}.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False))
    np.savez_compressed(CARPETA / f"pred_baselines{sufijo}.npz",
                        **{f"{m}_{n}": p for m, d in puntajes.items()
                           for n, p in d.items()})


if __name__ == "__main__":
    main()
