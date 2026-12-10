"""PatagonIA · IA 2 — Paso 4b: ¿funciona en zonas que el modelo no vio?

Segunda forma de medir la generalización (como el esquema "por departamento"
del trabajo de cultivos). La Patagonia se divide en bloques de 2° x 2°,
repartidos en 5 grupos con la misma cantidad de celdas. En cada partición:

    entrenamiento: años 2012-2021 de los bloques de los otros 4 grupos
    test:          años 2024-2026 de los bloques del grupo dejado afuera

Es más exigente que la partición temporal sola: el modelo no vio ni esos
años ni esos lugares. (Las celdas del borde de un bloque de test pueden tener
vecinos de train en su recuadro de entrada; eso es contexto observado, no la
etiqueta, y se declara como limitación.)

Compara, con exactamente las mismas particiones: climatología, XGBoost, CNN y
CNN + LSTM, sin clima (la mejor configuración de la partición temporal).

Uso:  python 04b_espacial.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402


def _cargar(nombre: str, archivo: str):
    spec = importlib.util.spec_from_file_location(nombre, archivo)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _cargar("redes", "04_redes.py")       # mismas redes y lotes
B = _cargar("bases", "03_baselines.py")   # mismas variables tabulares
S = Path("salida")
N_FOLDS = 5


def main() -> None:
    """Corre las 5 particiones espaciales y guarda las métricas."""
    cubo = P.cargar_cubo(S, con_clima=False)
    bloques = P.bloques_espaciales(cubo, N_FOLDS)
    # Retoma particiones ya calculadas (por si la corrida se interrumpe).
    previo = S / "espacial.json"
    resultados = json.loads(previo.read_text()) if previo.exists() else []
    hechos = {r["fold"] for r in resultados}
    for k in range(N_FOLDS):
        if k in hechos:
            continue
        tf.keras.utils.set_random_seed(42)
        en_test = bloques == k
        tr = P.indices(cubo, P.ANIOS_TRAIN, 6, celdas=~en_test)
        va = P.indices(cubo, P.ANIOS_VAL, 6, celdas=~en_test)
        te = P.indices(cubo, P.ANIOS_TEST, 6, celdas=en_test)
        y = {n: P.etiquetas(cubo, i) for n, i in
             (("tr", tr), ("va", va), ("te", te))}
        # La climatología se calcula solo con celdas de train: en las de test
        # no se conoce la historia del lugar... salvo por sus años de train,
        # que el esquema temporal ya permitía. Se mantiene igual que antes
        # (años 2012-2021), porque es la "historia del lugar" disponible.
        clim = P.climatologia(cubo)
        p = {"Climatología": clim[cubo.mes[te[:, 0] + 1] - 1, te[:, 1],
                                  te[:, 2]]}

        xt = {n: B.tabla(cubo, i, clim)[0] for n, i in
              (("tr", tr), ("va", va), ("te", te))}
        pos = y["tr"].mean()
        xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=(1 - pos) / pos,
                            eval_metric="aucpr", early_stopping_rounds=30,
                            n_jobs=-1, random_state=42)
        xgb.fit(xt["tr"], y["tr"], eval_set=[(xt["va"], y["va"])],
                verbose=False)
        p["XGBoost"] = xgb.predict_proba(xt["te"])[:, 1]

        rec = P.Recortador(cubo, 6, 15, clim=clim)
        iv, yv = R.submuestrear(va, y["va"], R.TASA_NEG, 43)
        for arq, etiqueta in (("cnn", "CNN"), ("cnn_lstm", "CNN + LSTM")):
            tf.keras.utils.set_random_seed(42)
            modelo = R.construir(arq, rec.canales)
            modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                           loss="binary_crossentropy",
                           metrics=[tf.keras.metrics.AUC(curve="PR",
                                                         name="pr_auc")])
            modelo.fit(R.Lotes(rec, tr, y["tr"], barajar=True,
                               tasa_neg=R.TASA_NEG, semilla=42),
                       validation_data=R.Lotes(rec, iv, yv, barajar=False),
                       epochs=R.EPOCAS, verbose=0, callbacks=[
                           tf.keras.callbacks.EarlyStopping(
                               monitor="val_pr_auc", mode="max",
                               patience=R.PACIENCIA,
                               restore_best_weights=True)])
            p[etiqueta] = R.corregir(R.predecir(modelo, rec, te), R.TASA_NEG)

        fila = {"fold": k, "n_test": int(len(te)),
                "positivos": int(y["te"].sum())}
        for nombre, pr in p.items():
            fila[nombre] = P.evaluar(y["te"], pr)["pr_auc"]
        resultados.append(fila)
        print(f"Fold {k}: " + " | ".join(
            f"{n} {fila[n]:.3f}" for n in p) + f" | positivos {fila['positivos']}")
        (S / "espacial.json").write_text(json.dumps(resultados, indent=2,
                                                    ensure_ascii=False))
    for n in ("Climatología", "XGBoost", "CNN", "CNN + LSTM"):
        v = [r[n] for r in resultados]
        print(f"{n:13s} PR-AUC {np.mean(v):.3f} ± {np.std(v):.3f}")
    for n in ("CNN", "CNN + LSTM"):
        gana = sum(r[n] > r["XGBoost"] for r in resultados)
        print(f"{n} le gana a XGBoost en {gana} de {N_FOLDS} particiones")


if __name__ == "__main__":
    main()
