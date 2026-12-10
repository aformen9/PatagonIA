"""PatagonIA · IA 2 — Paso 4: CNN, CNN + LSTM y variantes.

Cada muestra es un parche de los últimos 6 meses de un recuadro de 15 x 15
celdas (~165 km de lado) centrado en la celda a predecir. La etiqueta es si
hubo al menos un foco en la celda central el mes siguiente.

Modelos (cada variante cambia una sola cosa respecto de la principal):
    cnn_lstm   PRINCIPAL. La misma CNN se aplica a cada mes (TimeDistributed,
               pesos compartidos) y una LSTM recorre la secuencia de 6 meses.
    cnn        Sin recurrencia: la CNN ve solo el último mes.
               ¿Aporta la historia de los meses anteriores?
    lstm       Sin convolución: cada mes se resume en el valor de la celda y el
               promedio del recuadro, y una LSTM recorre la secuencia.
               ¿Aporta mirar la forma espacial alrededor de la celda?

Desbalance: en train hay ~0,8 % de positivos. Se entrena con todos los
positivos y una muestra de negativos (TASA_NEG), y la probabilidad se corrige
después al desbalance real, así queda calibrada (ver `corregir`).

Uso:  python 04_redes.py cnn_lstm   (o cnn, lstm)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402

CARPETA = Path("salida")
_CLIMA = __import__("os").environ.get("CLIMA", "0")
CON_CLIMA = {"0": False, "1": True, "crudo": True, "anom": "anom"}[_CLIMA]
SUFIJO = {"0": "_solo_fuego", "1": "_clima", "crudo": "_clima",
          "anom": "_anom"}[_CLIMA]
HISTORIA, LADO = 6, 15
TASA_NEG = 0.08          # fracción de negativos de train que se usa por época
BATCH, EPOCAS, PACIENCIA = 256, 40, 6
EPOCAS = int(__import__("os").environ.get("EPOCAS", EPOCAS))
SEMILLA = int(__import__("os").environ.get("SEMILLA", 42))


class Lotes(tf.keras.utils.PyDataset):
    """Arma los lotes recortando parches al vuelo (el cubo entra en memoria,
    los ~700 mil parches no).

    Con `tasa_neg`, en cada época se usan todos los positivos y se sortea
    OTRA muestra de negativos: a lo largo del entrenamiento la red ve casi
    todos los negativos sin que cada época sea enorme.
    """

    def __init__(self, recortador: P.Recortador, idx: np.ndarray,
                 y: np.ndarray, barajar: bool, tasa_neg: float | None = None,
                 semilla: int = 0, **kw) -> None:
        super().__init__(**kw)
        self.rec, self.idx_todo, self.y_todo = recortador, idx, y
        self.barajar, self.tasa_neg = barajar, tasa_neg
        self.rng = np.random.default_rng(semilla)
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.idx) / BATCH))

    def __getitem__(self, i: int):
        sel = self.orden[i * BATCH:(i + 1) * BATCH]
        x, mes = self.rec(self.idx[sel])
        return (x, mes), self.y[sel].astype(np.float32)

    def on_epoch_end(self) -> None:
        if self.tasa_neg is None:
            self.idx, self.y = self.idx_todo, self.y_todo
        else:
            # Cantidad FIJA de negativos por época: Keras toma la cantidad de
            # lotes de la primera época y corta el entrenamiento si una época
            # posterior trae menos (error que tenía la primera versión).
            pos = np.nonzero(self.y_todo == 1)[0]
            neg = np.nonzero(self.y_todo == 0)[0]
            k = int(round(self.tasa_neg * len(neg)))
            sel = np.concatenate([pos, self.rng.choice(neg, k, replace=False)])
            self.idx, self.y = self.idx_todo[sel], self.y_todo[sel]
        self.orden = np.arange(len(self.idx))
        if self.barajar:
            self.rng.shuffle(self.orden)


def bloque_cnn(canales: int) -> tf.keras.Model:
    """CNN chica para un mes: (15, 15, C) -> vector de 64.

    Chica a propósito: ~1.000 positivos por año de train no alcanzan para
    una red grande (en actores, la CNN de 1,2 M de parámetros desde cero no
    aprendió emoción).
    """
    ent = tf.keras.Input((LADO, LADO, canales))
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(ent)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)                                   # 15 -> 7
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)                                   # 7 -> 3
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    # El centro importa más que el resto: además del promedio global se toma
    # el valor de la celda central de la entrada.
    gap = layers.GlobalAveragePooling2D()(x)
    centro = layers.Lambda(lambda t: t[:, LADO // 2, LADO // 2, :])(ent)
    return tf.keras.Model(ent, layers.Concatenate()([gap, centro]),
                          name="cnn_por_mes")


def construir(nombre: str, canales: int, desenrollar: bool = False
              ) -> tf.keras.Model:
    """Arma la variante pedida. Todas terminan igual: densa 32 + sigmoide,
    con el mes a predecir (seno, coseno) concatenado antes.

    `desenrollar=True` escribe la LSTM como 6 pasos explícitos (mismos pesos,
    mismo resultado); hace falta para exportarla a TensorFlow Lite.
    """
    ent = tf.keras.Input((HISTORIA, LADO, LADO, canales), name="parches")
    mes = tf.keras.Input((2,), name="mes")
    if nombre == "cnn_lstm":
        seq = layers.TimeDistributed(bloque_cnn(canales))(ent)  # (B, 6, 64+C)
        seq = layers.Dropout(0.3)(seq)
        z = layers.LSTM(32, unroll=desenrollar)(seq)
    elif nombre == "cnn":
        ultimo = layers.Lambda(lambda t: t[:, -1])(ent)          # (B,15,15,C)
        z = bloque_cnn(canales)(ultimo)
    elif nombre == "lstm":
        centro = layers.Lambda(lambda t: t[:, :, LADO // 2, LADO // 2, :])(ent)
        prom = layers.Lambda(lambda t: tf.reduce_mean(t, axis=[2, 3]))(ent)
        seq = layers.Concatenate()([centro, prom])               # (B, 6, 2C)
        z = layers.LSTM(32, unroll=desenrollar)(seq)
    else:
        raise ValueError(nombre)
    z = layers.Dropout(0.3)(z)
    z = layers.Concatenate()([z, mes])
    z = layers.Dense(32, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4))(z)
    sal = layers.Dense(1, activation="sigmoid")(z)
    return tf.keras.Model([ent, mes], sal, name=nombre)


def corregir(p: np.ndarray, tasa_neg: float) -> np.ndarray:
    """Lleva la probabilidad del entrenamiento submuestreado a la real.

    Si se conservó una fracción q de los negativos, las chances (odds) que
    aprende la red están multiplicadas por 1/q. Se deshace:
        odds_real = q * odds_red   ->   p_real = q p / (q p + 1 - p)
    """
    return tasa_neg * p / (tasa_neg * p + 1 - p)


def submuestrear(idx: np.ndarray, y: np.ndarray, tasa: float, semilla: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Todos los positivos + una fracción `tasa` de los negativos."""
    rng = np.random.default_rng(semilla)
    keep = (y == 1) | (rng.random(len(y)) < tasa)
    return idx[keep], y[keep]


def predecir(modelo: tf.keras.Model, rec: P.Recortador, idx: np.ndarray
             ) -> np.ndarray:
    """Predice sobre todas las muestras (sin submuestrear), por lotes."""
    lotes = Lotes(rec, idx, np.zeros(len(idx)), barajar=False)
    return modelo.predict(lotes, verbose=0).ravel()


def main(nombre: str) -> None:
    """Entrena una variante con la partición temporal y la evalúa."""
    tf.keras.utils.set_random_seed(SEMILLA)
    cubo = P.cargar_cubo(CARPETA, con_clima=CON_CLIMA)
    rec = P.Recortador(cubo, HISTORIA, LADO, clim=P.climatologia(cubo))
    canales = rec.canales
    part = {n: P.indices(cubo, a, HISTORIA) for n, a in
            (("train", P.ANIOS_TRAIN), ("val", P.ANIOS_VAL),
             ("test", P.ANIOS_TEST))}
    y = {n: P.etiquetas(cubo, i) for n, i in part.items()}

    iv, yv = submuestrear(part["val"], y["val"], TASA_NEG, SEMILLA + 1)
    print(f"{nombre}{SUFIJO} semilla {SEMILLA}: train {len(part['train']):,} "
          f"muestras ({y['train'].mean():.2%} positivos; por época todos los "
          f"positivos + {TASA_NEG:.0%} de negativos), val para frenar "
          f"{len(iv):,}")

    modelo = construir(nombre, canales)
    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                   loss="binary_crossentropy",
                   metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    print(f"Parámetros: {modelo.count_params():,}")
    ckpt = CARPETA / f"modelo_{nombre}{SUFIJO}_s{SEMILLA}.keras"
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max",
                                           patience=PACIENCIA,
                                           restore_best_weights=True),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc",
                                               mode="max", factor=0.5,
                                               patience=3, min_lr=1e-5),
          tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_pr_auc",
                                             mode="max", save_best_only=True)]
    t0 = time.time()
    hist = modelo.fit(Lotes(rec, part["train"], y["train"], barajar=True,
                            tasa_neg=TASA_NEG, semilla=SEMILLA),
                      validation_data=Lotes(rec, iv, yv, barajar=False),
                      epochs=EPOCAS, callbacks=cb, verbose=2)
    print(f"Entrenamiento: {(time.time() - t0) / 60:.1f} min")

    p = {n: corregir(predecir(modelo, rec, part[n]), TASA_NEG)
         for n in ("val", "test")}
    umbral = P.umbral_para_recall(y["val"], p["val"], recall=0.7)
    res = {"val": P.evaluar(y["val"], p["val"]),
           "test": P.evaluar(y["test"], p["test"], umbral),
           "parametros": int(modelo.count_params()),
           "epocas": len(hist.history["loss"]),
           "historia": {k: [float(v) for v in vs]
                        for k, vs in hist.history.items()}}
    r = res["test"]
    print(f"{nombre} PR-AUC test {r['pr_auc']:.3f} | ROC-AUC {r['roc_auc']:.3f}"
          f" | recall {r['recall']:.2f} con precisión {r['precision']:.2f}")
    base = f"{nombre}{SUFIJO}_s{SEMILLA}"
    (CARPETA / f"res_{base}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False))
    np.savez_compressed(CARPETA / f"pred_{base}.npz", **p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cnn_lstm")
