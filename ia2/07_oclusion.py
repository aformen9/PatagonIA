"""PatagonIA · IA 2 — Paso 7: qué mira la CNN (oclusión).

No reentrena nada: carga la CNN de la app y le "tapa" partes de la entrada
para ver cuánto cambia el pronóstico.

1. Ablación en todo el test: PR-AUC de la red cuando se le borra (se reemplaza
   por "sin focos" o por un valor constante) una parte de la entrada:
   los focos o la climatología de la vecindad (el recuadro menos la celda
   central), de la celda central o de todo el recuadro. Los focos se
   reemplazan por "sin focos" y la climatología por su promedio.
   Si borrar algo baja mucho la PR-AUC, la red lo usa.
2. Mapas de oclusión para tres zonas del pronóstico vigente (la de más riesgo
   del noreste agrícola, de la cordillera y de la estepa santacruceña): se
   borra el foco de cada celda del recuadro de a una y se mide cuánto baja el
   riesgo. Muestra qué focos vecinos sostienen cada pronóstico.

Salidas: salida/oclusion.json y salida/figuras/oclusion.png
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402

S = Path("salida")
CORRIDA = "cnn_solo_fuego_s42"          # el modelo de la app
HISTORIA, LADO, TASA_NEG = 6, 15, 0.08
C = LADO // 2
CANAL_FOCOS, CANAL_CLIM = 0, 2          # focos (log, normalizado), tierra, climatología


def cargar_modelo(canales: int):
    """Arma la CNN con el código de 04_redes.py y carga los pesos."""
    spec = importlib.util.spec_from_file_location("redes", "04_redes.py")
    redes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(redes)
    modelo = redes.construir("cnn", canales)
    modelo.load_weights(S / f"modelo_{CORRIDA}.keras")
    return modelo


def predecir(modelo, x: np.ndarray, mes: np.ndarray) -> np.ndarray:
    """Probabilidad corregida al desbalance real."""
    p = modelo.predict([x, mes], batch_size=4096, verbose=0).ravel()
    return TASA_NEG * p / (TASA_NEG * p + 1 - p)


def main() -> None:
    cubo = P.cargar_cubo(S, con_clima=False)
    rec = P.Recortador(cubo, HISTORIA, LADO, clim=P.climatologia(cubo))
    modelo = cargar_modelo(rec.canales)
    sin_fuego = float(cubo.dinamico[..., CANAL_FOCOS][:, cubo.etiqueta].min())

    # ---------- 1. Ablación en test (último mes: es lo único que mira la CNN)
    idx = P.indices(cubo, P.ANIOS_TEST, HISTORIA)
    y = P.etiquetas(cubo, idx)
    clim_media = float(P.climatologia(cubo)[:, cubo.etiqueta].mean())
    # Cada variante: (canal, qué se borra). "vecindad" = todo el recuadro
    # menos la celda central; "centro" = solo la celda central.
    variantes = {"completa": [],
                 "sin focos vecinos": [(CANAL_FOCOS, "vecindad")],
                 "sin climatología vecina": [(CANAL_CLIM, "vecindad")],
                 "sin ninguna vecindad": [(CANAL_FOCOS, "vecindad"), (CANAL_CLIM, "vecindad")],
                 "sin foco de la celda": [(CANAL_FOCOS, "centro")],
                 "sin climatología de la celda": [(CANAL_CLIM, "centro")],
                 "sin ningún foco": [(CANAL_FOCOS, "todo")],
                 "sin climatología": [(CANAL_CLIM, "todo")]}
    neutro = {CANAL_FOCOS: sin_fuego, CANAL_CLIM: clim_media}
    probs = {k: [] for k in variantes}
    for i in range(0, len(idx), 20000):
        x, mes = rec(idx[i:i + 20000])
        for nombre, borrar in variantes.items():
            xv = x.copy()
            for canal, que in borrar:
                centro = xv[:, -1, C, C, canal].copy()
                if que in ("vecindad", "todo"):
                    xv[:, -1, :, :, canal] = neutro[canal]
                if que == "vecindad":
                    xv[:, -1, C, C, canal] = centro
                if que == "centro":
                    xv[:, -1, C, C, canal] = neutro[canal]
            probs[nombre].append(predecir(modelo, xv, mes))
    ablacion = {k: float(average_precision_score(y, np.concatenate(v)))
                for k, v in probs.items()}
    for k, v in ablacion.items():
        print(f"{k:30s} PR-AUC {v:.3f}")

    # ---------- 2. Oclusión en el pronóstico vigente
    riesgo = np.load(Path("app/modelo/riesgo_actual.npz"))
    prob, mes_obj = riesgo["prob"], int(str(riesgo["mes"])[5:])
    filas, cols = np.nonzero(cubo.etiqueta)
    lat = P.LAT_MAX - P.RES * (filas + .5)
    lon = P.LON_MIN + P.RES * (cols + .5)
    zonas = {"Noreste agrícola": (lat > -41.5) & (lon > -66),
             "Cordillera (Chubut y Río Negro)": (lon < -70.5) & (lat > -46.5),
             "Estepa santacruceña": (lat < -46.5) & (lon > -70.5)}
    t_fin = len(cubo.meses) - 1
    elegidas = []
    for nombre, m in zonas.items():
        k = np.nanargmax(np.where(m, prob[filas, cols], -1))
        elegidas.append((nombre, int(filas[k]), int(cols[k])))

    fig, ax = plt.subplots(len(elegidas), 3, figsize=(10, 3.2 * len(elegidas)),
                           constrained_layout=True)
    detalle = []
    for r, (nombre, f, c) in enumerate(elegidas):
        x, mes = rec(np.array([[t_fin, f, c]]), mes_objetivo=mes_obj)
        base = float(predecir(modelo, x, mes)[0])
        lotes = np.repeat(x, LADO * LADO, axis=0)
        for k in range(LADO * LADO):
            lotes[k, -1, k // LADO, k % LADO, CANAL_FOCOS] = sin_fuego
        caida = (base - predecir(modelo, lotes, np.repeat(mes, len(lotes), 0))
                 ).reshape(LADO, LADO)
        focos = cubo.focos[t_fin, f - C:f + C + 1, c - C:c + C + 1]
        clim = P.climatologia(cubo)[mes_obj - 1, f - C:f + C + 1, c - C:c + C + 1]
        paneles = [(np.log1p(focos), "inferno", f"Focos de {cubo.meses[t_fin]} (log)"),
                   (clim, "Greys", "Climatología del mes"),
                   (caida * 100, "RdBu_r", "Caída del riesgo al borrar cada foco (p. p.)")]
        for j, (img, cmap, tit) in enumerate(paneles):
            a = ax[r, j]
            lim = np.abs(img).max() or 1
            im = a.imshow(img, cmap=cmap, vmin=-lim if j == 2 else 0, vmax=lim)
            a.plot(C, C, marker="s", ms=9, mfc="none", mec="#00C2FF", mew=1.6)
            a.set_xticks([]); a.set_yticks([])
            a.set_title(tit if r == 0 else "", fontsize=9)
            fig.colorbar(im, ax=a, shrink=.75)
        ax[r, 0].set_ylabel(f"{nombre}\nriesgo {base:.1%}", fontsize=9)
        detalle.append({"zona": nombre, "fila": f, "col": c, "riesgo": base,
                        "caida_max_pp": float(caida.max() * 100),
                        "caida_total_pp": float(caida.clip(0).sum() * 100),
                        "focos_en_recuadro": int((focos > 0).sum())})
    fig.suptitle("Oclusión: el recuadro de 15 × 15 zonas que ve la CNN (centro marcado)",
                 fontsize=10)
    (S / "figuras").mkdir(exist_ok=True)
    fig.savefig(S / "figuras" / "oclusion.png", dpi=150)
    (S / "oclusion.json").write_text(json.dumps(
        {"ablacion": ablacion, "zonas": detalle}, indent=2, ensure_ascii=False))
    for d in detalle:
        print(d)
    print("Guardado: salida/oclusion.json y salida/figuras/oclusion.png")


if __name__ == "__main__":
    main()
