"""Figura del pronóstico vigente (riesgo del mes siguiente al último dato)."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
z = np.load("app/modelo/riesgo_actual.npz")
f = np.load("salida/focos_mensuales.npz")
ext = [-76, -62, -56, -38]
fig, ax = plt.subplots(1, 2, figsize=(10, 6.2))
im = ax[0].imshow(z["prob"], extent=ext, cmap="YlOrRd", vmax=0.15)
fig.colorbar(im, ax=ax[0], shrink=.7, label="Probabilidad de foco")
alto = (z["prob"] >= float(z["umbral"])).astype(float)
ax[0].contour(np.flipud(alto), levels=[0.5], extent=ext, colors="k",
              linewidths=.4)
ax[0].set_title(f"Pronóstico de riesgo para {z['mes']}\n"
                "(contorno: riesgo alto, sobre el umbral)")
ax[1].imshow(np.where(z["etiqueta"], 1.0, np.nan), extent=ext, cmap="Greys",
             vmin=0, vmax=6)
n = f["focos"][-1]
ax[1].imshow(np.where(z["etiqueta"] & (n > 0), np.log1p(n), np.nan),
             extent=ext, cmap="inferno_r")
ax[1].set_title(f"Focos observados en {f['meses'][-1]} (VIIRS NOAA-20)")
for a in ax:
    a.set_xlabel("longitud")
    a.set_ylabel("latitud")
plt.tight_layout()
plt.savefig("salida/figuras/pronostico_vigente.png", dpi=130)
