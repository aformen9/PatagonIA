"""Números del dataset que cita el informe (salen de los datos, no a mano)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import patagonia as P  # noqa: E402

cubo = P.cargar_cubo(R / "salida", con_clima=False)
out = {"celdas_etiqueta": int(cubo.etiqueta.sum()), "meses": int(len(cubo.meses))}
for n, a in (("train", P.ANIOS_TRAIN), ("val", P.ANIOS_VAL), ("test", P.ANIOS_TEST)):
    i = P.indices(cubo, a)
    y = P.etiquetas(cubo, i)
    out[n] = {"n": int(len(i)), "pos": float(y.mean()), "n_pos": int(y.sum()),
              "desde": str(cubo.meses[i[:, 0].min() + 1]),
              "hasta": str(cubo.meses[i[:, 0].max() + 1])}
hubo = cubo.focos[:, cubo.etiqueta] > 0
out["celdas_con_fuego"] = int(hubo.any(axis=0).sum())
alguna = hubo[:, hubo.any(axis=0)]
a, b = alguna[:-1], alguna[1:]
out["persist_si"], out["persist_no"] = float(b[a].mean()), float(b[~a].mean())

f = np.load(R / "salida" / "focos_mensuales.npz")
out["celdas_fuentes_fijas_arg"] = int((f["fuentes_fijas"] & ~f["flaring"]
                                       & np.load(R / "salida" / "mascara_argentina.npz")["argentina"]).sum())
crudos = []
for ruta in (R / "data" / "fire_archive_SV-C2_775078.csv", R / "data" / "firms_2024_en_adelante.csv"):
    if ruta.exists():
        crudos.append(pd.read_csv(ruta, usecols=lambda c: c in {"latitude", "longitude", "acq_date", "acq_time", "type"}, low_memory=False))
d = pd.concat(crudos).drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"])
d = d[d.latitude.between(-56, -38, inclusive="left") & d.longitude.between(-76, -62, inclusive="left")
      & (d.acq_date >= "2012-01-01") & (d.acq_date <= "2026-11-30")]
out["det_total"] = int(len(d))
out["por_tipo"] = {str(k): int(v) for k, v in d["type"].value_counts(dropna=False).items()}
lat = P.LAT_MAX - P.RES * (P.indices(cubo, P.ANIOS_TEST)[:, 1] + 0.5)
lon = P.LON_MIN + P.RES * (P.indices(cubo, P.ANIOS_TEST)[:, 2] + 0.5)
it = P.indices(cubo, P.ANIOS_TEST)
yt = P.etiquetas(cubo, it)
ne = (lat > -41.5) & (lon > -66)
out["ne_pct_celdas"] = float(np.unique(it[ne][:, 1:], axis=0).shape[0] / cubo.etiqueta.sum())
out["ne_pct_focos"] = float(yt[ne].sum() / yt.sum())
(R / "salida" / "estadisticas.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
