"""PatagonIA · IA 2 — funciones compartidas por los notebooks 03 a 06.

Concentra en un solo lugar lo que tiene que ser idéntico en todos los modelos:
cómo se arma el cubo de datos, qué celdas y meses entran en cada partición,
cómo se recortan los parches y cómo se mide. Si esto difiriera entre modelos,
las comparaciones no serían justas.

Notación de formas:
    T meses, H filas (norte -> sur), W columnas (oeste -> este), C canales.
    Un parche es (historia, lado, lado, C): los últimos `historia` meses de un
    recuadro de `lado` x `lado` celdas centrado en la celda a predecir.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)

LAT_MIN, LAT_MAX = -56.0, -38.0
LON_MIN, LON_MAX = -76.0, -62.0
RES = 0.1
ANIO_INI = 2012

# Partición temporal principal: se entrena con el pasado y se evalúa en años
# que el modelo nunca vio (el uso real: pronosticar la temporada que viene).
# Con datos hasta noviembre de 2026: 10 años de entrenamiento, 2 de
# validación y casi 3 de test (2024 a 2026-11), que es lo más parecido al uso
# real: pronosticar los meses más recientes con un modelo entrenado antes.
ANIOS_TRAIN = tuple(range(2012, 2022))
ANIOS_VAL = (2022, 2023)
ANIOS_TEST = (2024, 2025, 2026)


@dataclass
class Cubo:
    """Todos los datos en la grilla, listos para recortar parches.

    Attributes:
        dinamico: (T, H, W, Cd) canales que cambian mes a mes, ya normalizados.
        estatico: (H, W, Ce) canales fijos (tierra, elevación...), normalizados.
        focos: (T, H, W) cantidad de focos, sin normalizar (para la etiqueta).
        etiqueta: (H, W) celdas que se predicen (Argentina sin flaring).
        meses: (T,) etiquetas 'AAAA-MM'.
        nombres_dinamico: nombre de cada canal dinámico.
        nombres_estatico: nombre de cada canal estático.
    """

    dinamico: np.ndarray
    estatico: np.ndarray
    focos: np.ndarray
    etiqueta: np.ndarray
    meses: np.ndarray
    nombres_dinamico: list[str]
    nombres_estatico: list[str]

    @property
    def anio(self) -> np.ndarray:
        """Año de cada mes, forma (T,)."""
        return np.array([int(m[:4]) for m in self.meses])

    @property
    def mes(self) -> np.ndarray:
        """Mes del año (1-12) de cada mes, forma (T,)."""
        return np.array([int(m[5:]) for m in self.meses])


def _normalizar(x: np.ndarray, en_train: np.ndarray, valido: np.ndarray
                ) -> np.ndarray:
    """Estandariza con media y desvío calculados SOLO en meses de train y tierra.

    Usar estadísticas de val o test filtraría información del futuro.
    """
    ref = x[en_train][:, valido]
    media, desvio = np.nanmean(ref), np.nanstd(ref) + 1e-6
    z = (x - media) / desvio
    return np.nan_to_num(z, nan=0.0).astype(np.float32)


def cargar_cubo(carpeta: Path | str, con_clima: bool | str = True) -> Cubo:
    """Arma el cubo a partir de las salidas de los pasos 1, 2 y 2b.

    Args:
        carpeta: Carpeta con focos_mensuales.npz, mascara_argentina.npz y,
            si `con_clima`, clima_mensual.npz.
        con_clima: False = solo fuego; True o "crudo" = clima tal cual;
            "anom" = clima como ANOMALÍA (valor del mes menos el promedio de
            esa celda en ese mes del año, calculado en train). La anomalía
            saca la "huella" fija de cada lugar (el oeste siempre es más
            húmedo) y deja solo cuánto se aparta este año de lo normal.

    Returns:
        El cubo completo.
    """
    carpeta = Path(carpeta)
    f = np.load(carpeta / "focos_mensuales.npz")
    m = np.load(carpeta / "mascara_argentina.npz")
    focos = f["focos"].astype(np.float32)
    meses = f["meses"]
    tierra = m["tierra"]
    etiqueta = m["argentina"] & ~f["excluir"]
    anio = np.array([int(x[:4]) for x in meses])
    en_train = np.isin(anio, ANIOS_TRAIN)

    # Canal de fuego: log(1 + focos) comprime los meses extremos (hasta 682).
    din = [_normalizar(np.log1p(focos) * tierra, en_train, tierra)]
    nombres_din = ["focos_log"]
    est = [tierra.astype(np.float32)]
    nombres_est = ["tierra"]

    if con_clima:
        c = np.load(carpeta / "clima_mensual.npz")
        mes = np.array([int(x[5:]) for x in meses])
        for i, nombre in enumerate(c["variables"]):
            v = c["clima"][..., i].astype(np.float32)
            if con_clima == "anom":
                normal = np.stack([v[en_train & (mes == m)].mean(axis=0)
                                   for m in range(1, 13)])
                v = v - normal[mes - 1]
            din.append(_normalizar(v, en_train, tierra))
            nombres_din.append(str(nombre))
        elev = c["elevacion"].astype(np.float32)
        elev = np.where(tierra, elev, np.nan)
        elev = (elev - np.nanmean(elev)) / np.nanstd(elev)
        est.append(np.nan_to_num(elev, nan=0.0).astype(np.float32))
        nombres_est.append("elevacion")

    return Cubo(dinamico=np.stack(din, axis=-1),
                estatico=np.stack(est, axis=-1),
                focos=focos, etiqueta=etiqueta, meses=meses,
                nombres_dinamico=nombres_din, nombres_estatico=nombres_est)


def indices(cubo: Cubo, anios_objetivo: tuple[int, ...], historia: int = 6,
            horizonte: int = 1, celdas: np.ndarray | None = None
            ) -> np.ndarray:
    """Lista de muestras (t, fila, col): se mira hasta el mes t y se predice t+h.

    Args:
        cubo: Datos.
        anios_objetivo: Años del mes a PREDECIR que entran en esta partición.
        historia: Meses de entrada (t-historia+1 ... t).
        horizonte: Cuántos meses adelante se predice.
        celdas: Máscara (H, W) opcional para restringir celdas (partición
            espacial). Por defecto, todas las celdas de etiqueta.

    Returns:
        Arreglo (N, 3) de enteros.
    """
    mascara = cubo.etiqueta if celdas is None else (cubo.etiqueta & celdas)
    filas, cols = np.nonzero(mascara)
    t_obj = np.nonzero(np.isin(cubo.anio, anios_objetivo))[0]
    t_fin = t_obj - horizonte
    t_fin = t_fin[t_fin - historia + 1 >= 0]
    tt = np.repeat(t_fin, len(filas))
    ff = np.tile(filas, len(t_fin))
    cc = np.tile(cols, len(t_fin))
    return np.column_stack([tt, ff, cc]).astype(np.int32)


def etiquetas(cubo: Cubo, idx: np.ndarray, horizonte: int = 1) -> np.ndarray:
    """1 si hubo al menos un foco en la celda en el mes t + horizonte."""
    return (cubo.focos[idx[:, 0] + horizonte, idx[:, 1], idx[:, 2]] > 0
            ).astype(np.int8)


class Recortador:
    """Recorta parches (historia, lado, lado, C) sin copiar el cubo entero.

    Se rellena el borde con ceros (mar / fuera de la grilla) para que las
    celdas del borde también tengan un parche completo.
    """

    def __init__(self, cubo: Cubo, historia: int = 6, lado: int = 15,
                 horizonte: int = 1, clim: np.ndarray | None = None) -> None:
        self.historia, self.lado, self.r = historia, lado, lado // 2
        self.horizonte = horizonte
        r = self.r
        self.din = np.pad(cubo.dinamico, ((0, 0), (r, r), (r, r), (0, 0)))
        self.est = np.pad(cubo.estatico, ((r, r), (r, r), (0, 0)))
        self.mes = cubo.mes
        # Climatología del mes a predecir (calculada con años de train): le da
        # a la red la misma "historia del lugar" que tienen las líneas de base.
        self.clim = None if clim is None else np.pad(clim, ((0, 0), (r, r),
                                                            (r, r)))

    @property
    def canales(self) -> int:
        """Cantidad de canales de cada parche."""
        return (self.din.shape[-1] + self.est.shape[-1]
                + (0 if self.clim is None else 1))

    def __call__(self, idx: np.ndarray, mes_objetivo: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve (parches, mes_objetivo) para un lote de muestras.

        `mes_objetivo` (1-12) solo hace falta para pronosticar más allá del
        último mes con datos; si no, se deduce de t + horizonte.

        Returns:
            parches: (B, historia, lado, lado, Cd + Ce [+1]), float32. Los
                canales estáticos (y la climatología) se repiten en cada mes.
            mes_objetivo: (B, 2) seno y coseno del mes a predecir.
        """
        h, lado = self.historia, self.lado
        dt = np.arange(-h + 1, 1)
        d = np.arange(lado)
        t = idx[:, 0][:, None] + dt[None, :]                       # (B, h)
        f = idx[:, 1][:, None] + d[None, :]                        # (B, lado)
        c = idx[:, 2][:, None] + d[None, :]
        din = self.din[t[:, :, None, None], f[:, None, :, None],
                       c[:, None, None, :]]                        # (B,h,L,L,Cd)
        est = self.est[f[:, :, None], c[:, None, :]]               # (B,L,L,Ce)
        m = (self.mes[idx[:, 0] + self.horizonte] if mes_objetivo is None
             else np.broadcast_to(np.asarray(mes_objetivo), (len(idx),)))
        if self.clim is not None:
            cl = self.clim[(m - 1)[:, None, None], f[:, :, None],
                           c[:, None, :]]                          # (B,L,L)
            est = np.concatenate([est, cl[..., None]], axis=-1)
        est = np.broadcast_to(est[:, None], din.shape[:4] + est.shape[-1:])
        x = np.concatenate([din, est], axis=-1).astype(np.float32)
        ang = 2 * np.pi * (m - 1) / 12
        return x, np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32)


def climatologia(cubo: Cubo, anios: tuple[int, ...] = ANIOS_TRAIN
                 ) -> np.ndarray:
    """Frecuencia de foco de cada celda en cada mes del año, solo con `anios`.

    Returns:
        (12, H, W): probabilidad histórica de foco en el mes m (índice m-1).
    """
    sel = np.isin(cubo.anio, anios)
    hubo = cubo.focos[sel] > 0
    meses = cubo.mes[sel]
    return np.stack([hubo[meses == m].mean(axis=0) for m in range(1, 13)])


def bloques_espaciales(cubo: Cubo, n_folds: int = 5, tam: float = 2.0,
                       semilla: int = 42) -> np.ndarray:
    """Asigna cada celda a un fold según su bloque de `tam` x `tam` grados.

    Para medir si el modelo funciona en zonas que nunca vio: todas las celdas
    de un bloque caen en el mismo fold.

    Returns:
        (H, W) con el número de fold (0 .. n_folds-1); -1 en bloques sin
        celdas de etiqueta.
    """
    alto, ancho = cubo.etiqueta.shape
    k = round(tam / RES)
    bf, bc = np.arange(alto) // k, np.arange(ancho) // k
    ids = bf[:, None] * (bc.max() + 1) + bc[None, :]
    # Reparto equilibrado: los bloques con celdas de etiqueta se ordenan de
    # mayor a menor (con desempate al azar) y cada uno va al fold más liviano.
    tam_bloque = np.bincount(ids[cubo.etiqueta], minlength=ids.max() + 1)
    rng = np.random.default_rng(semilla)
    orden = sorted(np.nonzero(tam_bloque)[0],
                   key=lambda b: (-tam_bloque[b], rng.random()))
    carga = np.zeros(n_folds)
    asignacion = np.full(ids.max() + 1, -1)
    for b in orden:
        fold = int(np.argmin(carga))
        asignacion[b] = fold
        carga[fold] += tam_bloque[b]
    return asignacion[ids]


def evaluar(y: np.ndarray, p: np.ndarray, umbral: float | None = None
            ) -> dict[str, float]:
    """Métricas para un evento raro.

    - PR-AUC (average precision): la principal. El azar vale la tasa de
      positivos, no 0,5 como en la ROC-AUC.
    - ROC-AUC: se reporta, pero con 99 % de negativos se ve optimista.
    - Brier: error cuadrático de la probabilidad (calibración).
    - Precisión, recall y F1 con `umbral` (elegido en validación).
    """
    out = {"pr_auc": float(average_precision_score(y, p)),
           "roc_auc": float(roc_auc_score(y, p)),
           "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
           "tasa_pos": float(y.mean())}
    if umbral is not None:
        pred = p >= umbral
        tp = float((pred & (y == 1)).sum())
        prec = tp / max(pred.sum(), 1)
        rec = tp / max((y == 1).sum(), 1)
        out.update(umbral=float(umbral), precision=prec, recall=rec,
                   f1=2 * prec * rec / max(prec + rec, 1e-9))
    return out


def umbral_para_recall(y: np.ndarray, p: np.ndarray, recall: float = 0.7
                       ) -> float:
    """Mayor umbral que alcanza al menos `recall` (criterio de IA 1:
    un incendio no anticipado cuesta más que una falsa alarma)."""
    prec, rec, umb = precision_recall_curve(y, p)
    ok = np.nonzero(rec[:-1] >= recall)[0]
    return float(umb[ok[-1]]) if len(ok) else float(umb[0])
