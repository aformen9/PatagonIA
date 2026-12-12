"""Tests de las piezas que, si fallan en silencio, invalidan los resultados.

Correr:  pytest -q tests
Usan solo las salidas del paso 1 y 2b (focos y máscara), que son chicas.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "app"))
import patagonia as P  # noqa: E402

S = RAIZ / "salida"


@pytest.fixture(scope="module")
def cubo() -> P.Cubo:
    return P.cargar_cubo(S, con_clima=False)


def test_particiones_no_se_pisan(cubo):
    """Ningún mes a predecir aparece en dos particiones (sin fuga temporal)."""
    meses = {}
    for n, a in (("train", P.ANIOS_TRAIN), ("val", P.ANIOS_VAL),
                 ("test", P.ANIOS_TEST)):
        i = P.indices(cubo, a)
        meses[n] = set(i[:, 0] + 1)
    assert not meses["train"] & meses["val"]
    assert not meses["train"] & meses["test"]
    assert not meses["val"] & meses["test"]


def test_la_entrada_no_ve_el_mes_a_predecir(cubo):
    """El último mes del parche es t; la etiqueta es t+1."""
    rec = P.Recortador(cubo, historia=6, lado=15)
    i = P.indices(cubo, P.ANIOS_TEST)[:50]
    x, _ = rec(i)
    ultimo = cubo.dinamico[i[:, 0], i[:, 1], i[:, 2], 0]
    assert np.allclose(x[:, -1, 7, 7, 0], ultimo)


def test_etiquetas_solo_en_argentina_sin_flaring(cubo):
    f = np.load(S / "focos_mensuales.npz")
    m = np.load(S / "mascara_argentina.npz")
    assert not (cubo.etiqueta & f["excluir"]).any()
    assert not (cubo.etiqueta & ~m["argentina"]).any()


def test_climatologia_solo_con_train(cubo):
    """Cambiar los focos de test no cambia la climatología."""
    clim = P.climatologia(cubo)
    otro = P.Cubo(**{**cubo.__dict__, "focos": cubo.focos.copy()})
    otro.focos[np.isin(cubo.anio, P.ANIOS_TEST)] = 999
    assert np.array_equal(clim, P.climatologia(otro))


def test_bloques_espaciales_equilibrados(cubo):
    b = P.bloques_espaciales(cubo)
    n = np.bincount(b[cubo.etiqueta])
    assert len(n) == 5 and n.max() / n.min() < 1.05


def test_evaluar_azar():
    """Con puntajes al azar, la PR-AUC ronda la tasa de positivos."""
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.01).astype(int)
    r = P.evaluar(y, rng.random(len(y)))
    assert abs(r["pr_auc"] - 0.01) < 0.005
    assert abs(r["roc_auc"] - 0.5) < 0.02


def test_alertas_clasifica_y_filtra():
    """Un foco en celda de riesgo alto es ALARMA; flaring y Chile se descartan."""
    import alertas
    prob = np.zeros((180, 140), dtype=np.float32)
    etiqueta = np.zeros((180, 140), dtype=bool)
    etiqueta[50, 40] = etiqueta[60, 60] = True     # dos celdas argentinas
    prob[50, 40] = 0.4
    riesgo = {"prob": prob, "etiqueta": etiqueta, "umbral": 0.1}
    lat = lambda f: -38 - 0.1 * (f + 0.5)  # noqa: E731
    lon = lambda c: -76 + 0.1 * (c + 0.5)  # noqa: E731
    csv = ("latitude,longitude,acq_date,acq_time,confidence\n"
           f"{lat(50)},{lon(40)},2026-12-01,0412,n\n"     # alarma
           f"{lat(60)},{lon(60)},2026-12-01,0412,h\n"     # aviso
           "-38.5,-68.5,2026-12-01,0412,n\n"              # flaring
           f"{lat(70)},{lon(5)},2026-12-01,0412,n\n")     # fuera de etiqueta
    df = alertas.ubicar(pd.read_csv(io.StringIO(csv)), riesgo)
    assert list(df.nivel) == ["ALARMA", "AVISO"]
    assert "ALARMA" in alertas.mensaje(df.iloc[0], "2026-12")


def test_localidad_mas_cercana():
    """Un punto en Esquel se nombra Esquel y queda a pocos km."""
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
    from localidades import mas_cercana
    nombre, prov, km = mas_cercana(np.array([-42.92]), np.array([-71.31]))
    assert nombre[0] == "Esquel" and prov[0] == "Chubut" and km[0] < 3


def test_explicacion_por_que():
    """El porqué cuenta bien los vecinos del recuadro y arma la frase."""
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
    from explicacion import _suma_ventana, frase
    g = np.zeros((20, 20), dtype=bool)
    g[10, 10] = g[10, 12] = True
    s = _suma_ventana(g)
    # ventana de 15 × 15: la fila 3 todavía ve la 10, la fila 2 ya no
    assert s[10, 11] == 2 and s[3, 10] == 2 and s[2, 10] == 0
    texto = frase(vecinas=4, propia=False, anios=7, total=14, mes=12,
                  anios_rec=13)
    assert texto.startswith("El mes pasado hubo focos en 4 zonas")
    assert "diciembre hubo fuego acá 7 de 14 años (cerca, 13)" in texto
    assert frase(-1, False, 0, 14, 1, 0) == ("En enero no hubo fuego en la zona "
                                             "ni cerca desde 2012")


def test_seguimiento_mensual(tmp_path):
    """El seguimiento mide bien un mes y no duplica meses al reescribir."""
    import monitoreo as M
    prob = np.array([0.9, 0.5, 0.02, 0.01, 0.001])
    hubo = np.array([1, 0, 1, 0, 0])
    r = M.evaluar_mes(prob, hubo, umbral=0.015, clim=np.full(5, 0.1))
    assert r["positivos"] == 2 and r["celdas_alto"] == 3
    assert r["recall"] == 1.0 and abs(r["precision"] - 2 / 3) < 1e-9
    assert r["pr_auc_clim"] == pytest.approx(0.4)      # clim constante = azar
    sin = M.evaluar_mes(prob, np.zeros(5), umbral=0.015)
    assert np.isnan(sin["pr_auc"]) and np.isnan(sin["recall"])
    ruta = tmp_path / "m.csv"
    M.agregar([{"mes": "2027-01", "origen": "produccion", **r}], ruta)
    df = M.agregar([{"mes": "2027-01", "origen": "produccion", **sin}], ruta)
    assert len(df) == 1 and df.positivos.iloc[0] == 0
    assert M.satelite("2026-10") == "S-NPP" and M.satelite("2027-01") == "NOAA-20"
