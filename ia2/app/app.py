"""PatagonIA · app de riesgo de incendio y alertas (Streamlit).

Una página que se recorre de arriba abajo:
  1. Portada: dónde se concentra el riesgo del mes y cómo se compara con la
     historia.
  2. Tu zona: el usuario elige su localidad y ve su riesgo y su historia.
  3. Mapa de riesgo: superficie continua + ranking de zonas (centra el mapa).
  4. Cuándo se quema: juego de estacionalidad y serie 2012-2026.
  5. Provincia por provincia.
  6. Lo que mira la red: los últimos 6 meses que entran al modelo.
  7. Máquina del tiempo: pronóstico vs. focos reales en 2024-2026.
  8. Alertas: focos recientes, historial y el bot de Telegram.
  9. De IA 1 a IA 2: cómo creció el proyecto.
 10. Cómo funciona: método, validación y límites.

Correr desde la raíz del proyecto:  streamlit run app/app.py
Modo demo (focos simulados):        streamlit run app/demo_focos.py
Los datos de app/datos/ se generan con:  python app/preparar_datos.py
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image

from localidades import LOCALIDADES, mas_cercana
from superficie import degradado_css, superficie

AQUI = Path(__file__).parent
DATOS = AQUI / "datos"
LAT_MAX, LON_MIN, RES = -38.0, -76.0, 0.1
FLARING = [[-70.0, -39.5], [-62.0, -39.5], [-62.0, -38.0], [-70.0, -38.0]]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
MES_CORTO = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep",
             "oct", "nov", "dic"]
ROTULOS = {"Neuquén", "Choele Choel", "Viedma", "San Carlos de Bariloche",
           "Esquel", "Puerto Madryn", "Sarmiento", "Comodoro Rivadavia",
           "Perito Moreno", "Puerto Deseado", "Gobernador Gregores",
           "Puerto San Julián", "El Calafate", "Río Gallegos", "Río Grande",
           "Ushuaia"}
CORTOS = {"San Carlos de Bariloche": "Bariloche",
          "Puerto San Julián": "San Julián"}
CARACTERES = "".join(chr(i) for i in range(32, 127)) + "áéíóúÁÉÍÓÚñÑü"
NIVELES = [("Muy alto", 3.0), ("Alto", 1.0), ("Moderado", 1 / 3), ("Bajo", 0.0)]
COLOR_NIVEL = {"Muy alto": "#7F1D1D", "Alto": "#C2410C",
               "Moderado": "#D97706", "Bajo": "#A8A29E"}
TINTA, SUAVE, LINEA, ACENTO = "#1B1A17", "#6B645A", "#E4DED3", "#C2410C"
RADIO_KM = 30

st.set_page_config(page_title="PatagonIA · riesgo de incendio",
                   page_icon="🔥", layout="wide",
                   initial_sidebar_state="collapsed")

# El repo de PatagonIA tiene en la raíz el tema oscuro de la app de IA 1, y
# Streamlit Cloud lee la configuración desde ahí. Esta app fuerza su propio
# tema claro (el mismo de ia2/.streamlit/config.toml) y recarga una sola vez.
_TEMA = {"theme.base": "light", "theme.primaryColor": "#C2410C",
         "theme.backgroundColor": "#F7F4EE",
         "theme.secondaryBackgroundColor": "#EFE8DC",
         "theme.textColor": "#1B1A17", "theme.font": "sans serif"}
if any(st.get_option(k) != v for k, v in _TEMA.items()):
    for k, v in _TEMA.items():
        st._config.set_option(k, v)
    st.rerun()

# ------------------------------------------------------------------ estilos
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=Inter:wght@400;500;600;700&display=swap');
:root {
  --papel: #F7F4EE; --blanco: #FFFFFF; --linea: #E4DED3; --tinta: #1B1A17;
  --suave: #6B645A; --acento: #C2410C; --bordo: #7F1D1D; --arena: #EFE8DC;
}
html, body, [class*="css"], .stMarkdown, button, input {
  font-family: 'Inter', system-ui, sans-serif;
}
header[data-testid="stHeader"], footer, #MainMenu,
div[data-testid="stToolbar"], div[data-testid="stDecoration"] {display: none !important;}
.block-container {padding: 0 2.6rem 3rem; max-width: 1440px;}
@media (max-width: 700px) {.block-container {padding: 0 1rem 2rem;}}
html {scroll-behavior: smooth;}

@keyframes subir {from {opacity: 0; transform: translateY(14px);}
                  to {opacity: 1; transform: none;}}
@keyframes latido {0% {box-shadow: 0 0 0 0 rgba(194,65,12,.55);}
                   70% {box-shadow: 0 0 0 10px rgba(194,65,12,0);}
                   100% {box-shadow: 0 0 0 0 rgba(194,65,12,0);}}
@keyframes llenar {from {width: 0;}}
.aparece {animation: subir .7s cubic-bezier(.2,.7,.2,1) both;}
.d1 {animation-delay: .08s;} .d2 {animation-delay: .16s;}
.d3 {animation-delay: .24s;} .d4 {animation-delay: .32s;}

@media (max-width: 700px) {.nav {position: static !important;}}
.nav {display: flex; justify-content: space-between; align-items: center;
      padding: 1rem 0; border-bottom: 1px solid var(--linea); gap: 1rem;
      flex-wrap: wrap; position: sticky; top: 0; z-index: 50;
      background: rgba(247,244,238,.92); backdrop-filter: blur(6px);}
.marca {font-family: 'Fraunces', serif; font-size: 1.45rem; font-weight: 650;
        color: var(--tinta); letter-spacing: -.01em;}
.marca b {color: var(--acento); font-weight: 650;}
.nav-links {display: flex; gap: 1.2rem; font-size: .88rem; flex-wrap: wrap;}
.nav-links a {color: var(--suave); text-decoration: none;
              border-bottom: 1px solid transparent; transition: .2s;}
.nav-links a:hover {color: var(--tinta); border-color: var(--acento);}
.vivo {display: inline-flex; align-items: center; gap: .45rem;
       font-size: .8rem; color: var(--suave);}
.vivo i {width: 8px; height: 8px; border-radius: 50%;
         background: var(--acento); animation: latido 2s infinite;}
.franja {background: #FFF4E5; border: 1px solid #F5D9B5; color: #7C2D12;
         border-radius: 8px; padding: .5rem .85rem; font-size: .84rem;
         margin: .9rem 0 0;}

.hero {display: grid; grid-template-columns: 1.55fr 1fr; gap: 2.6rem;
       padding: 2.6rem 0 1.4rem; align-items: end;}
@media (max-width: 900px) {.hero {grid-template-columns: 1fr; gap: 1.4rem;}}
.antetitulo {color: var(--acento); font-weight: 650; font-size: .78rem;
             letter-spacing: .14em; text-transform: uppercase;}
.hero h1 {font-family: 'Fraunces', serif; font-weight: 500;
          font-size: clamp(2rem, 4.2vw, 3.5rem); line-height: 1.06;
          letter-spacing: -.02em; color: var(--tinta); margin: .5rem 0 .9rem;
          padding: 0;}
.hero h1 em {font-style: normal; color: var(--acento);}
.bajada {font-size: 1.08rem; line-height: 1.6; color: #3F3A33; margin: 0;}
.contraste {background: var(--blanco); border: 1px solid var(--linea);
            border-radius: 6px; padding: 1.1rem 1.2rem;}
.contraste .rot {font-size: .74rem; text-transform: uppercase;
                 letter-spacing: .1em; color: var(--suave); font-weight: 650;}
.fila-barra {display: grid; grid-template-columns: 7.5rem 1fr 3rem;
             align-items: center; gap: .6rem; margin-top: .65rem;
             font-size: .86rem; color: #3F3A33;}
.fila-barra .b {height: 10px; background: var(--arena); border-radius: 2px;
                overflow: hidden;}
.fila-barra .b span {display: block; height: 100%;
                     animation: llenar 1.1s cubic-bezier(.2,.7,.2,1) both;}
.fila-barra .v {text-align: right; font-variant-numeric: tabular-nums;
                font-weight: 600; color: var(--tinta);}
.contraste p {font-size: .84rem; color: var(--suave); margin: .8rem 0 0;
              line-height: 1.45;}

.cifras {display: grid; grid-template-columns: repeat(4, 1fr); gap: 0;
         border-top: 1px solid var(--linea); border-bottom: 1px solid var(--linea);
         margin: .6rem 0 0;}
@media (max-width: 900px) {.cifras {grid-template-columns: repeat(2, 1fr);}}
.cifra {padding: 1rem 1.1rem 1rem 0;}
.cifra + .cifra {border-left: 1px solid var(--linea); padding-left: 1.1rem;}
.cifra .n {font-family: 'Fraunces', serif; font-size: 2.1rem;
           color: var(--tinta); line-height: 1;}
.cifra .t {color: var(--suave); font-size: .82rem; margin-top: .35rem;
           line-height: 1.35;}

.seccion {padding-top: 3.2rem; scroll-margin-top: 4.5rem;}
.num {font-family: 'Fraunces', serif; color: var(--acento); font-size: .95rem;}
.seccion h2 {font-family: 'Fraunces', serif; font-weight: 500;
             font-size: clamp(1.6rem, 2.6vw, 2.15rem); color: var(--tinta);
             margin: .15rem 0 .35rem; padding: 0; letter-spacing: -.01em;}
.seccion p.sub {color: var(--suave); margin: 0 0 1.1rem; max-width: 780px;
                line-height: 1.55;}

.leyenda {font-size: .8rem; color: var(--suave); margin: 0 0 .5rem;}
.barra {width: min(420px, 100%); height: 10px; border-radius: 2px;}
.marcas {position: relative; width: min(420px, 100%); height: 1.1rem;}
.marcas span {position: absolute; transform: translateX(-50%);
              white-space: nowrap; font-size: .74rem;}

.tarjeta {background: var(--blanco); border: 1px solid var(--linea);
          border-radius: 6px; padding: 1.05rem 1.15rem;
          transition: transform .25s, box-shadow .25s;}
.tarjeta:hover {transform: translateY(-2px);
                box-shadow: 0 10px 24px -16px rgba(27,26,23,.35);}
.tarjeta h3 {font-size: 1rem; font-weight: 650; color: var(--tinta);
             margin: 0 0 .45rem; padding: 0;}
.tarjeta p, .tarjeta li {color: #3F3A33; font-size: .9rem; line-height: 1.55;}
.dato {font-family: 'Fraunces', serif; font-size: 2.3rem; line-height: 1;}
.chip {display: inline-block; border-radius: 3px; padding: .12rem .5rem;
       font-size: .76rem; font-weight: 650; color: #fff;}
.nota {color: var(--suave); font-size: .8rem; line-height: 1.45;}

.pasos {counter-reset: paso; list-style: none; padding: 0; margin: 0;}
.pasos li {counter-increment: paso; position: relative; padding-left: 2.1rem;
           margin-bottom: .8rem;}
.pasos li::before {content: counter(paso); position: absolute; left: 0;
                   top: .05rem; width: 1.4rem; height: 1.4rem;
                   border-radius: 50%; background: #FDE7D3;
                   color: var(--acento); font-weight: 700; font-size: .76rem;
                   display: grid; place-items: center;}

.telegram {background: #E6EBEE; border-radius: 10px; padding: .9rem;
           max-width: 420px;}
.tg-cab {display: flex; align-items: center; gap: .6rem; color: #111;
         font-weight: 600; font-size: .9rem; margin-bottom: .7rem;}
.tg-avatar {width: 32px; height: 32px; border-radius: 50%;
            background: var(--acento); color: #fff; display: grid;
            place-items: center; font-size: .95rem;}
.tg-cab small {display: block; color: #708090; font-weight: 400;}
.tg-msg {background: #fff; color: #111; border-radius: 4px 12px 12px 12px;
         padding: .65rem .8rem; font-size: .86rem; line-height: 1.5;
         white-space: pre-line; box-shadow: 0 1px 1px rgba(0,0,0,.08);
         animation: subir .6s .3s both;}
.tg-msg .link {color: #2481CC;}
.tg-hora {text-align: right; color: #708090; font-size: .7rem;
          margin-top: .3rem;}

.foco {display: flex; justify-content: space-between; gap: 1rem;
       padding: .6rem 0; border-bottom: 1px solid var(--linea);}
.foco:last-child {border-bottom: none;}
.foco .donde {color: var(--tinta); font-weight: 500;}
.foco .cuando {color: var(--suave); font-size: .8rem;}
.foco .riesgo {font-variant-numeric: tabular-nums; text-align: right;
               white-space: nowrap;}

.etapas {display: grid; grid-template-columns: repeat(3, 1fr); gap: 0;
         position: relative; margin-top: .4rem;}
@media (max-width: 900px) {.etapas {grid-template-columns: 1fr;}}
.etapa {padding: 1.1rem 1.3rem 1.2rem; border-top: 3px solid var(--linea);
        background: var(--blanco); border-right: 1px solid var(--linea);
        position: relative;}
.etapa:last-child {border-right: none; border-top-color: var(--acento);}
.etapa .cuando {font-size: .74rem; letter-spacing: .1em; font-weight: 650;
                text-transform: uppercase; color: var(--suave);}
.etapa h3 {font-family: 'Fraunces', serif; font-weight: 500; font-size: 1.35rem;
           margin: .25rem 0 .4rem; padding: 0; color: var(--tinta);}
.etapa .pregunta {font-style: italic; color: #3F3A33; margin-bottom: .6rem;}
.etapa ul {margin: 0; padding-left: 1.1rem;}
.etapa li {font-size: .87rem; color: #3F3A33; line-height: 1.5;}
.etapa .res {margin-top: .7rem; font-size: .85rem; color: var(--tinta);
             background: var(--papel); padding: .45rem .6rem; border-radius: 4px;}

.flujo {display: flex; gap: .5rem; flex-wrap: wrap; align-items: stretch;
        margin: .3rem 0 1.2rem;}
.paso {flex: 1 1 150px; background: var(--blanco); border: 1px solid var(--linea);
       border-radius: 6px; padding: .75rem .85rem; position: relative;}
.paso b {display: block; font-size: .9rem; color: var(--tinta);}
.paso span {font-size: .8rem; color: var(--suave); line-height: 1.4;}
.paso .k {font-family: 'Fraunces', serif; color: var(--acento); font-size: .85rem;}

.pie {color: var(--suave); font-size: .8rem; margin-top: 3.4rem;
      border-top: 1px solid var(--linea); padding-top: 1rem;
      display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;}
div[data-testid="stDataFrame"] {border: 1px solid var(--linea); border-radius: 6px;}
div[data-testid="stExpander"] details {border-color: var(--linea);
                                       background: var(--blanco);}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ utilidades
def num(x: float, dec: int = 0) -> str:
    """Número con formato argentino (punto de miles, coma decimal)."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(p: float, dec: int = 1) -> str:
    """Probabilidad como porcentaje con coma decimal."""
    if p < 10 ** -(dec + 2):
        return f"menos de {num(10 ** -dec, dec)} %"
    return f"{num(p * 100, dec)} %"


def nivel_de(r: float) -> str:
    """Nivel de riesgo para un riesgo relativo al umbral."""
    return next(n for n, desde in NIVELES if r >= desde)


def corto(nombre: str) -> str:
    """Nombre corto de una localidad para rótulos."""
    return CORTOS.get(nombre, nombre)


def seccion(n: str, ancla: str, titulo: str, sub: str) -> None:
    """Encabezado numerado de una sección."""
    st.markdown(f"<div class='seccion aparece' id='{ancla}'><div class='num'>"
                f"{n}</div><h2>{titulo}</h2><p class='sub'>{sub}</p></div>",
                unsafe_allow_html=True)


def tema_altair(grafico: alt.Chart) -> alt.Chart:
    """Estilo común de los gráficos: ejes mínimos, tipografía de la página."""
    return (grafico.configure_view(stroke=None)
            .configure(background="transparent", font="Inter")
            .configure_axis(labelColor=SUAVE, titleColor=SUAVE, gridColor=LINEA,
                            domainColor=LINEA, tickColor=LINEA, labelFontSize=11,
                            titleFontSize=11, titleFontWeight=500)
            .configure_legend(labelColor=SUAVE, titleColor=SUAVE))


def png_url(rgba: np.ndarray, escala: int = 2) -> str:
    """Arreglo RGBA a data URL PNG (para mapas chicos)."""
    im = Image.fromarray(rgba, "RGBA")
    im = im.resize((im.width * escala, im.height * escala), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ datos
@st.cache_data
def riesgo_actual() -> tuple[pd.DataFrame, dict]:
    """Celdas con su probabilidad de foco y metadatos del pronóstico."""
    z = np.load(AQUI / "modelo" / "riesgo_actual.npz")
    mascara = z["etiqueta"].astype(bool)
    f, c = np.nonzero(mascara)
    umbral = float(z["umbral"])
    lat = LAT_MAX - RES * (f + 0.5)
    lon = LON_MIN + RES * (c + 0.5)
    df = pd.DataFrame({"f": f, "c": c, "lat": lat, "lon": lon,
                       "prob": z["prob"][f, c]})
    df["r"] = df.prob / umbral
    loc, prov, dist = mas_cercana(lat, lon)
    df["localidad"], df["provincia"], df["km"] = loc, prov, dist
    df["nivel"] = df.r.map(nivel_de)
    df["titulo"] = [f"{corto(l)}, {p}" if d < 8 else
                    f"A {d:.0f} km de {corto(l)}, {p}"
                    for l, p, d in zip(loc, prov, dist)]
    df["detalle"] = [f"Riesgo de foco este mes: {pct(p, 1)} · {n}"
                     for p, n in zip(df.prob, df.nivel)]
    imagen, caja = superficie(z["prob"], mascara, umbral)
    anio, mes = str(z["mes"]).split("-")
    meta = {"mes": str(z["mes"]), "umbral": umbral, "imagen": imagen,
            "caja": caja, "mes_num": int(mes), "anio": int(anio),
            "mes_texto": MESES[int(mes) - 1]}
    met = AQUI / "modelo" / "metricas.json"
    meta["metricas"] = json.loads(met.read_text()) if met.exists() else {}
    arq = meta["metricas"].get("arquitectura", "")
    meta["modelo"] = {"cnn": "CNN", "cnn_lstm": "CNN + LSTM",
                      "lstm": "LSTM"}.get(arq, arq.upper())
    return df, meta


@st.cache_data
def historia() -> dict:
    """Focos observados 2012-2026 (disperso) y agregados para los gráficos."""
    h = np.load(DATOS / "historia.npz")
    meses = h["meses"].astype(str)
    t, f, c, n = h["t"], h["f"], h["c"], h["n"]
    zonas = np.bincount(t, minlength=len(meses))
    det = np.bincount(t, weights=n, minlength=len(meses))
    serie = pd.DataFrame({"mes": pd.to_datetime(meses), "clave": meses,
                          "zonas": zonas, "focos": det.astype(int)})
    serie["anio"] = serie.mes.dt.year
    serie["m"] = serie.mes.dt.month
    serie["periodo"] = np.select(
        [serie.anio <= 2021, serie.anio <= 2023],
        ["Entrenamiento", "Validación"], "Prueba")
    prov = h["provincia"]
    return {"meses": meses, "t": t, "f": f, "c": c, "n": n, "serie": serie,
            "provincia": prov, "provincias": h["provincias"].astype(str),
            "etiqueta": h["etiqueta"]}


@st.cache_data
def prueba() -> dict | None:
    """Pronósticos de la CNN para cada mes de 2024-2026."""
    ruta = DATOS / "prueba.npz"
    if not ruta.exists():
        return None
    z = np.load(ruta)
    return {"prob": z["prob"].astype(np.float32),
            "meses": z["meses"].astype(str)}


@st.cache_data
def provincias_geo() -> dict:
    """Límites provinciales (Natural Earth, simplificados)."""
    return json.loads((AQUI / "geo" / "provincias.geojson").read_text())


@st.cache_data
def mapa_chico(t_idx: int, _hist: dict, mascara: np.ndarray) -> str:
    """Mapa chico de los focos observados en un mes (PNG en data URL)."""
    rgba = np.zeros(mascara.shape + (4,), dtype=np.uint8)
    rgba[mascara] = (226, 218, 205, 255)                # tierra analizada
    sel = _hist["t"] == t_idx
    ff, cc = _hist["f"][sel], _hist["c"][sel]
    for df_, dc in ((0, 0), (1, 0), (0, 1), (1, 1)):    # puntos de 2 × 2
        rgba[np.clip(ff + df_, 0, mascara.shape[0] - 1),
             np.clip(cc + dc, 0, mascara.shape[1] - 1)] = (127, 29, 29, 255)
    return png_url(rgba, escala=2)


@st.cache_data
def superficie_mes(i: int, _p: dict, mascara: np.ndarray, umbral: float
                   ) -> tuple[str, list[float]]:
    """Superficie de riesgo de un mes de prueba."""
    grilla = np.zeros(mascara.shape, dtype=np.float32)
    f, c = np.nonzero(mascara)
    grilla[f, c] = _p["prob"][i]
    return superficie(grilla, mascara, umbral, escala=5)


def clave_firms() -> str | None:
    """Clave de FIRMS desde variable de entorno o secrets de Streamlit."""
    clave = os.environ.get("FIRMS_MAP_KEY")
    if not clave:
        try:
            clave = st.secrets.get("FIRMS_MAP_KEY")
        except Exception:  # sin archivo de secrets: se sigue sin focos
            clave = None
    return clave


@st.cache_data(ttl=1800, show_spinner="Consultando focos en NASA FIRMS…")
def focos_24h() -> tuple[pd.DataFrame, str | None]:
    """Focos de las últimas 24 h y, si no se pudieron traer, el motivo."""
    clave = clave_firms()
    if not clave:
        return pd.DataFrame(), "sin_clave"
    from alertas import focos_recientes, ubicar  # import local: requests
    try:
        z = dict(np.load(AQUI / "modelo" / "riesgo_actual.npz"))
        df = ubicar(focos_recientes(clave), z)
    except Exception as e:  # FIRMS caído o clave inválida: la app sigue
        return pd.DataFrame(), f"error: {e}"
    if len(df):
        loc, prov, dist = mas_cercana(df.latitude.to_numpy(),
                                      df.longitude.to_numpy())
        df["donde"] = [f"{corto(l)}, {p}" if d < 8 else
                       f"A {d:.0f} km de {corto(l)}, {p}"
                       for l, p, d in zip(loc, prov, dist)]
        hora = df.acq_time.astype(int).map(lambda h: f"{h:04d}")
        df["hora"] = hora.str[:2] + ":" + hora.str[2:] + " UTC"
        df["titulo"] = ("Foco detectado · " + df.acq_date.astype(str) + " "
                        + df.hora)
        df["detalle"] = [
            f"{'Alarma' if n == 'ALARMA' else 'Aviso'} · {d} · riesgo de la "
            f"zona {pct(p, 1)}" for n, d, p in zip(df.nivel, df.donde, df.riesgo)]
        df = df.sort_values("riesgo", ascending=False)
    return df, None


def capas_base(rotulos: bool = True) -> list[pdk.Layer]:
    """Límites provinciales y rótulos de localidades."""
    capas = [pdk.Layer("GeoJsonLayer", provincias_geo(), stroked=True,
                       filled=False, get_line_color=[27, 26, 23, 70],
                       line_width_min_pixels=1)]
    if rotulos:
        rot = pd.DataFrame([{"nombre": corto(n), "lat": la, "lon": lo}
                            for n, _, la, lo in LOCALIDADES if n in ROTULOS])
        capas += [
            pdk.Layer("ScatterplotLayer", data=rot, get_position="[lon, lat]",
                      get_radius=1, radius_min_pixels=2.5,
                      get_fill_color=[27, 26, 23, 220]),
            pdk.Layer("TextLayer", data=rot, get_position="[lon, lat]",
                      get_text="nombre", get_size=12,
                      get_color=[27, 26, 23, 230], get_pixel_offset=[7, 0],
                      get_text_anchor="'start'",
                      get_alignment_baseline="'center'",
                      font_family=pdk.types.String("Inter, sans-serif"),
                      character_set=pdk.types.String(CARACTERES),
                      font_settings={"sdf": True}, outline_width=4,
                      outline_color=[247, 244, 238, 235])]
    return capas


TOOLTIP = {"html": "<div style='font-weight:600'>{titulo}</div>"
                   "<div style='color:#6B645A;margin-top:2px'>{detalle}</div>",
           "style": {"backgroundColor": "#FFFFFF", "color": "#1B1A17",
                     "border": "1px solid #E4DED3", "borderRadius": "6px",
                     "padding": "8px 10px", "fontSize": "13px",
                     "fontFamily": "Inter, sans-serif",
                     "boxShadow": "0 8px 20px -12px rgba(0,0,0,.35)"}}

# ------------------------------------------------------------------ cálculos
df, meta = riesgo_actual()
H = historia()
PR = prueba()
alto = df[df.r >= 1]
focos, estado_focos = focos_24h()
met = meta["metricas"].get("test", {})
mes_largo = f"{meta['mes_texto']} de {meta['anio']}"
serie = H["serie"]
mismo_mes = serie[(serie.m == meta["mes_num"]) & (serie.anio <= 2025)]
esperadas = float(df.prob.sum())               # zonas que se espera con foco
prom_mes = float(mismo_mes.zonas.mean())
max_mes = mismo_mes.loc[mismo_mes.zonas.idxmax()]

zonas = (alto.groupby(["localidad", "provincia"])
         .agg(celdas=("prob", "size"), maximo=("prob", "max"),
              lat=("lat", "mean"), lon=("lon", "mean"))
         .reset_index().sort_values(["celdas", "maximo"], ascending=False)
         .reset_index(drop=True))
top3 = [corto(l) for l in zonas.localidad.head(3)]

# ------------------------------------------------------------------ portada
st.markdown(f"""
<div class="nav">
  <div class="marca">Patagon<b>IA</b></div>
  <div class="nav-links">
    <a href="#tu-zona">Tu zona</a><a href="#mapa">Mapa</a>
    <a href="#cuando">Cuándo</a><a href="#maquina">Máquina del tiempo</a>
    <a href="#alertas">Alertas</a><a href="#ia1">De IA 1 a IA 2</a>
    <a href="#modelo">Cómo funciona</a>
  </div>
  <div class="vivo"><i></i>Alertas activas · revisa el satélite cada hora</div>
</div>
<div class="franja">Herramienta académica de apoyo: <b>no reemplaza al
Servicio Nacional de Manejo del Fuego</b>. Ante un incendio, llamá al
<b>911</b>.</div>
""", unsafe_allow_html=True)

ancho_max = max(esperadas, prom_mes, float(max_mes.zonas))
st.markdown(f"""
<div class="hero">
  <div class="aparece">
    <div class="antetitulo">Pronóstico de {mes_largo}</div>
    <h1>Este {meta['mes_texto']}, el riesgo de incendio se concentra cerca de
    <em>{top3[0]}</em>, <em>{top3[1]}</em> y <em>{top3[2]}</em>.</h1>
    <p class="bajada">Una red neuronal convolucional mira dónde hubo fuego el
    último mes y la historia de cada lugar, y estima la probabilidad de que
    aparezca al menos un foco en cada zona de ~11 km de la Patagonia argentina.
    Cuando el satélite detecta un foco, un bot avisa por Telegram.</p>
  </div>
  <div class="contraste aparece d2">
    <div class="rot">Zonas con focos en {meta['mes_texto']}</div>
    <div class="fila-barra"><span>Pronóstico {meta['anio']}</span>
      <div class="b"><span style="width:{esperadas / ancho_max * 100:.0f}%;background:{ACENTO}"></span></div>
      <span class="v">{num(esperadas)}</span></div>
    <div class="fila-barra"><span>Promedio 2012-25</span>
      <div class="b"><span style="width:{prom_mes / ancho_max * 100:.0f}%;background:#A8A29E"></span></div>
      <span class="v">{num(prom_mes)}</span></div>
    <div class="fila-barra"><span>Máximo ({int(max_mes.anio)})</span>
      <div class="b"><span style="width:{max_mes.zonas / ancho_max * 100:.0f}%;background:#D6CCBA"></span></div>
      <span class="v">{num(max_mes.zonas)}</span></div>
    <p>El modelo espera unas {num(esperadas)} zonas con al menos un foco,
    {'por debajo' if esperadas < prom_mes else 'por encima'} de lo habitual
    para {meta['mes_texto']}. Es la suma de las probabilidades de las
    {num(len(df))} zonas analizadas.</p>
  </div>
</div>
<div class="cifras aparece d3">
  <div class="cifra"><div class="n">{num(len(alto))}</div>
    <div class="t">zonas en riesgo alto este mes ({pct(len(alto) / len(df), 0)}
    del territorio analizado)</div></div>
  <div class="cifra"><div class="n">{pct(met.get('recall', 0), 0)}</div>
    <div class="t">de las zonas con focos en 2024-2026 estaban marcadas en
    riesgo alto el mes anterior</div></div>
  <div class="cifra"><div class="n">{num(met.get('pr_auc', 0) / max(met.get('tasa_pos', 1), 1e-9), 0)}×</div>
    <div class="t">mejor que el azar para ordenar las zonas por riesgo
    (PR-AUC {num(met.get('pr_auc', 0), 2)})</div></div>
  <div class="cifra"><div class="n">{num(serie.focos.sum())}</div>
    <div class="t">detecciones satelitales 2012-2026 detrás del modelo, en
    {num(len(df))} zonas</div></div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ tu zona
seccion("01", "tu-zona", "Tu zona",
        f"Elegí una localidad y mirá cómo viene el riesgo a {RADIO_KM} km a la "
        "redonda, qué tan seguido hubo fuego ahí y en qué época del año.")
nombres = sorted({n for n, *_ in LOCALIDADES})


@st.cache_data
def localidad_mas_expuesta(_df: pd.DataFrame, mes: str) -> str:
    """Localidad con más zonas en riesgo alto a RADIO_KM (valor inicial)."""
    mejor, n_mejor = LOCALIDADES[0][0], -1
    for n, _, la, lo in LOCALIDADES:
        d = np.hypot((_df.lon - lo) * 111.32 * np.cos(np.radians(la)),
                     (_df.lat - la) * 110.57)
        k = int(((d <= RADIO_KM) & (_df.r >= 1)).sum())
        if k > n_mejor:
            mejor, n_mejor = n, k
    return mejor


por_defecto = localidad_mas_expuesta(df, meta["mes"])
z1, z2 = st.columns([1, 2.2], gap="large")
with z1:
    elegida_loc = st.selectbox("Localidad", nombres,
                               index=nombres.index(por_defecto),
                               format_func=corto)
    la0, lo0 = next((la, lo) for n, _, la, lo in LOCALIDADES if n == elegida_loc)
    prov0 = next(p for n, p, *_ in LOCALIDADES if n == elegida_loc)
    dx = (df.lon - lo0) * 111.32 * np.cos(np.radians(la0))
    dy = (df.lat - la0) * 110.57
    cerca = df[np.hypot(dx, dy) <= RADIO_KM]
    if len(cerca):
        peor = cerca.loc[cerca.prob.idxmax()]
        niv = nivel_de(float(peor.r))
        n_alto = int((cerca.r >= 1).sum())
        st.markdown(f"""
<div class="tarjeta aparece">
  <div class="nota">{corto(elegida_loc)}, {prov0} · {num(len(cerca))} zonas a
  {RADIO_KM} km</div>
  <div style="display:flex;align-items:baseline;gap:.6rem;margin:.5rem 0">
    <span class="dato">{pct(float(peor.prob), 0)}</span>
    <span class="chip" style="background:{COLOR_NIVEL[niv]}">{niv}</span></div>
  <p style="margin:0">Riesgo de la zona más expuesta este mes.
  {('<b>' + num(n_alto) + ' zonas</b> en riesgo alto alrededor.') if n_alto else
   'Ninguna zona cercana está en riesgo alto.'}</p>
</div>""", unsafe_allow_html=True)
    else:
        st.info("No hay zonas analizadas cerca de esta localidad.")
with z2:
    if len(cerca):
        claves = set(zip(cerca.f, cerca.c))
        sel = np.array([(a, b) in claves for a, b in zip(H["f"], H["c"])])
        t_sel = H["t"][sel]
        zm = pd.Series(np.ones(len(t_sel)), index=t_sel).groupby(level=0).sum()
        s = serie[["mes", "anio", "m"]].copy()
        s["zonas"] = s.index.map(zm).fillna(0)
        por_anio = s[s.anio <= 2025].groupby("anio").zonas.sum().reset_index()
        por_mes = s[s.anio <= 2025].groupby("m").zonas.mean().reset_index()
        por_mes["mes"] = por_mes.m.map(lambda k: MES_CORTO[k - 1])
        por_mes["actual"] = por_mes.m == meta["mes_num"]
        ultimo = s[s.zonas > 0].mes.max()
        texto_ultimo = (f"Último foco registrado a {RADIO_KM} km: "
                        f"<b>{MESES[ultimo.month - 1]} de {ultimo.year}</b>."
                        if pd.notna(ultimo) else
                        f"Sin focos registrados a {RADIO_KM} km desde 2012.")
        g1 = alt.Chart(por_anio).mark_bar(color="#A8A29E", width=14).encode(
            x=alt.X("anio:O", title=None, axis=alt.Axis(labelAngle=0,
                    values=[2012, 2015, 2018, 2021, 2024, 2025])),
            y=alt.Y("zonas:Q", title="zonas-mes con foco"),
            tooltip=[alt.Tooltip("anio:O", title="Año"),
                     alt.Tooltip("zonas:Q", title="Zonas-mes con foco")]
        ).properties(height=190, title=alt.Title(
            "Por año", anchor="start", fontSize=12, color=TINTA,
            fontWeight=600))
        g2 = alt.Chart(por_mes).mark_bar(width=14).encode(
            x=alt.X("mes:N", sort=MES_CORTO, title=None,
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("zonas:Q", title="promedio por año"),
            color=alt.condition("datum.actual", alt.value(ACENTO),
                                alt.value("#D6CCBA")),
            tooltip=[alt.Tooltip("mes:N", title="Mes"),
                     alt.Tooltip("zonas:Q", title="Zonas con foco (prom.)",
                                 format=".1f")]
        ).properties(height=190, title=alt.Title(
            "Época del año (en naranja, este mes)", anchor="start",
            fontSize=12, color=TINTA, fontWeight=600))
        g1c, g2c = st.columns(2, gap="medium")
        g1c.altair_chart(tema_altair(g1), use_container_width=True)
        g2c.altair_chart(tema_altair(g2), use_container_width=True)
        st.markdown(f"<p class='nota'>{texto_ultimo} Historia 2012-2025 de las "
                    f"zonas a {RADIO_KM} km de {corto(elegida_loc)}.</p>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ mapa
seccion("02", "mapa", "Mapa de riesgo",
        "Cuanto más oscuro, más probable que haya un foco este mes. Pasá el "
        "mouse para ver cada zona; elegí una del ranking para acercarte.")

if "vuelta" not in st.session_state:
    st.session_state.vuelta = 0
clave_ranking = f"ranking_{st.session_state.vuelta}"
seleccion = st.session_state.get(clave_ranking)
fila_sel = (seleccion.selection.rows[0]
            if seleccion and seleccion.selection.rows else None)

col_mapa, col_rank = st.columns([2.35, 1], gap="large")
with col_rank:
    st.markdown("<b>Zonas a vigilar</b><p class='nota' style='margin:.2rem 0 "
                ".6rem'>Zonas en riesgo alto agrupadas por la localidad más "
                "cercana.</p>", unsafe_allow_html=True)
    provs = ["Todas las provincias"] + sorted(zonas.provincia.unique())
    prov = st.selectbox("Provincia", provs, label_visibility="collapsed",
                        on_change=lambda: st.session_state.update(
                            vuelta=st.session_state.vuelta + 1))
    vista = zonas if prov == provs[0] else zonas[zonas.provincia == prov]
    vista = vista.reset_index(drop=True)
    st.dataframe(pd.DataFrame({
        "Cerca de": vista.localidad.map(corto), "Provincia": vista.provincia,
        "Zonas": vista.celdas,
        "Máximo": vista.maximo.map(lambda p: pct(p, 0))}),
        hide_index=True, use_container_width=True, height=470,
        on_select="rerun", selection_mode="single-row", key=clave_ranking,
        column_config={"Zonas": st.column_config.NumberColumn(
            help="Zonas de ~11 km en riesgo alto")})
    elegida = (vista.iloc[fila_sel] if fila_sel is not None
               and fila_sel < len(vista) else None)
    if elegida is not None and st.button("← Ver toda la Patagonia",
                                         use_container_width=True):
        st.session_state.vuelta += 1
        st.rerun()

with col_mapa:
    b1, b2 = st.columns([1, 1])
    with b1:
        st.markdown(f"""<div class="leyenda">
  <div class="barra" style="background:{degradado_css()}"></div>
  <div class="marcas"><span style="left:0;transform:none">Moderado</span>
  <span style="left:32%">Alto</span><span style="left:79%">Muy alto</span></div>
</div>""", unsafe_allow_html=True)
    with b2:
        hay_focos = bool(len(focos))
        ver_focos = st.toggle(
            f"Focos de las últimas 24 h ({num(len(focos))})" if hay_focos
            else "Focos de las últimas 24 h (sin focos)",
            value=hay_focos, disabled=not hay_focos)
    capas = [
        pdk.Layer("BitmapLayer", image=pdk.types.String(meta["imagen"]),
                  bounds=meta["caja"]),
        pdk.Layer("PolygonLayer", data=[{
            "poligono": FLARING, "titulo": "Zona excluida del modelo",
            "detalle": "Flaring petrolero de Vaca Muerta: el satélite ve las "
                       "antorchas de gas, no incendios."}],
            get_polygon="poligono", get_fill_color=[107, 100, 90, 25],
            get_line_color=[107, 100, 90, 120], line_width_min_pixels=1,
            stroked=True, pickable=True),
        pdk.Layer("ScatterplotLayer", data=df[["lat", "lon", "titulo",
                                               "detalle"]],
                  get_position="[lon, lat]", get_radius=5600,
                  get_fill_color=[0, 0, 0, 1], pickable=True),
    ] + capas_base()
    if ver_focos and hay_focos:
        capas += [
            pdk.Layer("ScatterplotLayer", data=focos,
                      get_position="[longitude, latitude]", get_radius=9000,
                      radius_min_pixels=9, get_fill_color=[37, 99, 235, 50]),
            pdk.Layer("ScatterplotLayer", data=focos,
                      get_position="[longitude, latitude]", get_radius=3000,
                      radius_min_pixels=4, get_fill_color=[37, 99, 235, 255],
                      get_line_color=[255, 255, 255, 255], stroked=True,
                      line_width_min_pixels=1.5, pickable=True)]
    if elegida is not None:
        vista_mapa = pdk.ViewState(latitude=float(elegida.lat),
                                   longitude=float(elegida.lon), zoom=6.6,
                                   transition_duration=900)
        capas.append(pdk.Layer(
            "ScatterplotLayer",
            data=[{"lat": float(elegida.lat), "lon": float(elegida.lon)}],
            get_position="[lon, lat]", get_radius=32000, filled=False,
            stroked=True, get_line_color=[27, 26, 23, 255],
            line_width_min_pixels=2))
    else:
        vista_mapa = pdk.ViewState(latitude=-46.8, longitude=-67.4, zoom=4.25,
                                   min_zoom=3.5, transition_duration=900)
    st.pydeck_chart(pdk.Deck(layers=capas,
                             map_style=pdk.map_styles.LIGHT_NO_LABELS,
                             initial_view_state=vista_mapa, tooltip=TOOLTIP),
                    height=600, use_container_width=True)
    if ver_focos and hay_focos:
        st.markdown("<p class='nota'>Puntos azules: focos detectados por el "
                    "satélite en las últimas 24 h.</p>", unsafe_allow_html=True)

# ------------------------------------------------------------------ cuándo
seccion("03", "cuando", "¿Cuándo se quema la Patagonia?",
        "Antes de mirar el gráfico: ¿en qué mes creés que el satélite detecta "
        "más focos?")
respuesta = st.segmented_control("Tu respuesta", MES_CORTO,
                                 label_visibility="collapsed", key="juego")
prom = serie[serie.anio <= 2025].groupby("m").agg(
    focos=("focos", "mean"), zonas=("zonas", "mean")).reset_index()
prom["mes"] = prom.m.map(lambda k: MES_CORTO[k - 1])
mes_max = prom.loc[prom.focos.idxmax(), "mes"]
mes_max_z = prom.loc[prom.zonas.idxmax(), "mes"]
if respuesta is None:
    st.markdown("<p class='nota'>Elegí un mes para ver la respuesta.</p>",
                unsafe_allow_html=True)
else:
    acerto = respuesta == mes_max
    prom["tu"] = prom.mes == respuesta
    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        base = alt.Chart(prom).encode(
            x=alt.X("mes:N", sort=MES_CORTO, title=None,
                    axis=alt.Axis(labelAngle=0)))
        barras = base.mark_bar(width=26).encode(
            y=alt.Y("focos:Q", title="detecciones por mes (promedio 2012-25)",
                    axis=alt.Axis(labelExpr="replace(format(datum.value, ',.0f'), ',', '.')")),
            color=alt.condition("datum.tu", alt.value(ACENTO),
                                alt.value("#D6CCBA")),
            tooltip=[alt.Tooltip("mes:N", title="Mes"),
                     alt.Tooltip("focos:Q", title="Detecciones", format=",.0f"),
                     alt.Tooltip("zonas:Q", title="Zonas con foco",
                                 format=".0f")])
        linea = base.mark_line(color=TINTA, strokeWidth=2,
                               point=alt.OverlayMarkDef(color=TINTA)).encode(
            y=alt.Y("zonas:Q", title="zonas con foco (línea)"))
        st.altair_chart(tema_altair((barras + linea).resolve_scale(
            y="independent").properties(height=300)), use_container_width=True)
    with c2:
        st.markdown(f"""
<div class="tarjeta aparece">
  <h3>{'¡Bien!' if acerto else 'Casi.'} El pico de detecciones es en
  {MESES[MES_CORTO.index(mes_max)]}.</h3>
  <p>Pero hay <b>dos temporadas</b> distintas, y se ven al comparar las barras
  (cuántos focos) con la línea (cuántas zonas):</p>
  <ul>
    <li><b>Verano (dic-feb):</b> pocas zonas con muchísimos focos. Son
    incendios grandes, que arden durante días.</li>
    <li><b>Fin de invierno (ago-sep):</b> la mayor cantidad de zonas distintas
    con algún foco ({MESES[MES_CORTO.index(mes_max_z)]} es el pico), en general
    quemas chicas y agrícolas.</li>
  </ul>
  <p class="nota">Por eso el modelo predice "al menos un foco por zona" y no
  la cantidad: una sola zona puede tener cientos de detecciones.</p>
</div>""", unsafe_allow_html=True)

st.markdown("<b style='font-size:.95rem'>Quince años de focos, mes a mes</b>"
            "<p class='nota' style='margin:.15rem 0 .5rem'>Arrastrá sobre el "
            "gráfico para acercar un período. Los colores muestran con qué "
            "años se entrenó, se eligió y se midió el modelo.</p>",
            unsafe_allow_html=True)
zoom = alt.selection_interval(encodings=["x"], bind="scales")
colores_periodo = alt.Scale(domain=["Entrenamiento", "Validación", "Prueba"],
                            range=["#A8A29E", "#D97706", ACENTO])
serie_g = alt.Chart(serie).mark_bar(width=3).encode(
    x=alt.X("mes:T", title=None, axis=alt.Axis(format="%Y", tickCount=15)),
    y=alt.Y("zonas:Q", title="zonas con foco"),
    color=alt.Color("periodo:N", scale=colores_periodo, title=None,
                    legend=alt.Legend(orient="top", direction="horizontal")),
    tooltip=[alt.Tooltip("clave:N", title="Mes"),
             alt.Tooltip("zonas:Q", title="Zonas con foco"),
             alt.Tooltip("focos:Q", title="Detecciones", format=",.0f"),
             alt.Tooltip("periodo:N", title="Período")]
).add_params(zoom).properties(height=230)
st.altair_chart(tema_altair(serie_g), use_container_width=True)

# ------------------------------------------------------------------ provincias
seccion("04", "provincias", "Provincia por provincia",
        "Dónde está el riesgo de este mes y cuánto fuego hubo en el último "
        "año, comparado con el promedio anual 2012-2025.")
pc = df.copy()
pc_prov = H["provincia"][pc.f, pc.c]
pc["prov"] = [H["provincias"][k] if k >= 0 else "?" for k in pc_prov]
ult12 = set(serie.clave.iloc[-12:])
t_ult = np.isin(H["meses"][H["t"]], list(ult12))
t_hist = np.array([int(m[:4]) <= 2025 for m in H["meses"][H["t"]]])
pv_t = H["provincia"][H["f"], H["c"]]
filas = []
for k, nombre in enumerate(H["provincias"]):
    sub = pc[pc.prov == nombre]
    if not len(sub):
        continue
    filas.append({
        "Provincia": nombre, "zonas": len(sub),
        "alto": int((sub.r >= 1).sum()),
        "pct_alto": float((sub.r >= 1).mean()),
        "ultimo": int((t_ult & (pv_t == k)).sum()),
        "prom": float((t_hist & (pv_t == k)).sum() / 14)})
prov_df = pd.DataFrame(filas).sort_values("alto", ascending=False)
prov_df["cambio"] = prov_df.ultimo / prov_df.prom.clip(lower=1e-9) - 1
p1, p2 = st.columns([1.25, 1], gap="large")
with p1:
    sel_prov = alt.selection_point(fields=["Provincia"], on="pointerover",
                                   empty=True)
    g = alt.Chart(prov_df).mark_bar(height=22, cornerRadiusEnd=2).encode(
        y=alt.Y("Provincia:N", sort="-x", title=None),
        x=alt.X("alto:Q", title="zonas en riesgo alto este mes"),
        color=alt.condition(sel_prov, alt.value(ACENTO), alt.value("#E8C9B3")),
        tooltip=[alt.Tooltip("Provincia:N"),
                 alt.Tooltip("alto:Q", title="Zonas en riesgo alto"),
                 alt.Tooltip("pct_alto:Q", title="% del territorio",
                             format=".1%"),
                 alt.Tooltip("ultimo:Q", title="Zonas-mes con foco, últimos 12 meses"),
                 alt.Tooltip("prom:Q", title="Promedio anual 2012-25",
                             format=".0f")]
    ).add_params(sel_prov).properties(height=260)
    st.altair_chart(tema_altair(g), use_container_width=True)
with p2:
    filas_html = "".join(
        f"<div class='foco'><div><span class='donde'>{r.Provincia}</span>"
        f"<div class='cuando'>{num(r.ultimo)} zonas-mes con foco en los "
        f"últimos 12 meses · promedio {num(r.prom)}</div></div>"
        f"<div class='riesgo' style='color:{'#B91C1C' if r.cambio > 0.1 else ('#15803D' if r.cambio < -0.1 else SUAVE)}'>"
        f"{'+' if r.cambio > 0 else ''}{num(r.cambio * 100)} %</div></div>"
        for r in prov_df.itertuples())
    st.markdown(f"<div class='tarjeta'><h3>Último año contra el promedio</h3>"
                f"{filas_html}<p class='nota' style='margin-top:.6rem'>Últimos "
                f"12 meses: {serie.clave.iloc[-12]} a {serie.clave.iloc[-1]}. "
                f"Ojo: desde fines de agosto de 2026 los focos salen de datos en "
                f"tiempo casi real (S-NPP y, desde noviembre, NOAA-20), que "
                f"pueden contar menos que la versión definitiva: parte de la "
                f"baja puede ser de la fuente.</p></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ lo que mira
seccion("05", "mira", "Lo que mira la red",
        "Para pronosticar el mes, la red recorre la historia reciente de focos "
        "alrededor de cada zona. Estos son los últimos seis meses observados y "
        "el pronóstico que salió de ellos.")
ult6 = list(range(len(H["meses"]) - 6, len(H["meses"])))
mascara = H["etiqueta"]
cols = st.columns(7, gap="small")
for col, t_idx in zip(cols[:6], ult6):
    clave = H["meses"][t_idx]
    n_z = int((H["t"] == t_idx).sum())
    with col:
        st.markdown(f"<div class='aparece' style='text-align:center'>"
                    f"<img src='{mapa_chico(t_idx, H, mascara)}' "
                    f"style='width:100%;max-width:150px;image-rendering:pixelated'>"
                    f"<div class='nota'><b style='color:{TINTA}'>"
                    f"{MES_CORTO[int(clave[5:]) - 1]} {clave[:4]}</b><br>"
                    f"{num(n_z)} zonas con foco</div></div>",
                    unsafe_allow_html=True)
with cols[6]:
    rgba = np.zeros(mascara.shape + (4,), dtype=np.uint8)
    rgba[mascara] = (226, 218, 205, 255)
    pf, pcc = np.nonzero(mascara)
    rr = np.clip(np.log(np.maximum(df.r.to_numpy(), 1e-9) * 3) / np.log(30),
                 0, 1)
    rgba[df.f, df.c, 0] = (226 - rr * 120).astype(np.uint8)
    rgba[df.f, df.c, 1] = (218 - rr * 190).astype(np.uint8)
    rgba[df.f, df.c, 2] = (205 - rr * 185).astype(np.uint8)
    st.markdown(f"<div class='aparece d2' style='text-align:center'>"
                f"<img src='{png_url(rgba, 2)}' style='width:100%;"
                f"max-width:150px;outline:2px solid {ACENTO};outline-offset:3px'>"
                f"<div class='nota'><b style='color:{ACENTO}'>"
                f"{MES_CORTO[meta['mes_num'] - 1]} {meta['anio']} · "
                f"pronóstico</b><br>{num(len(alto))} zonas en riesgo alto"
                f"</div></div>", unsafe_allow_html=True)
st.markdown("<p class='nota' style='margin-top:.6rem'>La CNN no mira el mapa "
            "entero: para cada zona toma un recuadro de 15 × 15 zonas "
            "(~165 km) alrededor. Así aprende que un foco aislado no pesa lo "
            "mismo que un frente de fuego, y que algunos lugares se queman "
            "todos los años en la misma época.</p>", unsafe_allow_html=True)

# ------------------------------------------------------------------ máquina
if PR is not None:
    seccion("06", "maquina", "Máquina del tiempo",
            "Movete por los 35 meses de prueba (2024-2026), que el modelo "
            "nunca vio al entrenar. El color es lo que pronosticó; los puntos, "
            "dónde hubo fuego de verdad.")
    pm = PR["meses"]
    t_de = {m: i for i, m in enumerate(H["meses"])}
    filas_m, cols_m = np.nonzero(mascara)
    umbral = meta["umbral"]
    resumen = []
    for i, m in enumerate(pm):
        sel = H["t"] == t_de[m]
        obs = np.zeros(mascara.shape, dtype=bool)
        obs[H["f"][sel], H["c"][sel]] = True
        o = obs[filas_m, cols_m]
        marcadas = PR["prob"][i] >= umbral
        resumen.append({"mes": m, "fecha": pd.to_datetime(m),
                        "zonas": int(o.sum()),
                        "acierto": float((o & marcadas).sum() / max(o.sum(), 1)),
                        "marcadas": int(marcadas.sum())})
    resumen = pd.DataFrame(resumen)
    por_def = resumen.loc[resumen.zonas.idxmax(), "mes"]
    elegido = st.select_slider(
        "Mes", options=list(pm), value=por_def,
        format_func=lambda m: f"{MES_CORTO[int(m[5:]) - 1]} {m[:4]}",
        label_visibility="collapsed")
    i = list(pm).index(elegido)
    fila = resumen.iloc[i]
    m1, m2 = st.columns([2.1, 1], gap="large")
    with m1:
        img, caja = superficie_mes(i, PR, mascara, umbral)
        sel = H["t"] == t_de[elegido]
        obs = pd.DataFrame({"lat": LAT_MAX - RES * (H["f"][sel] + 0.5),
                            "lon": LON_MIN + RES * (H["c"][sel] + 0.5),
                            "n": H["n"][sel]})
        pos = np.full(mascara.shape, -1)
        pos[filas_m, cols_m] = np.arange(len(filas_m))
        p_obs = PR["prob"][i][pos[H["f"][sel], H["c"][sel]]]
        obs["titulo"] = [f"Hubo fuego: {num(n)} detecciones" for n in obs.n]
        obs["detalle"] = [f"El modelo le daba {pct(float(p), 1)} · "
                          f"{'marcada en riesgo alto' if p >= umbral else 'no marcada'}"
                          for p in p_obs]
        capas_t = [pdk.Layer("BitmapLayer", image=pdk.types.String(img),
                             bounds=caja)] + capas_base(rotulos=False) + [
            pdk.Layer("ScatterplotLayer", data=obs, get_position="[lon, lat]",
                      get_radius=4500, radius_min_pixels=3,
                      get_fill_color=[37, 99, 235, 210],
                      get_line_color=[255, 255, 255, 255], stroked=True,
                      line_width_min_pixels=1, pickable=True)]
        st.pydeck_chart(pdk.Deck(
            layers=capas_t, map_style=pdk.map_styles.LIGHT_NO_LABELS,
            initial_view_state=pdk.ViewState(latitude=-46.8, longitude=-67.4,
                                             zoom=3.9),
            tooltip=TOOLTIP), height=480, use_container_width=True)
    with m2:
        mes_txt = f"{MESES[int(elegido[5:]) - 1]} de {elegido[:4]}"
        st.markdown(f"""
<div class="tarjeta aparece">
  <div class="nota">{mes_txt}</div>
  <div style="margin:.4rem 0 .2rem"><span class="dato">{pct(fila.acierto, 0)}</span></div>
  <p style="margin:0">de las <b>{num(fila.zonas)} zonas</b> que tuvieron fuego
  estaban marcadas en riesgo alto (el modelo marcó {num(fila.marcadas)}
  zonas).</p>
</div>""", unsafe_allow_html=True)
        resumen["actual"] = resumen.mes == elegido
        g = alt.Chart(resumen).mark_bar(width=5).encode(
            x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%Y",
                                                         tickCount=3)),
            y=alt.Y("acierto:Q", title="% de zonas con fuego anticipadas",
                    axis=alt.Axis(format="%")),
            color=alt.condition("datum.actual", alt.value(ACENTO),
                                alt.value("#D6CCBA")),
            tooltip=[alt.Tooltip("mes:N", title="Mes"),
                     alt.Tooltip("acierto:Q", title="Anticipadas",
                                 format=".0%"),
                     alt.Tooltip("zonas:Q", title="Zonas con fuego")]
        ).properties(height=210)
        st.altair_chart(tema_altair(g), use_container_width=True)
        st.markdown(f"<p class='nota'>Promedio de los 35 meses, ponderado por "
                    f"zonas: {pct((resumen.acierto * resumen.zonas).sum() / resumen.zonas.sum(), 0)}."
                    f" Los meses con pocas zonas con fuego varían mucho.</p>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ alertas
seccion("07", "alertas", "Alertas",
        "Cada hora se cruzan los focos que detectan los satélites con el mapa "
        "de riesgo del mes. Si un foco cae donde el modelo esperaba fuego, es "
        "una alarma.")
a1, a2, a3 = st.columns([1.25, 1, 1], gap="large")
with a1:
    if estado_focos == "sin_clave":
        cuerpo = ("<p>Para ver los focos en casi tiempo real falta cargar la "
                  "clave gratuita de NASA FIRMS (<code>FIRMS_MAP_KEY</code>).</p>")
    elif estado_focos:
        cuerpo = "<p>NASA FIRMS no respondió. Se vuelve a consultar en 30 minutos.</p>"
    elif not len(focos):
        cuerpo = ("<p>No se detectaron focos en zonas analizadas de la "
                  "Argentina en las últimas 24 horas.</p>")
    else:
        filas_f = []
        for _, f in focos.head(8).iterrows():
            color = "#B91C1C" if f.nivel == "ALARMA" else "#D97706"
            filas_f.append(
                f"<div class='foco'><div><span class='chip' style='background:"
                f"{color}'>{'Alarma' if f.nivel == 'ALARMA' else 'Aviso'}"
                f"</span> <span class='donde'>{f.donde}</span>"
                f"<div class='cuando'>{f.acq_date} · {f.hora}</div></div>"
                f"<div class='riesgo'>{pct(f.riesgo, 1)}<div class='cuando'>"
                f"riesgo de la zona</div></div></div>")
        extra = (f"<p class='nota'>Y {num(len(focos) - 8)} más.</p>"
                 if len(focos) > 8 else "")
        cuerpo = "".join(filas_f) + extra
    st.markdown(f"<div class='tarjeta'><h3>Focos de las últimas 24 horas</h3>"
                f"{cuerpo}</div>", unsafe_allow_html=True)
with a2:
    if len(focos):
        f = focos.iloc[0]
        ej_nivel = "🔴 ALARMA" if f.nivel == "ALARMA" else "🟠 Aviso"
        ej_donde, ej_hora = f.donde, f"{f.acq_date} {f.hora}"
        ej_riesgo, ej_lat, ej_lon = pct(f.riesgo, 0), f.latitude, f.longitude
    else:
        g0 = df.sort_values("prob", ascending=False).iloc[0]
        ej_nivel, ej_donde = "🔴 ALARMA", g0.titulo
        ej_hora, ej_riesgo = "2026-12-02 15:30 UTC", pct(g0.prob, 0)
        ej_lat, ej_lon = g0.lat, g0.lon
    st.markdown(f"""
<div class="telegram">
  <div class="tg-cab"><div class="tg-avatar">P</div>
    <div>PatagonIA alertas<small>bot</small></div></div>
  <div class="tg-msg">{ej_nivel}: foco detectado por satélite
📍 {ej_donde}
<span class="link">{ej_lat:.3f}, {ej_lon:.3f} · ver en el mapa</span>
🕒 {ej_hora}
Riesgo pronosticado para la zona en {meta['mes_texto']}: {ej_riesgo}</div>
  <div class="tg-hora">Así llega una alerta</div>
</div>""", unsafe_allow_html=True)
with a3:
    st.markdown("""
<div class="tarjeta"><h3>Cómo funciona el bot</h3>
<ol class="pasos">
<li>Cada hora consulta los focos VIIRS de NASA FIRMS de las últimas 24 h.</li>
<li>Descarta el flaring petrolero y las fuentes de calor fijas, y ubica cada
foco en el mapa de riesgo del mes.</li>
<li>Avisa por Telegram: todas las alarmas y hasta 5 avisos por hora, sin
repetir focos ya avisados. Además manda un resumen diario.</li>
</ol></div>""", unsafe_allow_html=True)
hist = AQUI / "estado" / "alertas.csv"
if hist.exists():
    with st.expander("Historial de alertas enviadas"):
        h = pd.read_csv(hist).tail(300).iloc[::-1]
        st.dataframe(pd.DataFrame({
            "Fecha": h.acq_date, "Hora (UTC)": h.acq_time.map(
                lambda t: f"{int(t):04d}"[:2] + ":" + f"{int(t):04d}"[2:]),
            "Nivel": h.nivel.str.capitalize(),
            "Riesgo de la zona": h.riesgo.map(lambda p: pct(p, 1)),
            "Lat": h.latitude.round(3), "Lon": h.longitude.round(3)}),
            hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ IA 1 → IA 2
seccion("08", "ia1", "De IA 1 a IA 2",
        "PatagonIA empezó como un dataset para entender el fuego en la "
        "Patagonia. Este trabajo lo lleva de describir dónde se quema a "
        "pronosticar dónde y cuándo, y a avisar en el momento.")
st.markdown(f"""
<div class="etapas aparece">
  <div class="etapa">
    <div class="cuando">Minería de Datos</div>
    <h3>¿Qué ambientes se queman?</h3>
    <div class="pregunta">Descubrir patrones sin etiquetas.</div>
    <ul><li>Dataset de hexágonos H3 (~253 km²) con focos VIIRS 2012-2023,
    clima, vegetación, relieve y distancia a rutas y pueblos.</li>
    <li>K-Means para perfiles ambientales y Apriori para reglas de
    asociación (KNIME).</li></ul>
    <div class="res">Perfiles de zonas con fuego: la hipótesis física que
    después usan los modelos.</div>
  </div>
  <div class="etapa">
    <div class="cuando">IA y Aprendizaje Automático I</div>
    <h3>¿Dónde hay más actividad?</h3>
    <div class="pregunta">Clasificar cada hexágono como de alta actividad o
    no.</div>
    <ul><li>1.981 hexágonos; "riesgo alto" si superaba 150 focos en 2012-2023
    (13,7 % de positivos).</li>
    <li>Clasificadores base, Random Forest y XGBoost, con validación
    cruzada.</li></ul>
    <div class="res">XGBoost: F1 0,60 y AUC-PR 0,65. Un mapa fijo de
    susceptibilidad.</div>
  </div>
  <div class="etapa">
    <div class="cuando">IA y Aprendizaje Automático II · este trabajo</div>
    <h3>¿Dónde y cuándo?</h3>
    <div class="pregunta">Pronosticar el mes que viene, zona por zona.</div>
    <ul><li>Grilla de {num(len(df))} zonas de ~11 km y 179 meses
    (2012-2026).</li>
    <li>Redes convolucionales y recurrentes (CNN, LSTM, CNN + LSTM) contra
    persistencia, climatología y XGBoost.</li>
    <li>Puesto en producción: app, bot de Telegram y actualización
    mensual automática.</li></ul>
    <div class="res">CNN: PR-AUC {num(met.get('pr_auc', 0), 2)} con
    {pct(met.get('tasa_pos', 0), 1)} de positivos ({num(met.get('pr_auc', 0) / max(met.get('tasa_pos', 1), 1e-9), 0)}× el azar),
    medido en 2024-2026.</div>
  </div>
</div>
""", unsafe_allow_html=True)
st.markdown("<p class='nota' style='margin-top:.7rem'>Las métricas no se "
            "comparan de forma directa: en IA 1 se clasificaba un mapa fijo "
            "(14 % de positivos) y acá se pronostica cada mes, donde solo el "
            "0,5 % de las zonas tiene fuego. Por eso cada PR-AUC se lee contra "
            "su propio azar.</p>", unsafe_allow_html=True)
with st.expander("Qué cambió, punto por punto"):
    st.dataframe(pd.DataFrame({
        "": ["Pregunta", "Unidad espacial", "Tiempo", "Datos", "Modelo",
             "Validación", "Salida"],
        "IA 1": ["¿Qué zonas tienen mucha actividad?", "Hexágono H3 ~253 km²",
                 "Total 2012-2023 (estático)", "Focos + clima, vegetación, "
                 "relieve, distancias", "XGBoost (tabular)",
                 "Validación cruzada de 5 folds", "Mapa fijo de susceptibilidad"],
        "IA 2": ["¿Habrá al menos un foco el mes que viene?",
                 "Celda de 0,1° (~11 km, ~100 km²)",
                 "Mensual, 2012-2026", "Focos (secuencia de 6 meses) + "
                 "climatología; se probó clima y elevación",
                 "CNN, LSTM y CNN + LSTM (Keras)",
                 "Temporal (train/val/test por años) + espacial por bloques",
                 "Pronóstico mensual, app y alertas en vivo"]}),
        hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ modelo
seccion("09", "modelo", "Cómo funciona",
        "Qué datos usa, cómo se midió y qué no hay que pedirle.")
st.markdown("""
<div class="flujo aparece">
  <div class="paso"><span class="k">1</span><b>Satélite</b><span>Focos VIIRS
  de NASA FIRMS, 2012-2026.</span></div>
  <div class="paso"><span class="k">2</span><b>Grilla</b><span>Se cuentan por
  zona de 0,1° y por mes. Se descarta el flaring y las fuentes fijas.</span></div>
  <div class="paso"><span class="k">3</span><b>Recorte</b><span>Para cada
  zona, un recuadro de 15 × 15 alrededor: focos, tierra y climatología.</span></div>
  <div class="paso"><span class="k">4</span><b>CNN</b><span>Cuatro capas
  convolucionales aprenden patrones espaciales del fuego.</span></div>
  <div class="paso"><span class="k">5</span><b>Probabilidad</b><span>De al
  menos un foco el mes siguiente, corregida por el submuestreo.</span></div>
  <div class="paso"><span class="k">6</span><b>App y alertas</b><span>Mapa
  mensual automático y bot que cruza focos nuevos con el riesgo.</span></div>
</div>""", unsafe_allow_html=True)

v1, v2 = st.columns([1, 1.1], gap="large")
with v1:
    comp = AQUI / "modelo" / "comparacion.json"
    if comp.exists():
        c = pd.DataFrame(json.loads(comp.read_text())).T
        c.index = [i.replace(" sin clima", "") for i in c.index]
        c = (c[["pr_auc"]].astype(float).sort_values("pr_auc", ascending=False)
             .reset_index().rename(columns={"index": "Modelo"}))
        c["en_uso"] = c.Modelo == meta["modelo"]
        c["texto"] = c.pr_auc.map(lambda v: num(v, 3))
        base = alt.Chart(c).encode(
            y=alt.Y("Modelo:N", sort=None, title=None,
                    axis=alt.Axis(labelColor=TINTA, labelFontSize=12,
                                  domain=False, ticks=False, labelPadding=8)),
            x=alt.X("pr_auc:Q", title=None, axis=None,
                    scale=alt.Scale(domain=[0, float(c.pr_auc.max()) * 1.2])))
        barras = base.mark_bar(cornerRadiusEnd=2, height=20).encode(
            color=alt.condition("datum.en_uso", alt.value(ACENTO),
                                alt.value("#D6CCBA")))
        textos = base.mark_text(align="left", dx=6, fontSize=12).encode(
            text="texto:N", color=alt.value(TINTA))
        st.markdown("<b>Contra qué se comparó</b><p class='nota'>PR-AUC en "
                    "2024-2026 (más es mejor). Redes: ensamble de 3 "
                    "entrenamientos.</p>", unsafe_allow_html=True)
        st.altair_chart(tema_altair((barras + textos).properties(height=230)),
                        use_container_width=True)
with v2:
    esp = DATOS / "espacial.json"
    if esp.exists():
        e = json.loads(esp.read_text())
        largo = []
        for fold in e:
            for modelo in ("CNN", "CNN + LSTM", "XGBoost", "Climatología"):
                if modelo in fold:
                    largo.append({"Bloque": f"Bloque {fold['fold'] + 1}",
                                  "Modelo": modelo, "pr_auc": fold[modelo]})
        if largo:
            ed = pd.DataFrame(largo)
            g = alt.Chart(ed).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("Bloque:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("pr_auc:Q", title="PR-AUC"),
                color=alt.Color("Modelo:N", title=None, scale=alt.Scale(
                    domain=["CNN", "CNN + LSTM", "XGBoost", "Climatología"],
                    range=[ACENTO, "#7F1D1D", "#6B645A", "#C8BFB0"]),
                    legend=alt.Legend(orient="top")),
                tooltip=["Bloque", "Modelo",
                         alt.Tooltip("pr_auc:Q", format=".3f")]
            ).properties(height=230)
            st.markdown("<b>¿Funciona en zonas que no vio?</b><p class='nota'>"
                        "Se entrenó sin una parte del mapa y se midió ahí, "
                        "cinco veces. La CNN le gana a la climatología en "
                        "los 5 bloques y al XGBoost en 4.</p>",
                        unsafe_allow_html=True)
            st.altair_chart(tema_altair(g), use_container_width=True)

n1, n2 = st.columns(2, gap="large")
with n1:
    st.markdown("""
<div class="tarjeta"><h3>Qué no es</h3>
<p>Las etiquetas son <b>detecciones satelitales</b>, no incendios confirmados:
incluyen quemas agrícolas, y se pierden focos bajo nubes o humo. No usa el
pronóstico del tiempo (probamos agregar clima y no mejoró). Es un trabajo
académico y <b>no reemplaza al Servicio Nacional de Manejo del Fuego</b>.</p>
</div>""", unsafe_allow_html=True)
with n2:
    mm = meta["metricas"]
    st.markdown(f"""
<div class="tarjeta"><h3>Ficha técnica</h3>
<p style="margin:0">Modelo {meta['modelo']} · {num(mm.get('parametros', 0))}
parámetros · entrenado con 2012-2021, elegido con 2022-2023, medido en
2024-2026 · umbral de riesgo alto {pct(meta['umbral'], 2)} (recall 70 % en
validación) · exportado a TensorFlow Lite ({num(mm.get('kb_tflite', 0))} KB) ·
Keras, Streamlit, GitHub Actions.</p></div>""", unsafe_allow_html=True)

st.markdown(f"""
<div class="pie">
  <div>PatagonIA · Trabajo final de IA y Aprendizaje Automático II · UCA
  Rosario, 2026 · Grupo 3: Juan Cruz Chocobares, Agustín Formenti y Victoria
  Ortiz.</div>
  <div>Datos: NASA FIRMS (VIIRS) · Mapa base © OpenStreetMap, © CARTO ·
  Pronóstico de {mes_largo}.</div>
</div>""", unsafe_allow_html=True)
