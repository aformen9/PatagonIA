"""PatagonIA · app de riesgo de incendio y alertas (Streamlit).

Estética de sala de monitoreo: fondo oscuro, el mapa de riesgo como
protagonista y las cifras en tipografía monoespaciada. Una página que se
recorre de arriba abajo:
  1. Riesgo del mes: titular, cifras clave y mapa con las zonas a vigilar.
  2. Tu localidad: riesgo a 30 km e historia del lugar.
  3. Cuándo se quema: juego de estacionalidad y serie 2012-2026.
  4. Provincia por provincia.
  5. Lo que mira la red: los últimos 6 meses que entran al modelo.
  6. Máquina del tiempo: pronóstico vs. focos reales en 2024-2026.
  7. Alertas: focos recientes, historial y el bot de Telegram.
  8. De Minería a IA 2: cómo creció el proyecto.
  9. Cómo funciona: método, validación y límites.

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
import streamlit.components.v1 as componentes
from PIL import Image, ImageFilter

from localidades import LOCALIDADES, mas_cercana
from explicacion import frase_celda, senales
from superficie import colorear, degradado_css, posicion, superficie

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

# Paleta (la misma que el CSS de abajo).
FONDO, PANEL = "#0B0C0E", "#121418"
TINTA, SUAVE, TENUE = "#ECEAE6", "#9298A2", "#5C626C"
GRILLA, EJE = "#1C1F25", "#2A2E35"
NEUTRO, NEUTRO_2 = "#2B2F36", "#3E434C"
FUEGO, BRASA, ROJO = "#FF6B2C", "#FFB35C", "#F04438"
VIVO, VERDE = "#4CC9F0", "#5BC49A"
COLOR_NIVEL = {"Muy alto": BRASA, "Alto": FUEGO, "Moderado": "#C4341C",
               "Bajo": TENUE}
RADIO_KM = 30
# Páginas en orden: de acá salen el índice lateral y el número de cada rótulo.
SECCIONES = [("inicio", "Inicio"), ("mapa", "Mapa de riesgo"),
             ("tu-zona", "Tu localidad"), ("cuando", "Cuándo se quema"),
             ("serie", "Quince años"), ("provincias", "Provincias"),
             ("mira", "Lo que mira la red"), ("maquina", "Máquina del tiempo"),
             ("alertas", "Alertas"), ("que-hacer", "Qué hacer"),
             ("proyecto", "El proyecto"),
             ("modelo", "Cómo funciona"), ("seguimiento", "Seguimiento"),
             ("limites", "Límites y ficha")]
NUMERO = {a: f"{k + 1:02d}" for k, (a, _) in enumerate(SECCIONES)}
ROTULO = dict(SECCIONES)

st.set_page_config(page_title="PatagonIA · riesgo de incendio",
                   page_icon="🔥", layout="wide",
                   initial_sidebar_state="collapsed")

# El repo de PatagonIA tiene en la raíz el tema de la app de IA 1, y
# Streamlit Cloud lee la configuración desde ahí. Esta app fuerza su propio
# tema (el mismo de ia2/.streamlit/config.toml) y recarga una sola vez.
_TEMA = {"theme.base": "dark", "theme.primaryColor": FUEGO,
         "theme.backgroundColor": FONDO,
         "theme.secondaryBackgroundColor": "#181B20",
         "theme.textColor": TINTA, "theme.font": "sans serif"}
if any(st.get_option(k) != v for k, v in _TEMA.items()):
    for k, v in _TEMA.items():
        st._config.set_option(k, v)
    st.rerun()

# ------------------------------------------------------------------ estilos
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500;600&display=swap');
:root {
  --fondo: #0B0C0E; --panel: #121418; --panel2: #181B20;
  --linea: rgba(255,255,255,.08); --linea2: rgba(255,255,255,.14);
  --tinta: #ECEAE6; --suave: #9298A2; --tenue: #5C626C;
  --fuego: #FF6B2C; --brasa: #FFB35C; --rojo: #F04438; --vivo: #4CC9F0;
  --mono: 'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea,
div[data-baseweb] {font-family: 'Geist', system-ui, sans-serif;}
.stApp {background: var(--fondo);}
header[data-testid="stHeader"], footer, #MainMenu,
div[data-testid="stToolbar"], div[data-testid="stDecoration"] {display: none !important;}
.block-container {padding: 0 2.4rem 3rem; max-width: 1480px;}
@media (max-width: 700px) {.block-container {padding: 0 1rem 2rem;}}
html {scroll-behavior: smooth;}
::selection {background: rgba(255,107,44,.35);}
code {font-family: var(--mono) !important; background: var(--panel2) !important;
      color: var(--brasa) !important;}

@keyframes subir {from {opacity: 0; transform: translateY(10px);} to {opacity: 1; transform: none;}}
@keyframes pulso {0% {box-shadow: 0 0 0 0 rgba(255,107,44,.6);}
                  70% {box-shadow: 0 0 0 8px rgba(255,107,44,0);}
                  100% {box-shadow: 0 0 0 0 rgba(255,107,44,0);}}
@keyframes llenar {from {width: 0;}}
.aparece {animation: subir .6s cubic-bezier(.2,.7,.2,1) both;}
.d1 {animation-delay: .06s;} .d2 {animation-delay: .12s;} .d3 {animation-delay: .18s;}

/* ---------- barra superior ---------- */
.nav {display: flex; justify-content: space-between; align-items: center;
      gap: 1.2rem; flex-wrap: wrap; padding: .9rem 0;
      border-bottom: 1px solid var(--linea);}
.marca {display: flex; align-items: center; gap: .65rem; font-weight: 600;
        font-size: 1.42rem; color: var(--tinta); letter-spacing: -.025em;}
.marca .glifo {width: 13px; height: 13px; background: var(--fuego);
               border-radius: 2px; transform: rotate(45deg);}
.marca b {color: var(--fuego); font-weight: 600;}
.estado {display: inline-flex; align-items: center; gap: .5rem;
         font: 500 .72rem var(--mono); color: var(--suave); letter-spacing: .04em;
         text-transform: uppercase; border: 1px solid var(--linea2);
         padding: .32rem .65rem; border-radius: 999px;}
.estado i {width: 7px; height: 7px; border-radius: 50%; background: var(--fuego);
           animation: pulso 2s infinite;}

/* ---------- titular ---------- */
.hero {display: grid; grid-template-columns: 1.6fr 1fr; gap: 3rem;
       padding: 3.2rem 0 2rem; align-items: end;}
@media (max-width: 1000px) {.hero {grid-template-columns: 1fr; gap: 1.6rem;}}
.ante {font: 500 .74rem var(--mono); letter-spacing: .12em; color: var(--fuego);
       text-transform: uppercase;}
.hero h1 {font-weight: 600; font-size: clamp(2rem, 3.7vw, 3.25rem);
          line-height: 1.04; letter-spacing: -.035em; color: var(--tinta);
          margin: .7rem 0 1rem; padding: 0;}
.hero h1 em {font-style: normal; color: var(--brasa);}
.bajada {font-size: 1.04rem; line-height: 1.6; color: var(--suave); margin: 0;
         max-width: 720px;}
.bajada b {color: var(--tinta); font-weight: 500;}

/* centrado en su espacio, con el mismo aire arriba, abajo y a los costados */
.hero .comparar {align-self: center; margin: 0 clamp(1.2rem, 8.5vh, 5rem);
  animation: none;}   /* el JS lo ubica; sin animación para medir bien */
@media (max-width: 1000px) {.hero .comparar {margin: 0;}}
.comparar {border: 1px solid var(--linea); border-radius: 14px;
           background: var(--panel); padding: 1.1rem 1.2rem;}
.rotulo {font: 500 .7rem var(--mono); letter-spacing: .1em;
         text-transform: uppercase; color: var(--tenue);}
.fila-barra {display: grid; grid-template-columns: 8rem 1fr 3rem;
             align-items: center; gap: .7rem; margin-top: .75rem;
             font-size: .84rem; color: var(--suave);}
.fila-barra .b {height: 6px; background: var(--panel2); border-radius: 1px;
                overflow: hidden;}
.fila-barra .b span {display: block; height: 100%;
                     animation: llenar 1s cubic-bezier(.2,.7,.2,1) both;}
.fila-barra .v {text-align: right; font: 500 .9rem var(--mono); color: var(--tinta);}
.comparar p {font-size: .82rem; color: var(--suave); margin: .9rem 0 0;
             line-height: 1.5;}

.cifras {display: grid; grid-template-columns: repeat(4, 1fr);
         border-top: 1px solid var(--linea); border-bottom: 1px solid var(--linea);}
@media (max-width: 900px) {.cifras {grid-template-columns: repeat(2, 1fr);}}
.cifra {padding: 1.1rem 1.2rem 1.15rem 0;}
.cifra + .cifra {border-left: 1px solid var(--linea); padding-left: 1.2rem;}
.cifra .n {font: 500 2rem/1 var(--mono); color: var(--tinta);
           letter-spacing: -.03em;}
.cifra .n small {font-size: 1rem; color: var(--suave); margin-left: .15rem;}
.cifra .t {color: var(--suave); font-size: .8rem; margin-top: .5rem; line-height: 1.4;}

/* ---------- secciones ---------- */
.sec {padding-top: 5.2rem;}
.sec-et {display: flex; align-items: center; gap: .8rem;
         font: 500 .72rem var(--mono); letter-spacing: .12em;
         text-transform: uppercase; color: var(--tenue);}
.sec-et b {color: var(--fuego); font-weight: 500;}
.sec-et::after {content: ""; flex: 1; height: 1px; background: var(--linea);}
.sec h2 {font-weight: 600; font-size: clamp(1.55rem, 2.4vw, 2.1rem);
         color: var(--tinta); margin: .9rem 0 .4rem; padding: 0;
         letter-spacing: -.03em;}
.sec p.sub {color: var(--suave); margin: 0 0 1.4rem; max-width: 760px;
            line-height: 1.55; font-size: .98rem;}

/* ---------- piezas ---------- */
.panel {background: var(--panel); border: 1px solid var(--linea);
        border-radius: 6px; padding: 1.1rem 1.2rem;}
.panel h3 {font-size: .95rem; font-weight: 600; color: var(--tinta);
           margin: 0 0 .55rem; padding: 0; letter-spacing: -.01em;}
.panel p, .panel li {color: var(--suave); font-size: .88rem; line-height: 1.55;}
.panel b {color: var(--tinta); font-weight: 500;}
.lectura {font: 500 3rem/1 var(--mono); color: var(--tinta); letter-spacing: -.04em;}
.chip {display: inline-block; border-radius: 3px; padding: .14rem .45rem;
       font: 500 .68rem var(--mono); letter-spacing: .06em; text-transform: uppercase;}
.nota, .stMarkdown p.nota {color: var(--tenue); font-size: .78rem; line-height: 1.5;}
.nota b {color: var(--suave); font-weight: 500;}
.tit-graf, .stMarkdown p.tit-graf {font-size: .86rem; font-weight: 600;
                                    color: var(--tinta); margin: 0;}
.aviso {display: flex; gap: .55rem; align-items: center; margin-top: 1.3rem;
        font-size: .78rem; color: var(--tenue);}
.aviso b {color: var(--suave); font-weight: 500;}
.aviso span.tag {font: 500 .66rem var(--mono); letter-spacing: .08em;
                 text-transform: uppercase; color: var(--suave);
                 border: 1px solid var(--linea2); border-radius: 3px;
                 padding: .1rem .4rem;}

.leyenda .barra {height: 6px; border-radius: 1px; margin: .55rem 0 .35rem;}
.leyenda .marcas {display: flex; justify-content: space-between;
                  font: 400 .68rem var(--mono); color: var(--tenue);
                  text-transform: uppercase; letter-spacing: .06em;}

.zonas {max-height: 372px; overflow-y: auto; margin-top: .3rem;
        scrollbar-width: thin; scrollbar-color: #2A2E35 transparent;}
.zona {display: grid; grid-template-columns: 1.4rem 1fr auto; gap: .6rem;
       align-items: center; padding: .55rem 0; border-bottom: 1px solid var(--linea);}
.zona:last-child {border-bottom: none;}
.zona .k {font: 400 .72rem var(--mono); color: var(--tenue);}
.zona .nom {color: var(--tinta); font-size: .88rem;}
.zona .prov {color: var(--tenue); font-size: .74rem;}
.zona .bar {height: 3px; background: var(--panel2); margin-top: .35rem;
            border-radius: 1px; overflow: hidden;}
.zona .bar span {display: block; height: 100%; background: var(--fuego);}
.zona .val {text-align: right; font: 500 .84rem var(--mono); color: var(--tinta);}
.zona .val small {display: block; color: var(--tenue); font-size: .68rem;
                  font-weight: 400;}

.fila {display: flex; justify-content: space-between; gap: 1rem;
       padding: .62rem 0; border-bottom: 1px solid var(--linea);}
.fila:last-child {border-bottom: none;}
.fila .donde {color: var(--tinta); font-size: .9rem;}
.fila .cuando {color: var(--tenue); font-size: .76rem; margin-top: .15rem;}
.fila .der {font: 500 .88rem var(--mono); text-align: right; white-space: nowrap;}

.pasos {counter-reset: paso; list-style: none; padding: 0; margin: 0;}
.pasos li {counter-increment: paso; position: relative; padding-left: 2.2rem;
           margin-bottom: .85rem;}
.pasos li::before {content: counter(paso, decimal-leading-zero); position: absolute;
                   left: 0; top: .05rem; font: 500 .74rem var(--mono);
                   color: var(--fuego);}

/* ---------- tira de mapas ---------- */
.tira {display: grid; grid-template-columns: repeat(6, 1fr) 1.6rem 1.15fr;
       gap: .7rem; align-items: end;}
@media (max-width: 900px) {.tira {grid-template-columns: repeat(3, 1fr);}
                           .tira .flecha {display: none;}}
.cuadro {text-align: left;}
.cuadro img {width: 100%; display: block; image-rendering: pixelated;
             border: 1px solid var(--linea); border-radius: 4px;
             background: #0E1013;}
.cuadro .pie-c {font: 500 .72rem var(--mono); color: var(--suave);
                margin-top: .45rem; text-transform: uppercase; letter-spacing: .05em;}
.cuadro .pie-c span {display: block; color: var(--tenue); text-transform: none;
                     letter-spacing: 0; font-weight: 400; margin-top: .1rem;}
.cuadro.final img {border-color: var(--fuego); image-rendering: auto;}
.cuadro.final .pie-c {color: var(--fuego);}
.flecha {align-self: center; color: var(--tenue); font: 400 1.2rem var(--mono);
         text-align: center; padding-bottom: 2rem;}

/* ---------- telegram ---------- */
.telegram {background: #0E1621; border: 1px solid var(--linea); border-radius: 8px;
           padding: .9rem; max-width: 440px;}
.tg-cab {display: flex; align-items: center; gap: .65rem; color: #E9EDF1;
         font-weight: 600; font-size: .88rem; margin-bottom: .8rem;
         padding-bottom: .7rem; border-bottom: 1px solid rgba(255,255,255,.06);}
.tg-avatar {width: 32px; height: 32px; border-radius: 50%; background: var(--fuego);
            color: #0B0C0E; display: grid; place-items: center; font-weight: 700;}
.tg-cab small {display: block; color: #6D7F8F; font-weight: 400; font-size: .74rem;}
.tg-msg {background: #182533; color: #E9EDF1; border-radius: 4px 12px 12px 12px;
         padding: .7rem .85rem; font-size: .85rem; line-height: 1.55;
         white-space: pre-line; animation: subir .6s .3s both;}
.tg-msg .link {color: #6AB3F3;}
.tg-hora {text-align: right; color: #6D7F8F; font-size: .68rem; margin-top: .35rem;
          font-family: var(--mono);}

/* ---------- etapas del proyecto ---------- */
.etapas {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.6rem;
         position: relative; padding-top: 1.6rem;}
.etapas::before {content: ""; position: absolute; top: .38rem; left: 0; right: 0;
                 height: 1px; background: var(--linea2);}
@media (max-width: 900px) {.etapas {grid-template-columns: 1fr;}}
.etapa {position: relative;}
.etapa::before {content: ""; position: absolute; top: -1.6rem; left: 0;
                width: 9px; height: 9px; border-radius: 50%; margin-top: .02rem;
                background: var(--fondo); border: 1px solid var(--suave);}
.etapa.actual::before {background: var(--fuego); border-color: var(--fuego);
                       box-shadow: 0 0 0 4px rgba(255,107,44,.18);}
.etapa .cuando {font: 500 .7rem var(--mono); letter-spacing: .1em;
                text-transform: uppercase; color: var(--tenue);}
.etapa.actual .cuando {color: var(--fuego);}
.etapa h3 {font-weight: 600; font-size: 1.25rem; letter-spacing: -.02em;
           margin: .4rem 0 .35rem; padding: 0; color: var(--tinta);}
.etapa .pregunta {color: var(--suave); margin-bottom: .7rem; font-size: .92rem;}
.etapa ul {margin: 0; padding-left: 1rem;}
.etapa li {font-size: .85rem; color: var(--suave); line-height: 1.55;
           margin-bottom: .2rem;}
.etapa li::marker {color: var(--tenue);}
.etapa .res {margin-top: .9rem; font-size: .86rem; line-height: 1.5; color: var(--tinta);
             border-left: 2px solid var(--linea2); padding: .1rem 0 .1rem .75rem;}
.etapa.actual .res {border-left-color: var(--fuego);}

/* ---------- flujo del modelo ---------- */
.flujo {display: grid; grid-template-columns: repeat(6, 1fr);
        border: 1px solid var(--linea); border-radius: 6px; overflow: hidden;
        margin: .3rem 0 2.4rem;}
@media (max-width: 1000px) {.flujo {grid-template-columns: repeat(2, 1fr);}}
.paso {padding: 1rem 1.05rem 1.1rem; background: var(--panel); position: relative;}
.paso + .paso {border-left: 1px solid var(--linea);}
.paso .k {font: 500 .7rem var(--mono); color: var(--fuego); letter-spacing: .08em;}
.paso b {display: block; font-size: .92rem; color: var(--tinta); font-weight: 600;
         margin: .45rem 0 .3rem;}
.paso span {font-size: .8rem; color: var(--suave); line-height: 1.45;}

.ficha {display: grid; grid-template-columns: auto 1fr; gap: .45rem 1.2rem;
        margin: 0;}
.ficha dt {font: 400 .74rem var(--mono); color: var(--tenue);
           text-transform: uppercase; letter-spacing: .06em; padding-top: .1rem;}
.ficha dd {margin: 0; color: var(--tinta); font: 400 .86rem var(--mono);}

.pie {color: var(--tenue); font-size: .76rem; margin-top: 5rem;
      border-top: 1px solid var(--linea); padding-top: 1.1rem;
      display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;}
.pie b {color: var(--suave); font-weight: 500;}

/* ---------- páginas de pantalla completa ---------- */
[data-testid="stMain"] {scroll-snap-type: y mandatory;}
div[class*="st-key-pag_"] {min-height: 100vh; justify-content: center;
  scroll-snap-align: start; scroll-snap-stop: always;
  padding: 1.3rem 0; box-sizing: border-box; gap: .8rem;}
.sec {padding-top: 0;}
.sec h2 {font-size: clamp(1.3rem, min(2.4vw, 4.6vh), 2.1rem); margin: .5rem 0 .25rem;}
.sec p.sub {margin-bottom: .2rem; font-size: .93rem;}
div.st-key-pag_inicio .hero {padding: min(5vh, 2.6rem) 0 min(3vh, 1.6rem);}
/* Inicio: la barra con la marca va arriba; el resto se centra debajo */
div.st-key-pag_inicio {justify-content: flex-start; padding-top: .6rem;}
div.st-key-pag_inicio > div:nth-child(2) {margin: auto 0;}
.hero h1 {font-size: clamp(1.6rem, min(3.7vw, 6.6vh), 3.25rem); margin: .6rem 0 .8rem;}
.bajada {font-size: clamp(.9rem, 2.4vh, 1.04rem);}
.cifra .n {font-size: clamp(1.4rem, 4.4vh, 2rem);}
.cifra {padding-top: min(2vh, 1.1rem); padding-bottom: min(2vh, 1.15rem);}
/* mapas: el alto sale de la ventana */
.st-key-caja_mapa [data-testid="stElementContainer"],
.st-key-caja_maquina [data-testid="stElementContainer"] {
  height: auto !important; min-height: 0 !important; flex: 0 0 auto !important;}
.st-key-caja_mapa [data-testid="stFullScreenFrame"],
.st-key-caja_mapa [data-testid="stDeckGlJsonChart"],
.st-key-caja_mapa [data-testid="stDeckGlJsonChart"] > div:not(.zoom-mapa) {
  height: clamp(260px, calc(100vh - 11rem), 700px) !important;
  min-height: 0 !important; max-height: none !important;}
.st-key-caja_maquina [data-testid="stFullScreenFrame"],
.st-key-caja_maquina [data-testid="stDeckGlJsonChart"],
.st-key-caja_maquina [data-testid="stDeckGlJsonChart"] > div:not(.zoom-mapa) {
  height: clamp(200px, calc(100vh - 24.5rem), 580px) !important;
  min-height: 0 !important; max-height: none !important;}
.zonas {max-height: clamp(110px, calc(100vh - 25.5rem), 560px) !important;}
.pasos li {margin-bottom: .5rem;}
.etapa li {margin-bottom: .1rem;}
.etapas {padding-top: 1.3rem; gap: 1.4rem;}
.fila {padding: .42rem 0;}
@media (max-width: 1000px), (max-height: 540px) {
  [data-testid="stMain"] {scroll-snap-type: none;}
  div[class*="st-key-pag_"] {min-height: 0; padding: 0;}
  .sec {padding-top: 4rem;}
}

/* ---------- índice lateral (línea de tiempo) ---------- */
@media (min-width: 1001px) {.block-container {padding-right: 4.6rem;}}
#riel {position: fixed; right: 1.5rem; top: 50%; transform: translateY(-50%);
       z-index: 999990; display: flex; flex-direction: column; gap: 1.15rem;
       padding: .5rem 0;}
@media (max-width: 1000px) {#riel {display: none;}}
#riel .riel-linea {position: absolute; right: calc(.35rem + 4px); top: .95rem; bottom: .95rem;
                   width: 1px; background: rgba(255,255,255,.12);}
#riel .riel-prog {position: absolute; left: 0; top: 0; width: 1px; height: 0;
                  background: var(--fuego); transition: height .15s linear;}
/* el índice solo ocupa la columna de puntos: las etiquetas flotan a la
   izquierda sin tapar lo que hay debajo hasta que el puntero toca la línea */
#riel {padding: .5rem .35rem;}
#riel a {position: relative; display: flex; align-items: center;
         justify-content: center; width: 9px; height: 10px;
         text-decoration: none;}
#riel a i {width: 9px; height: 9px; border-radius: 50%; flex: none;
           background: var(--fondo); border: 1px solid var(--tenue);
           position: relative; z-index: 1;
           transition: background .25s, border-color .25s, box-shadow .25s;}
#riel a.pasado i {border-color: var(--fuego);}
#riel a.activo i {background: var(--fuego); border-color: var(--fuego);
                  box-shadow: 0 0 0 4px rgba(255,107,44,.2);}
#riel a span {font: 500 .66rem var(--mono); letter-spacing: .08em;
              text-transform: uppercase; color: var(--suave); white-space: nowrap;
              background: rgba(18,20,24,.94); border: 1px solid var(--linea);
              padding: .24rem .5rem; border-radius: 3px; opacity: 0;
              position: absolute; right: 1.35rem; top: 50%;
              transform: translate(6px, -50%); pointer-events: none;
              transition: opacity .2s, transform .2s, color .2s;}
#riel a span em {font-style: normal; color: var(--tenue); margin-right: .45rem;}
#riel:hover a span {opacity: 1; transform: translate(0, -50%); pointer-events: auto;}
/* abierto, una zona invisible cubre todo el panel (puntos + títulos) para
   que no se cierre al cruzar los huecos; cerrado, no ocupa nada */
#riel::before {content: ""; position: absolute; top: -.6rem; bottom: -.6rem;
               right: 0; width: 15.5rem; pointer-events: none;}
#riel:hover::before {pointer-events: auto;}
#riel a {z-index: 1;}
#riel.elegido a span {opacity: 0 !important; pointer-events: none !important;}
#riel.elegido::before {pointer-events: none !important;}
#riel a:hover span {color: var(--tinta);}
#riel.moviendo a.activo span, #riel a.activo:hover span {opacity: 1; transform: translate(0, -50%);}
#riel a.activo span {color: var(--fuego);}

/* ---------- tarjetas oscuras (sistema común) ---------- */
.cab {display: flex; align-items: center; gap: .55rem; margin-bottom: .2rem;}
.cab .ico {width: 26px; height: 26px; border-radius: 8px; display: grid;
  place-items: center; background: rgba(255,107,44,.12); flex: none;}
.cab .ico svg {width: 15px; height: 15px; fill: none; stroke: #FF6B2C;
  stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round;}
.cab b {font-size: .95rem; font-weight: 600; color: var(--tinta); letter-spacing: -.01em;}
.cab .info {width: 16px; height: 16px; border-radius: 50%; display: inline-grid;
  place-items: center; font: 600 .62rem 'Geist', sans-serif; color: var(--fondo);
  background: var(--tenue); border: 0 !important; cursor: pointer;}
.cab .info:hover, .cab .info.activo {background: var(--brasa); color: var(--fondo);}
.cab .cab-der {margin-left: auto; font: 500 .7rem var(--mono); color: var(--tenue);}
/* la tarjeta mide lo mismo que el mapa y la lista llena lo que sobra */
.st-key-pag_mapa [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] {
  background: var(--panel); border: 1px solid var(--linea); border-radius: 18px;
  padding: 1.1rem 1rem .6rem; gap: .7rem !important; box-sizing: border-box;
  height: clamp(260px, calc(100vh - 11rem), 700px); flex: none;}
.st-key-pag_mapa [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] > div:has(.st-key-lista_zonas) {
  flex: 1 1 0; min-height: 0; display: flex; flex-direction: column;}
.st-key-pag_mapa .st-key-lista_zonas {flex: 1 1 0; min-height: 0; max-height: none !important;
  margin-top: 1rem;}
/* cada fila ocupa todo el ancho de la tarjeta */
.st-key-lista_zonas [data-testid="stElementContainer"], .st-key-lista_zonas [data-testid="stRadio"],
.st-key-lista_zonas [data-testid="stRadio"] > div, .st-key-lista_zonas [role="radiogroup"],
.st-key-lista_zonas [role="radiogroup"] > div {width: 100% !important; max-width: none !important;
  box-sizing: border-box;}
.st-key-pag_mapa .sombra-lista {background: linear-gradient(rgba(18,20,24,0), #121418);}
.st-key-caja_mapa [data-testid="stDeckGlJsonChart"] {border-radius: 18px !important;
  overflow: hidden;}

/* ---------- 03 Tu localidad ---------- */
/* las dos columnas miden lo mismo; la izquierda es una tarjeta */
.st-key-pag_zona .cab {margin-bottom: .8rem;}
.st-key-pag_zona .card-num {margin-bottom: .2rem;}
.st-key-pag_zona [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
  height: clamp(360px, calc(100vh - 9.8rem), 560px); box-sizing: border-box; flex: none;}
.st-key-pag_zona [data-testid="stColumn"]:first-child > [data-testid="stVerticalBlock"],
.st-key-card_epoca, .st-key-card_anio {background: var(--panel);
  border: 1px solid var(--linea); border-radius: 18px; padding: 1rem 1.1rem .8rem;
  box-sizing: border-box; gap: .55rem !important;}
.st-key-pag_zona [data-testid="stColumn"]:first-child > [data-testid="stVerticalBlock"] > div:last-child {
  flex: 1 1 0; min-height: 0;}
.st-key-pag_zona [data-testid="stColumn"]:first-child > [data-testid="stVerticalBlock"] > div:last-child [data-testid="stMarkdown"],
.st-key-pag_zona [data-testid="stColumn"]:first-child > [data-testid="stVerticalBlock"] > div:last-child [data-testid="stMarkdown"] > div,
.st-key-pag_zona [data-testid="stColumn"]:first-child > [data-testid="stVerticalBlock"] > div:last-child [data-testid="stMarkdownContainer"],
.st-key-pag_zona .local {height: 100%;}
.st-key-pag_zona [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] > div:has(.st-key-card_epoca) {
  flex: 1 1 0; min-height: 0;}
.st-key-card_epoca {height: 100%;}
/* los gráficos llenan lo que queda de su tarjeta */
.st-key-card_epoca > div:last-child {flex: 1 1 0; min-height: 0;}
.st-key-card_epoca > div:last-child [data-testid="stMarkdown"],
.st-key-card_epoca > div:last-child [data-testid="stMarkdown"] > div,
.st-key-card_epoca > div:last-child [data-testid="stMarkdownContainer"] {height: 100%;}
/* tarjetas con gráfico que llena su alto (04 en adelante) */
div[class*="st-key-card_g_"] {background: var(--panel); border: 1px solid var(--linea);
  border-radius: 18px; padding: 1rem 1.1rem .8rem; box-sizing: border-box;
  gap: .4rem !important; height: clamp(250px, calc(100vh - 18.5rem), 520px) !important;
  flex: none !important;}
div[class*="st-key-card_g_"] .cab {margin-bottom: .5rem;}
div[class*="st-key-card_g_"] > div:last-child {flex: 1 1 0; min-height: 0;}
div[class*="st-key-card_g_"] > div:last-child [data-testid="stMarkdown"],
div[class*="st-key-card_g_"] > div:last-child [data-testid="stMarkdown"] > div,
div[class*="st-key-card_g_"] > div:last-child [data-testid="stMarkdownContainer"] {height: 100%;}
.gb-bar.fantasma {background: transparent; border: 1px dashed #2A2E35;}
.gb-bar.tu {box-shadow: 0 0 0 2px #ECEAE6;}
.gb-bar .tu-et {color: #ECEAE6 !important; font-size: .66rem !important;}
.gb-eje span.tu {box-shadow: inset 0 0 0 1px #ECEAE6; color: #ECEAE6;}
.gb-eje span.act.tu {background: rgba(255,107,44,.25); color: #FFB35C;}
.resultado {font-size: .95rem; color: var(--suave); min-height: 1.6rem;
  display: flex; align-items: center; gap: .6rem; flex-wrap: wrap;}
.resultado b {color: var(--tinta); font-weight: 500;}
.res-tag {font: 600 .66rem 'Geist Mono', monospace; letter-spacing: .1em; text-transform: uppercase;
  padding: .22rem .55rem; border-radius: 999px;}
.res-tag.ok {background: rgba(91,196,154,.16); color: #5BC49A;}
.res-tag.casi {background: rgba(255,179,92,.16); color: #FFB35C;}
.res-hint {color: var(--tenue); font-size: .86rem;}
/* botones de meses como pastillas */
.st-key-juego [data-testid="stButtonGroup"] {gap: .35rem !important; flex-wrap: wrap;}
.st-key-juego button {border-radius: 999px !important; border: 1px solid rgba(255,255,255,.14) !important;
  background: transparent !important; padding: .25rem .9rem !important; min-height: 0 !important;
  margin: 0 !important;}
.st-key-juego button p {font: 500 .78rem 'Geist Mono', monospace !important;}
.st-key-juego button:hover {border-color: #FF6B2C !important;}
.st-key-juego button[kind$="Active"], .st-key-juego button[aria-checked="true"],
.st-key-juego button[aria-pressed="true"] {background: rgba(255,107,44,.16) !important;
  border-color: #FF6B2C !important; color: #FFB35C !important;}

/* 05 serie: barras finas con bandas de período */
.st-key-card_g_serie {height: clamp(230px, calc(100vh - 21.5rem), 560px) !important;}
.st-key-card_g_seg {height: clamp(230px, calc(100vh - 21.5rem), 520px) !important;}
.sg {display: flex; flex-direction: column; height: 100%; gap: .35rem;}
.sg-ley {display: flex; gap: 1.2rem; font-size: .74rem; color: var(--suave); flex: none;}
.sg-ley i {display: inline-block; width: 14px; height: 3px; border-radius: 2px; margin-right: .4rem;
  vertical-align: middle;}
.sg-area {position: relative; flex: 1 1 0; min-height: 0; border-bottom: 1px solid #2A2E35;}
.sg-area svg {position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible;}
.sg-area .prod {position: absolute; top: 0; bottom: 0; background: rgba(255,107,44,.07);}
.sg-area .cambio {position: absolute; top: 0; bottom: 0; border-left: 1px dashed #5C626C;}
.sg-area .cambio span {position: absolute; top: 0; right: 5px; white-space: nowrap; background: #2A2E35;
  color: #ECEAE6; font: 500 .62rem 'Geist Mono', monospace; padding: .12rem .4rem; border-radius: 4px;}
.sg-hit {position: absolute; inset: 0; display: flex;}
.sg-area .gl {position: absolute; left: 0; right: 0; border-top: 1px solid rgba(255,255,255,.05);}
.sg-area .gl span {position: absolute; left: 0; top: -1.05rem; font: 400 .6rem 'Geist Mono', monospace;
  color: var(--tenue);}
.sg-hit i {flex: 1;} .sg-hit i:hover {background: rgba(255,255,255,.05);}
.sg-eje {position: relative; height: 1rem; flex: none;}
.sg-eje span {position: absolute; transform: translateX(-50%); font: 400 .64rem 'Geist Mono', monospace;
  color: var(--tenue);}
.pk.sg1 .pk-et i {background: #FF6B2C;} .pk.sg2 .pk-et i {background: #9298A2;}
.pk.sg3 .pk-et i {background: #FFB35C;}
.sr {display: flex; flex-direction: column; height: 100%; gap: .35rem;}
.sr-bandas {position: relative; height: 1.9rem; flex: none;}
.sr-bandas .bd {position: absolute; top: 0; bottom: 0; padding: .2rem .5rem; box-sizing: border-box;
  border-left: 2px solid; display: flex; flex-direction: column; justify-content: center;
  overflow: hidden; white-space: nowrap;}
.sr-bandas .bd b {font: 600 .7rem 'Geist', sans-serif; color: var(--tinta); text-overflow: ellipsis;
  overflow: hidden;}
.sr-bandas .bd span {font: 400 .62rem 'Geist Mono', monospace; color: var(--tenue);}
.bd.ent {border-color: #3E434C;} .bd.val {border-color: #FFB35C;} .bd.pru {border-color: #FF6B2C;}
.sr-area {position: relative; flex: 1 1 0; min-height: 0; border-bottom: 1px solid #2A2E35;}
.sr-area .fd {position: absolute; top: 0; bottom: 0;}
.fd.val {background: rgba(255,179,92,.05);} .fd.pru {background: rgba(255,107,44,.07);}
.sr-barras {position: absolute; inset: 1.4rem 0 0 0; display: flex; align-items: flex-end; gap: 1px;}
.sr-barras i {flex: 1; border-radius: 2px 2px 0 0; position: relative; min-width: 1px;}
.sr-barras i.ent {background: #3E434C;} .sr-barras i.val {background: #FFB35C;}
.sr-barras i.pru {background: #FF6B2C;}
.sr-barras i:hover {filter: brightness(1.35);}
.sr-barras i.pin {background: #ECEAE6;}
.sr-barras i.pin::after {content: ""; position: absolute; top: -6px; left: 50%; transform: translateX(-50%);
  width: 10px; height: 10px; border-radius: 50%; background: #ECEAE6; border: 2px solid #121418;}
.sr-barras i em {position: absolute; bottom: calc(100% + 9px); left: 50%; transform: translateX(-50%);
  font: 600 .7rem 'Geist Mono', monospace; font-style: normal; color: #ECEAE6; white-space: nowrap;}
.sr-eje {position: relative; height: 1rem; flex: none;}
.sr-eje span {position: absolute; transform: translateX(-2px); font: 400 .64rem 'Geist Mono', monospace;
  color: var(--tenue);}
.pks {display: grid; grid-template-columns: 10fr 2fr 3fr; gap: .6rem;}
.pks {grid-template-columns: repeat(3, 1fr);}
.pk {background: var(--panel); border: 1px solid var(--linea); border-radius: 14px;
  padding: .7rem .9rem;}
.pk-et {font: 500 .66rem 'Geist Mono', monospace; letter-spacing: .08em; text-transform: uppercase;
  color: var(--suave); display: flex; align-items: center; gap: .45rem;}
.pk-et i {width: 8px; height: 8px; border-radius: 2px;}
.pk.ent .pk-et i {background: #3E434C;} .pk.val .pk-et i {background: #FFB35C;}
.pk.pru .pk-et i {background: #FF6B2C;}
.pk-datos {display: grid; grid-template-columns: repeat(3, 1fr); gap: .4rem; margin-top: .45rem;}
.pk-datos b {display: block; font: 600 1.05rem 'Geist Mono', monospace; color: var(--tinta);
  letter-spacing: -.02em;}
.pk-datos span {font-size: .68rem; color: var(--tenue);}

/* 06 provincias: tarjetas clicables, mismo espacio entre filas y columnas */
div.st-key-pag_provincias {gap: 14px !important;}
div.st-key-pag_provincias > div:first-child {margin-bottom: 14px;}
div[class*="st-key-pv_"] [data-testid="stMarkdown"], div[class*="st-key-pv_"] [data-testid="stMarkdownContainer"],
div[class*="st-key-pv_"] [data-testid="stElementContainer"] {margin-bottom: 0 !important;}
div[class*="st-key-pv_"] .pv {margin: 0;}
.st-key-pag_provincias [data-testid="stHorizontalBlock"] {gap: 14px !important;}
div[class*="st-key-pv_"] {position: relative; gap: 0 !important;}
div[class*="st-key-pv_"] [data-testid="stElementContainer"]:has(button) {position: absolute;
  inset: 0; z-index: 2; margin: 0 !important;}
div[class*="st-key-pv_"] [data-testid="stElementContainer"]:has(button) *,
div[class*="st-key-pv_"] button {width: 100% !important; height: 100% !important;}
div[class*="st-key-pv_"] button {opacity: 0; cursor: pointer;}
.pv {background: var(--panel); border: 1px solid var(--linea); border-radius: 18px;
  padding: clamp(.7rem, 1.8vh, 1.1rem) 1.1rem; box-sizing: border-box;
  height: clamp(150px, calc((100vh - 15rem) / 2), 200px); display: flex;
  flex-direction: column; transition: border-color .15s, transform .15s;}
div[class*="st-key-pv_"]:hover .pv {border-color: rgba(255,107,44,.6);}
div[class*="st-key-pv_"]:hover .pv-ir {opacity: 1;}
.pv.top {background: #FF6B2C; color: #0B0C0E; border-color: #FF6B2C;}
.pv-cab {display: flex; justify-content: space-between; align-items: center; gap: .5rem;}
.pv-cab b {font-weight: 600; font-size: .95rem; color: var(--tinta);}
.pv.top .pv-cab b, .pv.top .pv-n {color: #0B0C0E;}
.pv-pill {font: 500 .64rem 'Geist Mono', monospace; padding: .16rem .5rem; border-radius: 999px;
  background: rgba(255,255,255,.07); color: var(--suave); white-space: nowrap;}
.pv.top .pv-pill {background: rgba(11,12,14,.14); color: #0B0C0E;}
.pv-n {font-weight: 600; letter-spacing: -.05em; line-height: 1; color: var(--tinta);
  font-size: clamp(1.7rem, 5.4vh, 2.8rem); margin: clamp(.4rem, 1.4vh, .8rem) 0 0;}
.pv-n small {font-size: .76rem; letter-spacing: 0; font-weight: 500; color: var(--tenue);
  margin-left: .45rem;}
.pv.top .pv-n small {color: rgba(11,12,14,.65);}
.pv-cmp {display: flex; flex-direction: column; gap: .3rem; margin-top: auto;}
.pv-f {display: grid; grid-template-columns: 5.6rem 1fr 2.2rem; align-items: center; gap: .5rem;}
.pv-f span {font: 400 .64rem 'Geist Mono', monospace; color: var(--tenue);}
.pv-f div {height: 5px; background: rgba(255,255,255,.06); border-radius: 3px; overflow: hidden;}
.pv-f i {display: block; height: 100%; background: #FF6B2C; border-radius: 3px;}
.pv-f.prom i {background: #5C626C;}
.pv-f b {font: 600 .72rem 'Geist Mono', monospace; color: var(--tinta); text-align: right;}
.pv.top .pv-f span {color: rgba(11,12,14,.65);} .pv.top .pv-f b {color: #0B0C0E;}
.pv.top .pv-f div {background: rgba(11,12,14,.15);} .pv.top .pv-f i {background: #0B0C0E;}
.pv.top .pv-f.prom i {background: rgba(11,12,14,.45);}
.pv-pie {display: flex; justify-content: space-between; align-items: center; margin-top: .45rem;}
.pv-cambio {font: 600 .7rem 'Geist Mono', monospace;}
.pv-ir {font: 500 .66rem 'Geist Mono', monospace; color: var(--brasa); opacity: .55;
  transition: opacity .15s;}
.pv.top .pv-ir {color: #0B0C0E;}

/* 07 lo que mira la red: 3 capas + salida */
.st-key-zona_mira {max-width: 460px;}
.cn {display: grid; grid-template-columns: 1fr 1.6rem 1fr 1.6rem 1fr 1.6rem 1.15fr;
  align-items: stretch; height: clamp(260px, calc(100vh - 15.5rem), 470px);}
.cn-op {align-self: center; text-align: center; font: 500 1.2rem 'Geist Mono', monospace;
  color: var(--tenue);}
.cn-tar {background: var(--panel); border: 1px solid var(--linea); border-radius: 18px;
  padding: .9rem 1rem .8rem; display: flex; flex-direction: column; min-width: 0; min-height: 0;}
.cn-tar .cab {margin-bottom: .6rem;}
.cn-tar .cab b {font-size: .88rem;}
/* la grilla llena su tarjeta (cuadrada); el recuadro blanco es 1/15 de su lado */
.cn-img {position: relative; flex: 1 1 0; min-height: 0; container-type: size;
  display: grid; place-items: center;}
.cn-img img {width: min(100cqw, 100cqh); height: min(100cqw, 100cqh);
  image-rendering: pixelated; border-radius: 8px;}
.cn-centro {position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  width: calc(min(100cqw, 100cqh) / 15); height: calc(min(100cqw, 100cqh) / 15);
  outline: 2px solid #ECEAE6; outline-offset: 0; border-radius: 2px; pointer-events: none;}
.cn-pie {font: 400 .68rem 'Geist Mono', monospace; color: var(--tenue); margin-top: .55rem;
  line-height: 1.4;}
.cn-sal {border-color: rgba(255,107,44,.55);}
.cn-res {flex: 1; display: flex; flex-direction: column; justify-content: center; gap: .55rem;}
.cn-num {font-weight: 600; letter-spacing: -.05em; line-height: 1; color: var(--tinta);
  font-size: clamp(2.2rem, 7vh, 3.6rem);}
.cn-num small {font-size: .45em; color: var(--suave); letter-spacing: 0; margin-left: .1rem;}
.cn-res p {font-size: .8rem; color: var(--suave); margin: 0; line-height: 1.45;}
.cn-arq {font: 400 .68rem 'Geist Mono', monospace; color: var(--tenue); line-height: 1.6;
  border-top: 1px solid var(--linea); padding-top: .55rem;}

/* 08 máquina del tiempo */
.st-key-card_maq {background: var(--panel); border: 1px solid var(--linea); border-radius: 18px;
  padding: 1rem 1.1rem .9rem; box-sizing: border-box;
  height: clamp(200px, calc(100vh - 24.5rem), 580px) !important; flex: none !important;}
.mq {display: flex; flex-direction: column; gap: clamp(.3rem, 1vh, .55rem); margin-top: clamp(.2rem, 1vh, .6rem);}
.mq-filas div {font-size: clamp(.72rem, 1.9vh, .8rem) !important;}
.mq-filas {gap: clamp(.12rem, .6vh, .3rem) !important;}
.mq-n {font-weight: 600; letter-spacing: -.05em; line-height: 1; color: var(--tinta);
  font-size: clamp(1.9rem, 6.2vh, 3.6rem);}
.mq-n small {font-size: .45em; color: var(--suave); letter-spacing: 0; margin-left: .1rem;}
.mq-d {font-size: .8rem; color: var(--suave); margin-top: -.2rem;}
.mq-filas {border-top: 1px solid var(--linea); padding-top: .4rem; display: flex;
  flex-direction: column; gap: .3rem;}
.mq-filas div {display: flex; justify-content: space-between; font-size: .8rem; color: var(--tenue);}
.mq-filas b {font: 600 .86rem 'Geist Mono', monospace; color: var(--tinta);}
.mq-filas b.ok {color: #FFB35C;}
.mq-prom {font-size: .76rem; color: var(--tenue); border-top: 1px solid var(--linea); padding-top: .45rem;}
.mq-prom b {color: var(--tinta); font-family: 'Geist Mono', monospace;}
.mq-ley {display: flex; gap: 1rem; font: 400 .68rem 'Geist Mono', monospace; color: var(--tenue);
  margin-top: auto;}
.mq-ley i {display: inline-block; vertical-align: middle; margin-right: .35rem;}
.mq-ley i.sq {width: 14px; height: 8px; border-radius: 2px;
  background: linear-gradient(90deg, #C4341C, #FF6B2C, #FFB35C);}
.mq-ley i.pt {width: 8px; height: 8px; border-radius: 50%; background: #4CC9F0;}
/* barras clicables: un radio por mes dibujado como barra */
.st-key-barras_maq {height: clamp(78px, 14vh, 140px); margin-top: .2rem;}
.st-key-barras_maq [data-testid="stElementContainer"], .st-key-barras_maq [data-testid="stRadio"],
.st-key-barras_maq [data-testid="stRadio"] > div {width: 100% !important; height: 100%;}
.st-key-barras_maq [role="radiogroup"] {position: relative; display: flex !important;
  flex-wrap: nowrap !important; gap: 3px !important; height: clamp(78px, 14vh, 140px) !important;
  align-items: stretch !important; padding-top: 1.3rem !important; box-sizing: border-box !important;
  overflow: visible;
  border-bottom: 1px solid #2A2E35;}
.st-key-barras_maq [role="radiogroup"]::before {content: ""; position: absolute; left: 0; right: 0;
  border-top: 1px dashed #5C626C; pointer-events: none; z-index: 2;}
/* "prom 70 %" arriba de la línea, a la izquierda, adentro del gráfico */
.st-key-barras_maq [role="radiogroup"]::after {position: absolute; left: 0; transform: translateY(-4px);
  background: #2A2E35; color: #ECEAE6; font: 500 .64rem 'Geist Mono', monospace;
  padding: .16rem .4rem; border-radius: 4px; pointer-events: none; z-index: 3; white-space: nowrap;}
.st-key-barras_maq label[data-testid="stRadioOption"]::before {position: absolute; left: 50%;
  transform: translateX(-50%); font: 600 .72rem 'Geist Mono', monospace; color: #FFB35C;
  white-space: nowrap; z-index: 3; pointer-events: none;}
.st-key-barras_maq {box-sizing: border-box;}
.mq-tit {display: flex; align-items: baseline; gap: .8rem; flex-wrap: wrap; margin-top: 1rem;}
.mq-tit b {font-size: .86rem; font-weight: 600; color: var(--tinta);}
.mq-tit span {font: 400 .68rem 'Geist Mono', monospace; color: var(--tenue);}
.st-key-barras_maq [role="radiogroup"] > div {flex: 1 1 0 !important; min-width: 0; height: 100% !important;
  margin: 0 !important; padding: 0 !important;}
.st-key-barras_maq label[data-testid="stRadioOption"] {position: relative; height: 100% !important;
  width: 100%; margin: 0 !important; padding: 0 !important; cursor: pointer; display: block;}
.st-key-barras_maq label[data-testid="stRadioOption"] > div {display: none !important;}
.st-key-barras_maq label[data-testid="stRadioOption"]::after {content: ""; position: absolute;
  bottom: 0; left: 8%; right: 8%; background: #3E434C; border-radius: 3px 3px 1px 1px;
  transition: background .15s;}
.st-key-barras_maq label[data-testid="stRadioOption"]:hover::after {background: #6B7280;}
.st-key-barras_maq [role="radiogroup"] > div:has(input:checked) label::after {background: #FF6B2C;}
.mq-eje {display: flex; gap: 3px; margin: -.35rem 0 0 0;}
.mq-eje span {flex: 1 1 0; min-width: 0; text-align: center; font: 400 .62rem 'Geist Mono', monospace;
  color: var(--tenue); padding: .1rem 0; border-radius: 999px;}
.mq-eje span.ene {color: var(--suave); font-weight: 600;}
.mq-eje span.act {background: rgba(255,107,44,.2); color: #FFB35C;}

/* 09 alertas */
/* grilla común: abajo, alertas = 2 KPIs y bot = 1 KPI; 14 px en todas las direcciones */
.al-kpis {margin: 14px 0 16px; gap: 14px !important; grid-template-columns: repeat(3, 1fr) !important;}
.st-key-pag_alertas [data-testid="stHorizontalBlock"] {gap: 14px !important;}
.st-key-pag_alertas [data-testid="stColumn"]:first-child {flex: 0 0 calc((100% - 28px) * 2 / 3 + 14px) !important;
  width: auto !important; max-width: none !important;}
.st-key-pag_alertas [data-testid="stColumn"]:last-child {flex: 1 1 0 !important; width: auto !important;}
.al-kpis .pk {display: flex; flex-direction: column;}
.al-k {font-weight: 600; letter-spacing: -.04em; line-height: 1; color: var(--tinta);
  font-size: clamp(1.5rem, 4.4vh, 2.2rem); margin: .4rem 0 .2rem;}
.al-k small {font-size: .45em; color: var(--suave); letter-spacing: 0;}
.al-ks {font-size: .7rem; color: var(--tenue);}
.st-key-card_alertas, .st-key-card_bot {background: var(--panel); border: 1px solid var(--linea);
  border-radius: 18px; padding: 1rem 1.1rem .8rem; box-sizing: border-box;
  height: clamp(250px, calc(100vh - 19rem), 430px) !important; flex: none !important;}
.st-key-card_alertas > div:last-child {flex: 1 1 0; min-height: 0;}
.st-key-card_alertas > div:last-child [data-testid="stMarkdown"],
.st-key-card_alertas > div:last-child [data-testid="stMarkdown"] > div,
.st-key-card_alertas > div:last-child [data-testid="stMarkdownContainer"] {height: 100%;
  display: flex; flex-direction: column;}
.al-lista {flex: 1 1 0; min-height: 0; overflow-y: auto; margin-top: .5rem;
  scrollbar-width: thin; scrollbar-color: #2A2E35 transparent; overscroll-behavior: contain;}
.al {display: grid; grid-template-columns: 4.6rem 1fr auto; gap: .7rem; align-items: center;
  padding: .55rem 0; border-bottom: 1px solid var(--linea);}
.al-q b {display: block; font-size: .86rem; font-weight: 500; color: var(--tinta);}
.al-q span, .al-r span {font: 400 .66rem 'Geist Mono', monospace; color: var(--tenue);}
.al-r {text-align: right; font: 600 .84rem 'Geist Mono', monospace; color: var(--tinta);}
.al-r span {display: block; font-weight: 400;}
.al-sep {font: 500 .64rem 'Geist Mono', monospace; letter-spacing: .1em; text-transform: uppercase;
  color: var(--tenue); padding: .6rem 0 .2rem;}
.al-nota {font-size: .76rem; color: var(--tenue); margin-top: .4rem;}
.tg-chico {max-width: none; margin-top: .6rem; padding: .6rem;}
.tg-chico .tg-msg {font-size: .78rem; padding: .55rem .7rem;}
div.st-key-pag_alertas {gap: 14px !important;}
.st-key-pag_alertas [data-testid="stElementContainer"], .st-key-pag_alertas [data-testid="stMarkdown"] {
  margin-bottom: 0 !important;}
.bpasos {display: grid; grid-template-columns: 1fr auto 1fr auto 1fr; align-items: center;
  gap: .4rem; margin-top: .9rem;}
.bpasos::before, .bpasos::after {display: none;}
.bp {display: flex; flex-direction: column; gap: .35rem; align-items: center; text-align: center;}
.bp .ico {width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center;
  background: rgba(255,107,44,.12); flex: none;}
.bp .ico svg {width: 14px; height: 14px; fill: none; stroke: #FF6B2C; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round;}
.bp b {display: block; font-size: .74rem; font-weight: 600; color: var(--tinta); line-height: 1.25;}
.bpasos i {font: 400 .9rem 'Geist Mono', monospace; color: var(--tenue); font-style: normal;}

/* 10 el proyecto */
.mats {display: grid; grid-template-columns: 1fr 1.8rem 1fr 1.8rem 1fr; align-items: stretch;
  margin-top: .2rem;}
.mat {border-radius: 18px; padding: clamp(.9rem, 2.2vh, 1.3rem) 1.2rem; color: #0B0C0E;
  display: flex; flex-direction: column; gap: .35rem; min-width: 0;}
.mat .ket {font: 600 .68rem 'Geist', sans-serif; letter-spacing: .08em; text-transform: uppercase;
  opacity: .8;}
.mat-p {font-weight: 600; letter-spacing: -.03em; line-height: 1.1;
  font-size: clamp(1.15rem, 3.4vh, 1.6rem); margin-top: .2rem;}
.mat-t {font-size: .78rem; opacity: .7;}
.mat-n {font-weight: 600; letter-spacing: -.05em; line-height: 1; margin-top: auto;
  padding-top: .7rem; font-size: clamp(2rem, 6.5vh, 3.3rem);}
.mat-n small {display: block; font-size: .72rem; letter-spacing: 0; font-weight: 500;
  opacity: .65; margin-top: .3rem;}
.mat-pasa {font: 500 .68rem 'Geist Mono', monospace; border-top: 1px solid rgba(11,12,14,.2);
  padding-top: .45rem; margin-top: .4rem; opacity: .85; min-height: 2.75em; box-sizing: content-box;}
.mat .kbtn {align-self: flex-start; margin-top: .55rem; display: inline-flex; align-items: center;
  gap: .5rem; cursor: pointer; background: #0B0C0E; color: #ECEAE6; border-radius: 8px;
  border: 0 !important; padding: .42rem .8rem; font: 600 .66rem 'Geist', sans-serif;
  letter-spacing: .08em; text-transform: uppercase;}
.mat .kbtn b {width: 6px; height: 6px; border-radius: 50%; background: #ECEAE6;}
.mat .kbtn:hover {color: #FFB35C;} .mat .kbtn:hover b {background: #FFB35C;}
.mat-fl {align-self: center; text-align: center; font: 500 1.2rem 'Geist Mono', monospace;
  color: var(--tenue);}
.hall-t {font: 500 .68rem 'Geist Mono', monospace; letter-spacing: .12em; text-transform: uppercase;
  color: var(--tenue); margin: 1.1rem 0 .5rem;}
.halls {display: grid; grid-template-columns: 1fr 1.8rem 1fr 1.8rem 1fr;}
.halls .hall:nth-child(2) {grid-column: 3;} .halls .hall:nth-child(3) {grid-column: 5;}
.mats {margin-top: .55rem !important;}
.hall {background: var(--panel); border: 1px solid var(--linea); border-radius: 14px;
  padding: .8rem 1rem;}
.hall-n {font-weight: 600; letter-spacing: -.04em; color: #FFB35C; line-height: 1;
  font-size: clamp(1.4rem, 4vh, 2rem);}
.hall-d {font-size: .76rem; color: var(--suave); margin-top: .35rem; line-height: 1.4;}
.hall.con {display: flex; align-items: center; border-color: rgba(255,107,44,.45);}
.hall-c {font-size: clamp(.86rem, 2.2vh, 1rem); color: var(--tinta); line-height: 1.45;}

/* 11 cómo funciona */
.mpasos {display: flex; align-items: center; gap: .5rem; flex-wrap: wrap; margin: .7rem 0 .8rem;}
.mpasos > i {color: var(--tenue); font: 400 .85rem 'Geist Mono', monospace; font-style: normal;}
.mp {display: inline-flex; align-items: center; gap: .45rem; padding: .3rem .65rem .3rem .35rem;
  border: 1px solid var(--linea2) !important; border-radius: 999px; font-size: .8rem; color: var(--tinta);}
.mp .ico {width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center;
  background: rgba(255,107,44,.12);}
.mp .ico svg {width: 13px; height: 13px; fill: none; stroke: #FF6B2C; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round;}
.mp:hover, .mp.activo {border-color: #FF6B2C !important; color: #FFB35C;}
.st-key-card_g_comp, .st-key-card_g_esp {height: clamp(260px, calc(100vh - 15rem), 470px) !important;}
.hbs {position: relative; display: flex; flex-direction: column; justify-content: space-around;
  height: 100%; padding-top: 1.4rem; box-sizing: border-box;}
.hb {display: grid; grid-template-columns: 7.2rem 1fr 3.4rem; align-items: center; gap: 0;}
.hb-n {font-size: .82rem; color: var(--suave);}
.hb.act .hb-n {color: var(--tinta); font-weight: 600;}
.hb-b {height: clamp(10px, 2.4vh, 18px); background: rgba(255,255,255,.04); border-radius: 5px; overflow: hidden;}
.hb-b i {display: block; height: 100%; background: #3E434C; border-radius: 5px;}
.hb.act .hb-b i {background: #FF6B2C;}
.hb b {font: 600 .8rem 'Geist Mono', monospace; color: var(--suave); text-align: right;}
.hb.act b {color: #FFB35C;}
.hb-azar {position: absolute; top: 0; bottom: 0; border-left: 1px dashed #5C626C; z-index: 1;
  pointer-events: none;}
.hb-azar span {position: absolute; top: 0; left: 4px; background: #2A2E35; color: #ECEAE6;
  font: 500 .62rem 'Geist Mono', monospace; padding: .12rem .4rem; border-radius: 4px; white-space: nowrap;}
.esp {display: grid; grid-template-columns: auto 1fr; gap: 1rem; height: 100%; align-items: center;}
.esp img {height: clamp(150px, calc(100vh - 22rem), 340px); image-rendering: pixelated; border-radius: 8px;}
.esp-t {display: flex; flex-direction: column; gap: .15rem;}
.eg {display: grid; grid-template-columns: 1fr 4rem 3.6rem 3.6rem; align-items: center;
  padding: .32rem 0; border-bottom: 1px solid var(--linea); font-size: .8rem; color: var(--suave);}
.eg-cab span {font: 400 .62rem 'Geist Mono', monospace; color: var(--tenue); text-transform: uppercase;
  letter-spacing: .06em;}
.eg-n {display: flex; align-items: center; gap: .45rem; color: var(--tinta);}
.eg-n i {width: 9px; height: 9px; border-radius: 2px;}
.eg b {font: 600 .8rem 'Geist Mono', monospace; color: var(--tinta);}
.eg .ok {color: #5BC49A; font-weight: 700;} .eg .no {color: #F04438; font-weight: 700;}
.esp-res {font-size: .8rem; color: var(--suave); margin-top: .6rem; line-height: 1.45;}
.esp-res b {color: var(--tinta);}

/* 12 límites y ficha */
.fin {display: grid; grid-template-columns: 1fr 1.25fr 1fr; gap: 14px; margin-top: .4rem;}
.fin-c {background: var(--panel); border: 1px solid var(--linea); border-radius: 18px;
  padding: 1rem 1.1rem; display: flex; flex-direction: column; gap: .7rem; min-width: 0;}
.lims {display: flex; flex-direction: column; gap: .75rem;}
.lim {display: flex; gap: .65rem; align-items: flex-start;}
.lim .ico, .fin-c .lim .ico {width: 26px; height: 26px; border-radius: 8px; display: grid;
  place-items: center; background: rgba(255,107,44,.12); flex: none;}
.lim .ico svg {width: 14px; height: 14px; fill: none; stroke: #FF6B2C; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round;}
.lim b {display: block; font-size: .84rem; font-weight: 600; color: var(--tinta);}
.lim span {font-size: .76rem; color: var(--tenue); line-height: 1.45;}
.fin .ficha {display: grid; grid-template-columns: auto 1fr; gap: .45rem .9rem; margin: 0;}
.fin .ficha dt {font: 400 .66rem 'Geist Mono', monospace; color: var(--tenue); text-transform: uppercase;
  letter-spacing: .06em; padding-top: .12rem;}
.fin .ficha dd {margin: 0; font: 400 .76rem/1.45 'Geist Mono', monospace; color: var(--tinta);}
.eq b {display: block; font-size: .9rem; font-weight: 600; color: var(--tinta);}
.eq span {font-size: .78rem; color: var(--suave);}
.repo {display: flex; flex-direction: column; gap: .3rem; border-top: 1px solid var(--linea);
  padding-top: .6rem;}
.repo div {display: flex; justify-content: space-between; gap: .5rem; font-size: .74rem;
  color: var(--tenue);}
.repo code {font-size: .72rem !important;}
.repo-link {margin-top: auto; font: 500 .74rem 'Geist Mono', monospace; color: #FFB35C !important;
  text-decoration: none;}
.repo-link:hover {color: #FF6B2C !important;}
.aviso-fin {display: flex; align-items: center; gap: .7rem; flex-wrap: wrap; margin-top: 14px;
  padding: .7rem 1rem; border: 1px solid rgba(255,107,44,.4); border-radius: 12px;
  background: rgba(255,107,44,.06); font-size: .82rem; color: var(--suave);}
.aviso-fin b {color: var(--tinta); font-weight: 500;}
.aviso-fin .tag {font: 500 .64rem 'Geist Mono', monospace; letter-spacing: .08em; text-transform: uppercase;
  color: #FFB35C; border: 1px solid rgba(255,179,92,.5); border-radius: 3px; padding: .1rem .4rem;}
.aviso-fin .aviso-dat {margin-left: auto; font: 400 .66rem 'Geist Mono', monospace; color: var(--tenue);}

/* gráfico de barras en HTML (estilo de la referencia) */
.gb {display: flex; flex-direction: column; height: 100%; min-height: 120px; gap: .45rem;}
.gb.anio {height: clamp(100px, 15vh, 150px); min-height: 0; padding-top: .9rem;}
.st-key-card_anio {padding-bottom: 1rem !important;}
.gb-area {position: relative; flex: 1 1 0; min-height: 0; margin-left: 4.2rem;
  border-bottom: 1px solid #2A2E35;}
.gb.anio .gb-area {margin-left: 0;}
.gb-barras {position: absolute; inset: 1.6rem 0 0 0; display: flex; align-items: flex-end; gap: 2.2%;}
.gb-col {flex: 1; height: 100%; display: flex; align-items: flex-end; justify-content: center;}
.gb-bar {width: 100%; background: #2B2F36; border-radius: 7px 7px 3px 3px; position: relative;
  transition: background .15s;}
.gb-bar:hover {background: #3E434C;}
.gb-bar.act {background: #FF6B2C;}
.gb-bar em {position: absolute; bottom: calc(100% + 6px); left: 50%; transform: translateX(-50%);
  font: 600 .8rem 'Geist Mono', monospace; font-style: normal; color: #FFB35C; white-space: nowrap;}
.gb-bar.fina {width: 42%; border-radius: 4px;}
.gb-bar.fina.act i {position: absolute; top: -5px; left: 50%; width: 10px; height: 10px;
  transform: translateX(-50%); border-radius: 50%; background: #FFB35C; border: 2px solid #121418;}
.gb-bar.fina em {bottom: calc(100% + 9px); font-size: .72rem;}
.gb-prom {position: absolute; left: -4.2rem; right: 0; height: 0; border-top: 1px dashed #5C626C;
  z-index: 1; pointer-events: none;}
.gb-prom span {position: absolute; left: 0; top: 0; transform: translateY(-50%);
  background: #2A2E35; color: #ECEAE6; font: 500 .66rem 'Geist Mono', monospace;
  padding: .18rem .45rem; border-radius: 4px;}
.gb-prom span::after {content: ""; position: absolute; right: -5px; top: 50%; transform: translateY(-50%);
  border: 5px solid transparent; border-right: 0; border-left-color: #2A2E35;}
.gb-eje {display: flex; gap: 2.2%; margin-left: 4.2rem;}
.gb-eje span {flex: 1; text-align: center; font: 400 .68rem 'Geist Mono', monospace;
  color: #5C626C; padding: .12rem 0; border-radius: 999px;}
.gb-eje span.act {background: rgba(255,107,44,.18); color: #FFB35C;}
.gb-eje.extremos {justify-content: space-between; margin-left: 0;}
.gb-eje.extremos span {flex: none;}
.local {display: flex; flex-direction: column; gap: .55rem;}
.local-n {display: flex; align-items: center; gap: .7rem;}
.local .kn2, .card-num {font-weight: 600; letter-spacing: -.05em; line-height: 1;
  font-size: clamp(2rem, 6vh, 3.2rem); color: var(--tinta);}
.local .kn2 small, .card-num small {font-size: .42em; letter-spacing: 0; color: var(--suave);
  margin-left: .2rem; font-weight: 500;}
.card-num small {font-size: .8rem; margin-left: .5rem;}
.card-num {font-size: clamp(1.6rem, 4.6vh, 2.4rem);}
.local-d {font-size: .78rem; color: var(--tenue); margin-top: -.25rem;}
.local-pq {font-size: .76rem; line-height: 1.45; color: var(--suave); margin-top: .15rem;}
.local-pq b {font: 500 .62rem 'Geist Mono', monospace; letter-spacing: .08em;
             text-transform: uppercase; color: #FF6B2C; margin-right: .45rem;}
.tels {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 14px;}
@media (max-width: 900px) {.tels {grid-template-columns: repeat(2, 1fr);}}
.tel {background: var(--panel); border: 1px solid var(--linea); border-radius: 14px;
      padding: .7rem .9rem; display: flex; align-items: baseline; gap: .7rem;}
.tel b {font: 600 1.45rem 'Geist Mono', monospace; color: var(--tinta);}
.tel span {font-size: .78rem; color: var(--tenue); line-height: 1.3;}
.tel.urg {border-color: rgba(255,107,44,.45);}
.tel.urg b {color: #FF6B2C;}
.hacer-nivel {font-size: .72rem; color: var(--tenue); margin: -.2rem 0 .7rem;}
.local-datos {display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem;
  border-top: 1px solid var(--linea); border-bottom: 1px solid var(--linea); padding: .55rem 0;}
.local-datos b {display: block; font: 600 1rem var(--mono); color: var(--tinta);}
.local-datos span {font-size: .7rem; color: var(--tenue); line-height: 1.3; display: block;}
.minimapa {position: relative; flex: 1 1 0; min-height: 80px; border-radius: 12px;
  overflow: hidden; border: 1px solid var(--linea);}
.minimapa img, .minimapa svg {position: absolute; inset: 0; width: 100%; height: 100%;}
.minimapa img {object-fit: cover;}
.minimapa .mm-et {position: absolute; left: 50%; top: calc(50% + 9px); transform: translateX(-50%);
  font: 500 .68rem var(--mono); color: #ECEAE6; text-shadow: 0 1px 3px #000;}

/* ---------- tarjetas KPI de color sólido ---------- */
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem;}
@media (max-width: 1000px) {.kpis {grid-template-columns: repeat(2, 1fr);}}
.kpi {border-radius: 18px; padding: clamp(.9rem, 2.2vh, 1.4rem) clamp(.9rem, 1.4vw, 1.4rem);
  color: #0B0C0E; display: flex; flex-direction: column; min-width: 0;}
.c-fuego {background: #FF6B2C;} .c-brasa {background: #FFB35C;}
.c-hueso {background: #ECEAE6;} .c-grafito {background: #B9BEC6;}
.kpi .ket {font: 600 .7rem 'Geist', sans-serif; letter-spacing: .08em;
  text-transform: uppercase;}
.kpi .kn {font-weight: 600; letter-spacing: -.055em; line-height: 1;
  font-size: clamp(2rem, min(3.6vw, 7.4vh), 3.7rem); margin: clamp(.4rem, 1.4vh, .9rem) 0 .35rem;}
.kpi .kn small {font-size: .55em; letter-spacing: 0; margin: 0 .08em; opacity: .55;}
.kpi .kd {font-size: .8rem; line-height: 1.35; opacity: .68; min-height: 2.2em;}
@media (max-height: 760px) {
  .kpi .kd {min-height: 0; font-size: .74rem;}
  .kpi .kbtn {padding: .38rem .7rem;}
  div.st-key-pag_inicio .hero {padding: .8rem 0 .9rem;}
  .hero h1 {margin: .35rem 0 .5rem;}
  .aviso {margin-top: .7rem;}
  .kpis {gap: .7rem;}
}
.kpi .kg {height: clamp(30px, calc(100vh - 37.5rem), 110px); margin-top: auto; padding-top: .7rem;
  box-sizing: content-box; display: flex; align-items: flex-end;}
.kpi .kpie {display: flex; justify-content: space-between; gap: .5rem;
  font: 500 .64rem 'Geist Mono', monospace; opacity: .7; margin-top: .3rem;}
/* 1) escalones */
.escalones {gap: 0; margin-bottom: 1rem; padding-top: 1.2rem !important;}
.escalones .kb {flex: 1; position: relative; background: rgba(11,12,14,var(--o));
  border-top: 3px solid #FFE3B0;}
.escalones .kb span {position: absolute; bottom: calc(100% + 5px); left: .25rem;
  font: 600 .62rem 'Geist Mono', monospace; color: #0B0C0E;}
.escalones .kb em {position: absolute; top: calc(100% + 3px); left: .25rem; font: 500 .58rem
  'Geist Mono', monospace; font-style: normal; color: rgba(11,12,14,.7);}
/* 2) código de barras con pin */
.codigo {gap: 2px; align-items: flex-end;}
.codigo i {flex: 1; background: rgba(11,12,14,.42); border-radius: 1px; position: relative;}
.codigo i.pin {background: #0B0C0E;}
.codigo i.pin::after {content: ""; position: absolute; top: -6px; left: 50%;
  width: 11px; height: 11px; border-radius: 50%; transform: translateX(-50%);
  background: #FFF6E5; border: 2px solid #0B0C0E;}
/* 3) bloques azar contra CNN */
.bloques {gap: 6px;}
.kblq {flex: 1; border-radius: 3px 3px 0 0;}
.kblq.azar {flex: .7; background: repeating-linear-gradient(90deg, rgba(11,12,14,.5) 0 2px, transparent 2px 5px);
  border-top: 2px solid #0B0C0E;}
.kblq.cnn {background: #0B0C0E; border-top: 3px solid #FF6B2C;}
/* 4) tramos de años */
.tramos {gap: 3px;}
.tramos .kt1, .tramos .kt2 {min-width: 4.3rem;}
.tramos .kt {height: 100%; border-radius: 3px; position: relative; display: flex;
  flex-direction: column; justify-content: flex-end; padding: .35rem .4rem;
  box-sizing: border-box; min-width: 0; overflow: hidden;}
.tramos .kt0 {background: rgba(11,12,14,.82); color: #ECEAE6;}
.tramos .kt1 {background: #FFB35C;}
.tramos .kt2 {background: repeating-linear-gradient(90deg, #FF6B2C 0 2px, rgba(255,107,44,.35) 2px 5px);}
.tramos .kt span {font: 600 .62rem 'Geist Mono', monospace; white-space: nowrap;}
.tramos .kt em {font: 500 .56rem 'Geist', sans-serif; font-style: normal; opacity: .8;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
/* botón "Ver más" */
.kpi .kbtn {align-self: flex-start; margin-top: clamp(.6rem, 1.6vh, 1rem);
  display: inline-flex; align-items: center; gap: .5rem; cursor: pointer;
  background: #0B0C0E; color: #ECEAE6; border-radius: 8px; border: 0 !important;
  padding: .5rem .85rem; font: 600 .68rem 'Geist', sans-serif; letter-spacing: .08em;
  text-transform: uppercase; transition: transform .15s;}
.kpi .kbtn b {width: 6px; height: 6px; border-radius: 50%; background: #ECEAE6;}
.kpi .kbtn:hover {transform: translateY(-1px); color: #FFB35C;}
.kpi .kbtn:hover b {background: #FFB35C;}

/* ---------- zoom propio de los mapas ---------- */
.mapboxgl-ctrl-group, .maplibregl-ctrl-group {display: none !important;}
.zoom-mapa {position: absolute; top: .7rem; right: .7rem; z-index: 5;
  display: flex; flex-direction: column; border-radius: 6px; overflow: hidden;
  border: 1px solid rgba(255,255,255,.14); background: rgba(18,20,24,.92);}
.zoom-mapa button {width: 30px; height: 30px; border: 0; background: transparent;
  color: #ECEAE6; font: 500 1rem 'Geist Mono', monospace; cursor: pointer;}
.zoom-mapa button + button {border-top: 1px solid rgba(255,255,255,.1);}
.zoom-mapa button:hover {background: rgba(255,107,44,.15); color: #FFB35C;}

/* ---------- lista de zonas (selector con estilo de lista) ---------- */
.st-key-pag_mapa [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] {gap: 1rem;}
.leyenda .marcas {margin-top: .45rem;}
/* flecha que salta mientras quede lista por ver */
@keyframes saltar {0%, 100% {transform: translate(-50%, 0);} 50% {transform: translate(-50%, 5px);}}
.flecha-lista {position: absolute; left: 50%; bottom: .2rem; z-index: 3;
  width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center;
  background: #181B20; border: 1px solid rgba(255,255,255,.14); color: #FF6B2C;
  font: 500 .8rem 'Geist Mono', monospace; pointer-events: none;
  animation: saltar 1.2s ease-in-out infinite; transition: opacity .25s;}
.flecha-lista.oculta {opacity: 0;}
.sombra-lista {position: absolute; left: 0; right: 0; bottom: 0; height: 3.2rem;
  pointer-events: none; background: linear-gradient(transparent, #0B0C0E);
  transition: opacity .25s; z-index: 2;}
.sombra-lista.oculta {opacity: 0;}
.leyenda .umbral {position: absolute; top: -3px; bottom: -3px; width: 2px;
                  background: #ECEAE6; border-radius: 1px; transform: translateX(-1px);}
.st-key-lista_zonas {overscroll-behavior: contain;
  max-height: clamp(140px, calc(100vh - 19.5rem), 640px);
  overflow-y: auto; scrollbar-width: thin; scrollbar-color: #2A2E35 transparent;}
.st-key-lista_zonas [role="radiogroup"] {gap: 0 !important; flex-direction: column;
  flex-wrap: nowrap;}
.st-key-lista_zonas [role="radiogroup"] > div {position: relative; width: 100%;
  padding: .62rem .7rem; border-bottom: 1px solid var(--linea); cursor: pointer;
  transition: background .15s;}
.st-key-lista_zonas [role="radiogroup"] > div:hover {background: rgba(255,255,255,.035);}
.st-key-lista_zonas [role="radiogroup"] > div:has(input:checked) {
  background: rgba(255,107,44,.09); box-shadow: inset 2px 0 0 var(--fuego);}
/* toda la fila es clicable: la etiqueta se estira sobre la fila */
.st-key-lista_zonas label[data-testid="stRadioOption"] {margin: 0 !important;
  padding: 0 !important; min-height: 0;}
.st-key-lista_zonas label[data-testid="stRadioOption"]::after {content: "";
  position: absolute; inset: 0;}
.st-key-lista_zonas label[data-testid="stRadioOption"] > div > div:first-child {display: none !important;}
.st-key-lista_zonas label[data-testid="stRadioOption"] p {font-size: .88rem;
  color: var(--tinta); margin: 0; padding: 0;}
.st-key-lista_zonas div:has(> label input:checked) label p {color: var(--brasa);}
.st-key-lista_zonas [data-testid="stRadioCaption"] {padding: .1rem 0 0 !important;
  margin: 0 !important;}
.st-key-lista_zonas [data-testid="stRadioCaption"] p {font: 400 .7rem var(--mono) !important;
  color: var(--tenue) !important; margin: 0;}

/* ---------- términos explicados (subrayado de puntos + ficha lateral) ---------- */
.termino {border-bottom: 1px dotted rgba(236,234,230,.45); cursor: pointer;
          transition: color .15s, border-color .15s; outline: none;}
.termino:hover, .termino:focus-visible, .termino.activo {color: var(--brasa);
          border-bottom-color: var(--brasa);}
#ficha-termino {position: fixed; top: 0; right: 0; bottom: 0; z-index: 999999;
  width: min(440px, 92vw); background: #121418; border-left: 1px solid rgba(255,255,255,.14);
  box-shadow: -24px 0 60px -20px rgba(0,0,0,.8); padding: 2.2rem 2rem 2rem;
  overflow-y: auto; transform: translateX(105%); visibility: hidden;
  transition: transform .28s cubic-bezier(.2,.7,.2,1), visibility 0s .28s;
  font-family: 'Geist', system-ui, sans-serif; color: #ECEAE6;}
#ficha-termino.abierta {transform: none; visibility: visible;
  transition: transform .28s cubic-bezier(.2,.7,.2,1);}
#ficha-termino .ft-rotulo {font: 500 .7rem 'Geist Mono', monospace; letter-spacing: .12em;
  text-transform: uppercase; color: #FF6B2C;}
#ficha-termino h3 {font-size: 1.35rem; font-weight: 600; letter-spacing: -.02em;
  margin: .6rem 0 1rem; color: #ECEAE6;}
#ficha-termino .ft-cuerpo p {color: #9298A2; font-size: .92rem; line-height: 1.65;
  margin: 0 0 .9rem;}
#ficha-termino .ft-cuerpo b {color: #ECEAE6; font-weight: 500;}
#ficha-termino .ft-dato {font: 500 .86rem/1.6 'Geist Mono', monospace; color: #ECEAE6;
  border-left: 2px solid #FF6B2C; padding: .2rem 0 .2rem .8rem; margin: 0 0 1rem;}
#ficha-termino .ft-cerrar {position: absolute; top: 1rem; right: 1rem; width: 2rem;
  height: 2rem; border-radius: 4px; border: 1px solid rgba(255,255,255,.14);
  background: transparent; color: #9298A2; font-size: 1.1rem; cursor: pointer;}
#ficha-termino .ft-cerrar:hover {color: #ECEAE6; border-color: rgba(255,255,255,.3);}

/* ---------- widgets de Streamlit ---------- */
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a {display: none !important;}
div[data-testid="stDataFrame"] {border: 1px solid var(--linea); border-radius: 6px;}
div[data-testid="stExpander"] details {border: 1px solid var(--linea) !important;
                                       background: var(--panel); border-radius: 6px;}
div[data-testid="stExpander"] summary {font-size: .86rem; color: var(--suave);}
div[data-testid="stExpander"] summary:hover {color: var(--tinta);}
div[data-baseweb="select"] > div {background: var(--panel); border-color: var(--linea2);
                                  border-radius: 6px;}
label[data-testid="stWidgetLabel"] p {font: 500 .7rem var(--mono) !important;
  letter-spacing: .1em; text-transform: uppercase; color: var(--tenue) !important;}
div[data-testid="stDeckGlJsonChart"], iframe {border-radius: 6px;}
div[data-testid="stDeckGlJsonChart"] {border: 1px solid var(--linea);}
div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"] {
  font-family: var(--mono); color: var(--fuego);}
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


def rumbo(dlat: float, dlon: float, lat: float) -> str:
    """Punto cardinal (8 rumbos) de un desplazamiento en grados."""
    ang = np.degrees(np.arctan2(dlat, dlon * np.cos(np.radians(lat)))) % 360
    nombres = ["este", "noreste", "norte", "noroeste", "oeste", "suroeste",
               "sur", "sureste"]
    return nombres[int((ang + 22.5) // 45) % 8]


def en_franja(lat: float, lon: float) -> bool:
    """¿Cae en la franja excluida por el filtro de flaring (como en IA 1)?"""
    return lat > FLARING[0][1] and lon > FLARING[0][0]


ICONO = {
    "llama": '<path d="M12 3c1 3.5 4.5 5 4.5 9.5A4.5 4.5 0 0 1 12 17a4.5 4.5 0 0 1-4.5-4.5C7.5 10 9 9 9.5 7c1 1.5 2 2 2.5 2.5C12 7.5 12 5 12 3z"/><path d="M6 21h12"/>',
    "lista": '<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="4.5" cy="6" r="1"/><circle cx="4.5" cy="12" r="1"/><circle cx="4.5" cy="18" r="1"/>',
    "pin": '<path d="M12 21s-6.5-5.6-6.5-11A6.5 6.5 0 0 1 18.5 10c0 5.4-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2.3"/>',
    "barras": '<path d="M5 20V11M10 20V5M15 20v-7M20 20V8"/>',
    "calendario": '<rect x="4" y="5" width="16" height="15" rx="3"/><path d="M4 10h16M9 3v4M15 3v4"/>',
}


def cabecera(icono: str, titulo: str, info: str | None = None,
             extra: str = "") -> str:
    """Encabezado de tarjeta: ícono, título, ⓘ (abre una explicación) y algo a la derecha."""
    i = (f"<span class='info termino' data-t='{info}' tabindex='0' "
         f"aria-label='Qué es'>i</span>" if info else "")
    return (f"<div class='cab'><span class='ico'><svg viewBox='0 0 24 24'>"
            f"{ICONO[icono]}</svg></span><b>{titulo}</b>{i}"
            f"<span class='cab-der'>{extra}</span></div>")


ZOOM_MIN = 2.0          # tope de alejamiento: punto fijo para fijar el zoom exacto


def marca_zoom(caja: str, zoom: float) -> None:
    """Deja en la página el zoom pensado para el alto base del mapa. El JS lo
    lleva al zoom mínimo y sube hasta zoom + log2(alto real / alto base)."""
    import time
    st.markdown(f"<div class='zoom-obj' data-caja='{caja}' data-zoom='{zoom:.3f}' "
                f"data-t='{time.time_ns()}' style='display:none'></div>",
                unsafe_allow_html=True)


def t(clave: str, texto: str) -> str:
    """Palabra con subrayado de puntos; al hacer clic abre su explicación."""
    return f"<span class='termino' data-t='{clave}' tabindex='0'>{texto}</span>"


def chip(texto: str, color: str) -> str:
    """Etiqueta de nivel: texto del color sobre un fondo tenue del mismo."""
    return (f"<span class='chip' style='color:{color};background:{color}1F;"
            f"border:1px solid {color}55'>{texto}</span>")


def seccion(ancla: str, titulo: str, sub: str) -> None:
    """Encabezado de página: rótulo con el número del índice, título y bajada."""
    st.markdown(f"<div class='sec aparece'><div class='sec-et' id='{ancla}'>"
                f"<b>{NUMERO[ancla]}</b>{ROTULO[ancla]}</div><h2>{titulo}</h2>"
                f"<p class='sub'>{sub}</p></div>", unsafe_allow_html=True)


def tema_altair(grafico: alt.Chart) -> alt.Chart:
    """Estilo común de los gráficos: oscuro, ejes mínimos, cifras en mono."""
    return (grafico.configure_view(stroke=None)
            .configure(background="transparent", font="Geist")
            .configure_axis(labelColor=SUAVE, titleColor=TENUE, gridColor=GRILLA,
                            domainColor=EJE, tickColor=EJE, labelFontSize=11,
                            labelFont="Geist Mono", titleFontSize=11,
                            titleFontWeight=400, titlePadding=10)
            .configure_legend(labelColor=SUAVE, titleColor=SUAVE,
                              labelFont="Geist", labelFontSize=12,
                              symbolType="square", symbolSize=80,
                              columnPadding=22)
            .configure_title(color=TINTA, font="Geist"))


def png_url(rgba: np.ndarray, escala: int = 2) -> str:
    """Arreglo RGBA a data URL PNG (para mapas chicos)."""
    im = Image.fromarray(rgba, "RGBA")
    im = im.resize((im.width * escala, im.height * escala), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


TIERRA = (30, 33, 39, 255)   # tierra analizada en los mapas chicos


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
    rgba[mascara] = TIERRA
    sel = _hist["t"] == t_idx
    ff, cc = _hist["f"][sel], _hist["c"][sel]
    for df_, dc in ((0, 0), (1, 0), (0, 1), (1, 1)):    # puntos de 2 × 2
        rgba[np.clip(ff + df_, 0, mascara.shape[0] - 1),
             np.clip(cc + dc, 0, mascara.shape[1] - 1)] = (255, 122, 52, 255)
    return png_url(rgba, escala=2)


@st.cache_data
def mapa_chico_pronostico(_df: pd.DataFrame, mes: str,
                          mascara: np.ndarray) -> str:
    """Mapa chico del pronóstico, con la misma escala de color que el grande."""
    base = np.zeros(mascara.shape + (4,), dtype=np.float32)
    base[mascara] = TIERRA
    color = colorear(_df.r.to_numpy()).astype(np.float32)
    a = color[:, 3:4] / 255
    base[_df.f, _df.c, :3] = color[:, :3] * a + base[_df.f, _df.c, :3] * (1 - a)
    return png_url(base.astype(np.uint8), escala=4)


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
    """Límites provinciales y rótulos de localidades (para mapa oscuro)."""
    capas = [pdk.Layer("GeoJsonLayer", provincias_geo(), stroked=True,
                       filled=False, get_line_color=[255, 255, 255, 46],
                       line_width_min_pixels=1)]
    if rotulos:
        # Los pueblos dentro de la franja excluida van apagados: ahí no hay
        # pronóstico.
        rot = pd.DataFrame([{"nombre": corto(n), "lat": la, "lon": lo,
                             "color": [130, 136, 146, 150] if en_franja(la, lo)
                             else [236, 234, 230, 220]}
                            for n, _, la, lo in LOCALIDADES if n in ROTULOS])
        capas += [
            pdk.Layer("ScatterplotLayer", data=rot, get_position="[lon, lat]",
                      get_radius=1, radius_min_pixels=2,
                      get_fill_color="color"),
            pdk.Layer("TextLayer", data=rot, get_position="[lon, lat]",
                      get_text="nombre", get_size=12,
                      get_color="color", get_pixel_offset=[7, 0],
                      get_text_anchor="'start'",
                      get_alignment_baseline="'center'",
                      font_family=pdk.types.String("Geist, Inter, sans-serif"),
                      character_set=pdk.types.String(CARACTERES),
                      font_settings={"sdf": True}, outline_width=4,
                      outline_color=[11, 12, 14, 235])]
    return capas


TOOLTIP = {"html": "<div style='font-weight:600'>{titulo}</div>"
                   "<div style='color:#9298A2;margin-top:3px;"
                   "font-family:Geist Mono,monospace;font-size:12px'>{detalle}</div>",
           "style": {"backgroundColor": "#181B20", "color": "#ECEAE6",
                     "border": "1px solid rgba(255,255,255,.14)",
                     "borderRadius": "6px", "padding": "9px 11px",
                     "fontSize": "13px", "fontFamily": "Geist, sans-serif",
                     "boxShadow": "0 12px 30px -12px rgba(0,0,0,.7)"}}
MAPA_BASE = pdk.map_styles.CARTO_DARK_NO_LABELS

# ------------------------------------------------------------------ cálculos
df, meta = riesgo_actual()
H = historia()
PR = prueba()


@st.cache_data
def senales_mes(mes: str) -> dict:
    """Fuego reciente e historia de cada zona (lo que mira la CNN), en grillas."""
    return senales(DATOS / "historia.npz", mes)


SEN = senales_mes(meta["mes"])
df["por_que"] = [frase_celda(SEN, a, b) for a, b in zip(df.f, df.c)]
df["detalle"] = df.detalle + "<br><span style='font-family:Geist,sans-serif'>" \
    + df.por_que + "</span>"
alto = df[df.r >= 1]
focos, estado_focos = focos_24h()
met = meta["metricas"].get("test", {})
mes_largo = f"{meta['mes_texto']} de {meta['anio']}"
serie = H["serie"]
mismo_mes = serie[(serie.m == meta["mes_num"]) & (serie.anio <= 2025)]
esperadas = float(df.prob.sum())               # zonas que se espera con foco
prom_mes = float(mismo_mes.zonas.mean())
max_mes = mismo_mes.loc[mismo_mes.zonas.idxmax()]
veces_azar = met.get("pr_auc", 0) / max(met.get("tasa_pos", 1), 1e-9)

zonas = (alto.groupby(["localidad", "provincia"])
         .agg(celdas=("prob", "size"), maximo=("prob", "max"),
              lat=("lat", "mean"), lon=("lon", "mean"), km=("km", "median"))
         .reset_index().sort_values(["celdas", "maximo"], ascending=False)
         .reset_index(drop=True))
# Las zonas se nombran por la localidad más cercana, que puede estar lejos
# (meseta vacía) o incluso dentro de la franja excluida: se dice a qué
# distancia y hacia dónde quedan.
_pos = {n: (la, lo) for n, _, la, lo in LOCALIDADES}
zonas["rumbo"] = [rumbo(r.lat - _pos[r.localidad][0], r.lon - _pos[r.localidad][1],
                        r.lat) for r in zonas.itertuples()]
zonas["excluida"] = [en_franja(*_pos[l]) for l in zonas.localidad]
# Si el pueblo quedó dentro de la franja excluida, el grupo no puede llevar su
# nombre a secas (en el mapa el pueblo está en la zona gris): se nombra por el
# rumbo, "Sur de Choele Choel".
zonas["nombre"] = [f"{r.rumbo.capitalize()} de {corto(r.localidad)}" if r.excluida
                   else corto(r.localidad) for r in zonas.itertuples()]
top3 = [f"el {r.rumbo} de <em>{corto(r.localidad)}</em>" if r.excluida
        else f"<em>{corto(r.localidad)}</em>" for r in zonas.head(3).itertuples()]

# ------------------------------------------------------------------ provincias (datos)
@st.cache_data
def resumen_provincias(_df: pd.DataFrame, _h: dict, mes: str) -> pd.DataFrame:
    """Por provincia: zonas en riesgo alto, fuego del último año contra el
    promedio 2012-2025 y la caja geográfica (para acercar el mapa)."""
    kp = _h["provincia"][_df.f, _df.c]
    ult12 = set(serie.clave.iloc[-12:])
    t_ult = np.isin(_h["meses"][_h["t"]], list(ult12))
    t_hist = np.array([int(m[:4]) <= 2025 for m in _h["meses"][_h["t"]]])
    pv_t = _h["provincia"][_h["f"], _h["c"]]
    filas = []
    for k, nombre in enumerate(_h["provincias"]):
        sub = _df[kp == k]
        if not len(sub):
            continue
        filas.append({"prov": nombre, "zonas": len(sub), "alto": int((sub.r >= 1).sum()),
                      "pct_alto": float((sub.r >= 1).mean()),
                      "ultimo": int((t_ult & (pv_t == k)).sum()),
                      "prom": float((t_hist & (pv_t == k)).sum() / 14),
                      "lat0": sub.lat.min(), "lat1": sub.lat.max(),
                      "lon0": sub.lon.min(), "lon1": sub.lon.max()})
    out = pd.DataFrame(filas).sort_values("alto", ascending=False).reset_index(drop=True)
    out["cambio"] = out.ultimo / out.prom.clip(lower=1e-9) - 1
    return out


PROV = resumen_provincias(df, H, meta["mes"])


def ir_a_provincia(nombre: str) -> None:
    """Clic en una tarjeta de provincia: el mapa se acerca a ella."""
    st.session_state["prov_mapa"] = nombre
    st.session_state["zona_elegida"] = None   # sin selección: tocar "Toda la Patagonia" vuelve
    st.session_state["ir_a"] = "mapa"


# ------------------------------------------------------------------ KPIs
@st.cache_data
def acierto_prueba(_pr: dict, _h: dict, mascara: np.ndarray, umbral: float,
                   clave: str) -> pd.DataFrame:
    """Por mes de prueba: zonas con fuego y qué parte estaba en riesgo alto."""
    t_de = {m: i for i, m in enumerate(_h["meses"])}
    ff, cc = np.nonzero(mascara)
    filas = []
    for i, m in enumerate(_pr["meses"]):
        sel = _h["t"] == t_de[m]
        obs = np.zeros(mascara.shape, dtype=bool)
        obs[_h["f"][sel], _h["c"][sel]] = True
        o = obs[ff, cc]
        filas.append({"mes": m, "zonas": int(o.sum()),
                      "acierto": float((o & (_pr["prob"][i] >= umbral)).sum()
                                       / max(o.sum(), 1))})
    return pd.DataFrame(filas)


SIGLA = {"Río Negro": "RN", "Buenos Aires": "BA", "Chubut": "CH",
         "Neuquén": "NQ", "Santa Cruz": "SC", "Tierra del Fuego": "TF",
         "La Pampa": "LP", "Mendoza": "MZ"}


def kpi_html() -> str:
    """Las 4 tarjetas de Inicio: número grande, una línea y un minigráfico."""
    # 1) riesgo alto por provincia: barras escalonadas
    k_prov = H["provincia"][alto.f, alto.c]
    nombres = np.where(k_prov >= 0, H["provincias"][np.clip(k_prov, 0, None)], "?")
    por_prov = pd.Series(nombres).value_counts().head(6)
    tope = por_prov.max()
    barras = "".join(
        f"<div class='kb' style='height:{max(v / tope * 100, 9):.0f}%;"
        f"--o:{1 - k * .14:.2f}'><span>{num(v)}</span><em>{SIGLA.get(n, n[:2])}</em></div>"
        for k, (n, v) in enumerate(por_prov.items()))
    # 2) acierto por mes de prueba: código de barras con un pin en el mejor mes
    linea = ""
    if PR is not None:
        ac = acierto_prueba(PR, H, H["etiqueta"], meta["umbral"], meta["mes"])
        ac = ac[ac.zonas >= 20].reset_index(drop=True) if (ac.zonas >= 20).sum() > 10 else ac
        mejor = int(ac.acierto.idxmax())
        linea = "".join(
            f"<i style='height:{max(a, .04) * 100:.0f}%'"
            + (" class='pin'" if k == mejor else "") + "></i>"
            for k, a in enumerate(ac.acierto))
        m_mejor = ac.mes.iloc[mejor]
        pie2 = (f"<div class='kpie'><span>mejor mes: {MES_CORTO[int(m_mejor[5:]) - 1]} "
                f"{m_mejor[:4]} · {pct(ac.acierto.iloc[mejor], 0)}</span>"
                f"<span>2024 → 2026</span></div>")
    # 3) PR-AUC: azar contra CNN
    azar, cnn = met.get("tasa_pos", 0), met.get("pr_auc", 0)
    # 4) cubo: división por años
    anios = [("Entrenamiento", 2012, 2021), ("Validación", 2022, 2023),
             ("Prueba", 2024, int(H["meses"][-1][:4]))]
    total = sum(b - a + 1 for _, a, b in anios)
    tramos = "".join(
        f"<div class='kt kt{k}' style='flex:{b - a + 1}'><span>{a}"
        f"{'' if a == b else f'–{str(b)[2:]}'}</span><em>{n}</em></div>"
        for k, (n, a, b) in enumerate(anios))
    boton = lambda clave: (f"<span class='kbtn termino' data-t='{clave}' "
                           f"tabindex='0'><b></b>Ver más</span>")
    return f"""
<div class="kpis aparece d3">
  <div class="kpi c-fuego">
    <div class="ket">Riesgo alto</div>
    <div class="kn">{num(len(alto))}</div>
    <div class="kd">zonas marcadas para {meta['mes_texto']}</div>
    <div class="kg escalones">{barras}</div>
    {boton('riesgo-alto')}
  </div>
  <div class="kpi c-brasa">
    <div class="ket">Anticipadas</div>
    <div class="kn">{num(met.get('recall', 0) * 100)}%</div>
    <div class="kd">de las zonas con fuego en 2024-2026 estaban marcadas</div>
    <div class="kg codigo">{linea}</div>{pie2 if linea else ''}
    {boton('anticipadas')}
  </div>
  <div class="kpi c-hueso">
    <div class="ket">Contra el azar</div>
    <div class="kn">{num(veces_azar)}×</div>
    <div class="kd">mejor que el azar ordenando zonas por riesgo</div>
    <div class="kg bloques">
      <div class="kblq azar" style="height:{max(azar / max(cnn, 1e-9) * 100, 4):.0f}%"></div>
      <div class="kblq cnn" style="height:100%"></div></div>
    <div class="kpie"><span>azar {num(azar, 3)}</span><span>CNN {num(cnn, 3)} · PR-AUC</span></div>
    {boton('pr-auc')}
  </div>
  <div class="kpi c-grafito">
    <div class="ket">Cubo de datos</div>
    <div class="kn">{num(len(df))}<small>×</small>{num(len(H['meses']))}</div>
    <div class="kd">zonas × meses, de 2012 a {H['meses'][-1][:4]}</div>
    <div class="kg tramos">{tramos}</div>
    {boton('cubo')}
  </div>
</div>"""


# ------------------------------------------------------------------ glosario
# Explicaciones a fondo de los términos subrayados: (título, html).
_pm = serie[serie.anio <= 2025].groupby("m").agg(focos=("focos", "mean"), zonas=("zonas", "mean"))
_ver, _inv = _pm.loc[[12, 1, 2]], _pm.loc[[8, 9]]

_prec = met.get("precision", 0)
GLOSARIO = {
    "esperadas": ("Zonas con foco esperadas", f"""
<p>Para cada una de las {num(len(df))} zonas el modelo da una probabilidad de
que haya <b>al menos un foco</b> en el mes. Sumando esas probabilidades se
obtiene cuántas zonas se espera que tengan fuego: es el valor esperado de una
suma de eventos sí/no.</p>
<div class="ft-dato">{meta['mes_texto']} {meta['anio']}: {num(esperadas)} zonas esperadas<br>
promedio de {meta['mes_texto']} 2012-2025: {num(prom_mes)}<br>
máximo: {num(max_mes.zonas)} ({int(max_mes.anio)})</div>
<p>No dice <b>cuáles</b> zonas van a tener fuego, sino cuántas en total. Sirve
para comparar el mes con la historia: este {meta['mes_texto']} viene
{'por debajo' if esperadas < prom_mes else 'por encima'} de lo habitual.</p>"""),
    "riesgo-alto": ("Riesgo alto", f"""
<p>Una zona está en riesgo alto cuando su probabilidad de foco supera el
<b>umbral de {pct(meta['umbral'], 2)}</b>. Parece bajo, pero en un mes
cualquiera solo el {pct(met.get('tasa_pos', 0), 1)} de las zonas tiene fuego:
una zona en riesgo alto tiene unas {num(meta['umbral'] / max(met.get('tasa_pos', 1), 1e-9))}
veces la probabilidad promedio.</p>
<p>El umbral se eligió en <b>validación (2022-2023)</b>, no en la prueba, para
que el modelo marque <b>7 de cada 10</b> zonas que después tuvieron fuego. Es
una decisión de dominio: se prefiere una falsa alarma a un foco no
anticipado.</p>
<div class="ft-dato">costo: precisión {pct(_prec, 0)} → de cada {num(1 / max(_prec, 1e-9))}
zonas marcadas, ~1 tiene fuego</div>"""),
    "anticipadas": ("Zonas anticipadas (recall)", f"""
<p>De todas las zonas-mes de <b>2024-2026</b> que tuvieron al menos un foco, el
<b>{pct(met.get('recall', 0), 0)}</b> estaba marcada en riesgo alto en el
pronóstico de ese mes. Es el <b>recall</b> o sensibilidad del modelo.</p>
<p>Se mide en el período de <b>prueba</b>: 35 meses que el modelo no vio al
entrenar ni al elegir el umbral. Por eso es una estimación honesta de cómo
funciona con datos nuevos.</p>
<div class="ft-dato">recall = zonas con fuego marcadas / zonas con fuego</div>"""),
    "pr-auc": ("PR-AUC", f"""
<p>Solo el <b>{pct(met.get('tasa_pos', 0), 2)}</b> de las zonas-mes tiene
fuego. Un modelo que dijera siempre "no hay fuego" acertaría el 99,5 % de las
veces: la exactitud (<i>accuracy</i>) no sirve para medir nada acá.</p>
<p>La <b>PR-AUC</b> es el área bajo la curva de precisión contra recall al
mover el umbral. Resume qué tan bien el modelo ordena las zonas de más a menos
riesgo, mirando solo a los positivos. Su valor para un modelo al azar es igual
a la tasa de positivos.</p>
<div class="ft-dato">azar: {num(met.get('tasa_pos', 0), 3)} · CNN: {num(met.get('pr_auc', 0), 3)} → {num(veces_azar)}× el azar<br>
ROC-AUC: {num(met.get('roc_auc', 0), 2)} (optimista con clases tan desbalanceadas)</div>"""),
    "franja": ("Franja excluida por flaring", """
<p>En la cuenca de <b>Vaca Muerta</b> las petroleras queman gas en antorchas
(<i>flaring</i>). El satélite las ve como focos de calor: en IA 1, el
<b>56,7 %</b> de las detecciones eran antorchas, no incendios (activas los doce
años, ~80 % de noche, con confianza del sensor muy baja).</p>
<p>Se probó separarlas por su firma espectral y no funcionó, así que se usa un
filtro geográfico, el mismo de IA 1: se excluye todo lo que está <b>al norte de
−39,5° y al este de −70°</b>.</p>
<div class="ft-dato">excluido: lat > −39,5° y lon > −70°</div>
<p>Es un filtro grueso: además de Vaca Muerta deja afuera Neuquén capital, el
<b>Alto Valle</b>, el <b>Valle Medio</b> y el sur de Buenos Aires, donde también
hay quemas reales. Por eso, si una zona queda cerca de un pueblo de la franja, se
nombra por el rumbo ("Sur de Choele Choel"). Una mejora posible: excluir solo
las celdas con detecciones persistentes todo el año.</p>"""),
    "radio": ("Radio de 30 km", f"""
<p>Para cada localidad se miran las zonas de ~11 km cuyo centro queda a menos
de <b>{RADIO_KM} km</b> del pueblo: unas 20 a 30 zonas, según la costa y la
franja excluida.</p>
<p>El número grande es el de la <b>zona más expuesta</b> (el máximo), no el
promedio: un foco en cualquiera de esas zonas le importa al pueblo, y el
promedio diluiría una zona de riesgo alto entre zonas sin riesgo.</p>
<div class="ft-dato">el radio es una elección de la app, no del modelo<br>
(constante RADIO_KM en app.py)</div>
<p>La historia ("años con fuego", "último foco") cuenta los focos observados por
el satélite en esas mismas zonas entre 2012 y 2025.</p>"""),
    "dos-temporadas": ("Dos temporadas de fuego", f"""
<p>Contar <b>focos</b> y contar <b>zonas con fuego</b> no da lo mismo, y la
diferencia muestra dos temporadas:</p>
<p><b>Verano (diciembre a febrero).</b> Pocas zonas, pero cada una con muchísimas
detecciones: incendios grandes que arden durante días, sobre todo en bosques y
pastizales con combustible seco.</p>
<div class="ft-dato">verano: {num(_ver.focos.sum() / _ver.zonas.sum(), 0)} detecciones por zona con fuego<br>
fin de invierno: {num(_inv.focos.sum() / _inv.zonas.sum(), 0)} detecciones por zona con fuego</div>
<p><b>Fin de invierno (agosto y septiembre).</b> La mayor cantidad de zonas
distintas con algún foco, pero chicos: en general quemas agrícolas y de
pastizales en los valles y el este.</p>
<p>Para el modelo importa la segunda mirada: predice <b>dónde</b> va a haber
fuego, no cuánto.</p>"""),
    "al-menos-uno": ("Al menos un foco por zona", f"""
<p>El modelo no predice cuántos focos va a haber, sino algo binario: para cada
zona de ~11 km y cada mes, <b>¿hubo al menos un foco (1) o ninguno (0)?</b></p>
<p>La cantidad de detecciones es muy despareja: una sola zona puede tener
cientos en un mes (el satélite pasa varias veces sobre el mismo incendio
grande), mientras que casi todas tienen cero. Predecir la cantidad sería
dominado por esos pocos incendios grandes.</p>
<div class="ft-dato">máximo en una zona-mes: {num(int(H['n'].max()))} detecciones<br>
zonas-mes con al menos un foco: {pct(met.get('tasa_pos', 0), 2)}</div>
<p>Por eso se evalúa con PR-AUC y recall: lo que importa es ordenar bien las
zonas y no perderse las que van a tener fuego.</p>"""),
    "division": ("División temporal", f"""
<p>Los datos se parten <b>por años</b>, en orden, nunca al azar:</p>
<div class="ft-dato">entrenamiento 2012-2021 → la red aprende sus pesos<br>
validación 2022-2023 → se elige arquitectura, épocas y umbral<br>
prueba 2024-2026 → se mide una sola vez, al final</div>
<p>El fuego de un mes se parece mucho al del mes anterior y al de las zonas
vecinas. Si se mezclaran meses al azar, el modelo vería en entrenamiento meses
"pegados" a los de prueba y la métrica saldría inflada. Partiendo por años, la
prueba simula el uso real: pronosticar un futuro que nunca vio.</p>
<p>Además se hizo una <b>validación espacial</b>: se entrenó sin cinco bloques del
mapa y se midió ahí (página Cómo funciona).</p>"""),
    "porque": ("¿De dónde sale el «por qué»?", f"""
<p>La red mira, para cada zona, un recuadro de 15 × 15 zonas (unos 80 km
alrededor) con los focos del último mes y la historia de ese mes del año. El
«por qué» resume esas mismas dos entradas en una frase:</p>
<div class="ft-dato">fuego reciente: zonas con focos a menos de 80 km el mes pasado<br>
historia: años de 2012 a 2025 con fuego en {meta['mes_texto']}, en la zona o cerca</div>
<p>Describe <b>los datos que recibe la red</b>, no su funcionamiento interno
(eso sería un método como SHAP). Cuanto más fuego reciente y más historia, más
alto suele salir el riesgo: en el mapa de este mes, cada una de las dos
señales se relaciona con el riesgo pronosticado con una correlación de
alrededor de 0,5.</p>"""),
    "firenova": ("PatagonIA y FireNova", """
<p><b>FireNova</b> es un proyecto de estudiantes de Técnico en Computación del
Instituto Nuestra Señora de Fátima (CABA), finalista del Zayed Sustainability
Prize 2027. Pone sensores de bajo costo en el terreno que miden temperatura,
humedad, gases y viento, y avisa con la <i>regla de los 30</i>: más de 30 °C,
viento de más de 30 km/h y humedad de menos del 30 %.</p>
<div class="ft-dato">FireNova: un punto, ahora, con umbrales fijos y datos propios<br>
PatagonIA: toda la región, el mes que viene, aprendido de 15 años de satélite</div>
<p>No compiten: FireNova mide lo que pasa en un lugar y PatagonIA pronostica
dónde mirar. Sus sensores podrían <b>confirmar en el terreno</b> lo que el
modelo marca como riesgo alto, y sus mediciones servirían como etiquetas más
limpias que las detecciones satelitales, que pierden focos chicos o bajo
nubes. Es una línea de trabajo futuro.</p>
<p>De FireNova tomamos dos ideas: que el riesgo se explique en una frase
(el <b>por qué</b> de cada zona) y que el mapa termine en una acción
(<b>¿Qué hago con este pronóstico?</b>). Los umbrales fijos no: 30 °C no
significa lo mismo en Chubut que en Córdoba.</p>"""),
    "nrt": ("Datos en tiempo casi real", f"""
<p>NASA FIRMS publica los focos VIIRS en dos versiones. El <b>archivo
estándar</b> es la versión definitiva, revisada, y llega con unos meses de
atraso. Los datos en <b>tiempo casi real</b> (NRT) están disponibles en horas,
pero son preliminares.</p>
<div class="ft-dato">hasta agosto de 2026: archivo estándar<br>
desde fines de agosto: tiempo casi real (S-NPP, y desde noviembre también NOAA-20)</div>
<p>Los datos casi reales pueden contar <b>de menos</b>. Parte de la baja del
último año frente al promedio puede venir de la fuente y no de menos fuego.
La app y el bot usan estos datos porque son los únicos disponibles al momento.</p>"""),
    "recuadro": ("Recuadro de 15 × 15", """
<p>La CNN no mira el mapa entero. Para pronosticar una zona toma un recuadro de
<b>15 × 15 zonas</b> centrado en ella: 1,5° de lado, unos <b>165 km</b>.</p>
<p>Así aprende patrones locales que se repiten en toda la Patagonia: que un foco
aislado no pesa lo mismo que un frente de fuego, que el fuego se contagia a
las zonas vecinas y que algunos lugares se queman todos los años en la misma
época. Como los mismos filtros se aplican en cualquier lugar, la red funciona
también en zonas que no vio al entrenar (validación espacial).</p>
<div class="ft-dato">3 capas por recuadro: focos del último mes · tierra · climatología<br>
fuera de la grilla (mar, otro país) se rellena con ceros</div>"""),
    "memoria": ("¿Y los meses anteriores?", f"""
<p>Se probó darle a la red <b>memoria</b>: una LSTM que lee los últimos 6 meses
de cada zona, y una CNN + LSTM que lee 6 recuadros seguidos. Ninguna superó a la
CNN que mira solo el último mes.</p>
<div class="ft-dato">CNN (último mes): PR-AUC 0,154<br>CNN + LSTM (6 meses): 0,145<br>
LSTM (6 meses): 0,140</div>
<p>La señal útil está en el <b>patrón espacial del fuego reciente</b> y en la
<b>estacionalidad</b> (la climatología del mes); los meses anteriores no agregan
información que la red pueda aprovechar. Agregar clima de NASA POWER tampoco
mejoró.</p>"""),
    "falsas-alarmas": ("Falsas alarmas", f"""
<p>Son las zonas que el modelo marcó en riesgo alto y que ese mes <b>no</b>
tuvieron fuego. Es la otra cara de anticipar: para atrapar 7 de cada 10 zonas
con fuego, el modelo marca muchas más de las que después se queman.</p>
<div class="ft-dato">precisión en prueba: {pct(met.get('precision', 0), 1)}<br>
de cada {num(1 / max(met.get('precision', 1e-9), 1e-9))} zonas marcadas, ~1 tiene fuego</div>
<p>Es una decisión: en incendios cuesta más un foco no anticipado que una
alarma de más. Además, una zona marcada sin fuego no es un error grosero: el
riesgo era real y ese mes no se dio (o el satélite no lo vio por nubes o humo).</p>"""),
    "bot": ("El bot de alertas", """
<p>Es un programa que corre solo en <b>GitHub Actions</b>, desde este mismo
repositorio, sin servidor propio.</p>
<div class="ft-dato">cada hora (minuto 17): focos nuevos → Telegram<br>
cada día 8:53 (Argentina): resumen de las últimas 24 h<br>
cada mes, día 3: recalcula el mapa de riesgo con la CNN</div>
<p>Pide a NASA FIRMS los focos VIIRS de las últimas 24 h, descarta los del
flaring de Vaca Muerta y los de fuera de la Argentina, y ubica cada uno en la
zona de 0,1° que le corresponde. Si esa zona estaba en <b>riesgo alto</b> en el
pronóstico del mes, es una <b>alarma</b>; si no, un <b>aviso</b>.</p>
<p>Manda todas las alarmas y hasta 5 avisos por corrida, sin repetir focos ya
avisados, y guarda cada foco nuevo en el historial (<code>estado/alertas.csv</code>),
que es lo que muestra esta página.</p>
<p>GitHub ejecuta los horarios cuando tiene capacidad: en repositorios con poca
actividad puede demorarse o saltear corridas.</p>"""),
    "mineria": ("Minería de Datos y Big Data", """
<p>Primera materia: armar el dataset y <b>descubrir patrones sin etiquetas</b>.
Cada fila es un hexágono H3 de ~253 km² de la Patagonia, con su régimen de
fuego 2012-2023 (focos VIIRS de NASA FIRMS) y su ambiente: elevación, clima,
vegetación y distancia a rutas y pueblos.</p>
<div class="ft-dato">1.980 hexágonos · 22 variables<br>K-Means: perfiles ambientales de las zonas<br>
Apriori: reglas de asociación (lift &gt; 1, confianza &gt; 0,6)</div>
<p>Todo en <b>KNIME</b> (<code>knime/PatagonIA_Mineria.knwf</code>). Dejó la hipótesis que
después prueban los modelos: el fuego tiene perfiles de ambiente reconocibles.</p>"""),
    "ia1": ("IA y Aprendizaje Automático I", """
<p>Segunda materia: <b>clasificar</b> cada hexágono como de alta actividad o no
("riesgo alto": más de 150 focos en 2012-2023, el 13,7 % de los hexágonos).</p>
<div class="ft-dato">XGBoost: F1 0,60 ± 0,07 · AUC-PR 0,65<br>
umbral 0,386 → recall 0,72 (un foco no anticipado cuesta más)<br>
K-Means: cluster andino 24,2 % de riesgo alto vs. 6,5 % en la estepa</div>
<p>Al <b>reconstruir el dataset desde la fuente</b> aparecieron los dos problemas
de abajo (flaring y hexágonos faltantes), que cambiaron la conclusión. El
resultado es un mapa fijo de susceptibilidad, con app en Streamlit.</p>"""),
    "metricas": ("¿Por qué no se comparan las métricas?", f"""
<p>IA 1 e IA 2 responden preguntas distintas:</p>
<div class="ft-dato">IA 1: ¿qué zonas tienen mucha actividad? → mapa fijo, 13,7 % de positivos<br>
IA 2: ¿habrá al menos un foco el mes que viene? → cada mes, {pct(met.get('tasa_pos', 0), 1)} de positivos</div>
<p>Con tan pocos positivos, una PR-AUC de {num(met.get('pr_auc', 0), 2)} es <b>{num(veces_azar)} veces el
azar</b>. Cada PR-AUC se lee contra su propio azar, que es la tasa de positivos.</p>
<p><b>Qué cambió de IA 1 a IA 2:</b> de hexágonos H3 de ~253 km² a una grilla de 0,1°
(~11 km); del total 2012-2023 a una serie mensual 2012-2026; de XGBoost tabular a
redes convolucionales y recurrentes; de validación cruzada a una división por
años más validación espacial; y de un mapa fijo a un pronóstico mensual con
alertas en vivo.</p>"""),
    "flaring": ("56,7 % era flaring", """
<p>Al reconstruir el dataset en IA 1 se vio que más de la mitad de las
detecciones del satélite eran <b>antorchas de gas</b> de la cuenca de Vaca
Muerta, no incendios.</p>
<div class="ft-dato">561 hexágonos activos los doce años<br>~78-80 % de las detecciones, de noche<br>
confianza del sensor menor al 1,5 %</div>
<p>Se probó separarlas por firma espectral y no discriminaba (16,69 % contra
16,57 % de positivos). Se excluyeron con un filtro geográfico explícito, el mismo
que usa IA 2: latitud &gt; −39,5° y longitud &gt; −70°.</p>"""),
    "omision": ("28 % del dataset faltaba", """
<p>La descarga original de FIRMS que usó Minería (ID 767267) tenía 1.980
hexágonos. Al volver a descargar el archivo completo (ID 775078) aparecieron
<b>2.542</b>.</p>
<div class="ft-dato">562 hexágonos faltantes, casi todos en el corredor andino húmedo<br>
precipitación: 1.038 mm contra 430 mm<br>humedad: 83 % contra 62 %</div>
<p>No fue un error metodológico de Minería, sino una descarga incompleta. Pero
faltaba justo la zona con más actividad acumulada.</p>"""),
    "inversion": ("La conclusión se invirtió", """
<p>Con el dataset completo y sin flaring, el perfil de mayor riesgo dejó de ser
cálido, seco y bajo, y pasó a ser <b>húmedo, boscoso y remoto</b>.</p>
<p>Mirando diez años juntos, domina la <b>disponibilidad de combustible</b> y no
el clima puntual: la estepa se prende fácil pero cada evento es chico; el bosque
andino arde con más dificultad, pero con eventos grandes y persistentes.</p>
<div class="ft-dato">se confirma con 3 métodos independientes:<br>correlación de Pearson ·
clustering (que nunca ve el objetivo) · clasificación supervisada</div>
<p>IA 2 lo retoma: la estacionalidad y la historia de cada lugar
(climatología) son parte central de lo que mira la red.</p>"""),
    "satelite": ("Detecciones satelitales", f"""
<p>Los datos vienen de <b>NASA FIRMS</b>: focos de calor que detecta el sensor
<b>VIIRS</b> (satélites S-NPP y NOAA-20), con píxeles de 375 m y varias pasadas
por día.</p>
<div class="ft-dato">{num(serie.focos.sum())} detecciones 2012-2026 en zonas analizadas<br>
sin flaring de Vaca Muerta ni fuentes de calor fijas (volcanes, industrias)</div>
<p>Una detección no es un incendio confirmado: incluye quemas agrícolas, y se
pierden focos bajo nubes o humo.</p>"""),
    "cnn": ("La red convolucional", f"""
<p>Una red <b>chica a propósito</b>: con unos mil positivos por año de
entrenamiento, una red grande sobreajusta.</p>
<div class="ft-dato">recuadro 15×15×3 → conv 16 → conv 16 → reducción (7×7)<br>
→ conv 32 → reducción (3×3) → conv 64 → promedio global<br>
+ valores de la zona central + mes (seno y coseno)<br>
→ densa 32 → sigmoide · {num(meta['metricas'].get('parametros', 0))} parámetros</div>
<p>Además del promedio de todo el recuadro, la red recibe directamente los
valores de la zona central: el centro importa más que el resto. Se entrenó con 3
semillas y se usa el ensamble; para la app se exporta a TensorFlow Lite.</p>"""),
    "submuestreo": ("Probabilidad corregida", """
<p>Solo el 0,5 % de las zonas-mes tiene fuego. Para entrenar, la red ve
<b>todos los positivos y solo el 8 % de los negativos</b> en cada época; si no,
aprendería a decir siempre "no".</p>
<p>Eso infla lo que devuelve, así que se corrige para volver a la escala real:</p>
<div class="ft-dato">p real = q · p / (q · p + 1 − p),  con q = 0,08</div>
<p>Con la probabilidad corregida, la suma sobre todas las zonas da cuántas
zonas se espera que tengan fuego, y se compara bien con la historia.</p>"""),
    "persistencia": ("Persistencia", """
<p>La línea de base más simple: <b>si hubo foco el mes pasado, va a haber este
mes</b>. Sirve para saber cuánto agrega un modelo sobre "lo de siempre".</p>"""),
    "climatologia": ("Climatología", """
<p>Línea de base histórica: la probabilidad de foco de cada zona es la
<b>frecuencia con que tuvo fuego en ese mes del año</b>, contada en 2012-2021. Es
difícil de superar porque el fuego es muy estacional; la CNN la usa como una de
sus tres capas.</p>"""),
    "xgboost": ("XGBoost", """
<p>El modelo de IA 1, adaptado: árboles de decisión potenciados sobre
<b>atributos tabulares del vecindario</b> de cada zona (focos recientes en anillos
alrededor, climatología, mes). Es el rival más fuerte: la CNN le gana por poco en
prueba (0,154 contra 0,149) y en 4 de 5 grupos espaciales.</p>"""),
    "espacial": ("Validación espacial", """
<p>La prueba 2024-2026 mide si el modelo funciona en el <b>futuro</b>. La
validación espacial mide si funciona en <b>lugares que no vio</b>.</p>
<p>El mapa se divide en bloques de 2° × 2° y los bloques se reparten en <b>5
grupos</b> de tamaño parecido (los colores del mini mapa). Cinco veces, se
entrena sin un grupo y se mide en él.</p>
<div class="ft-dato">la CNN le gana a la climatología en los 5 grupos<br>
y al XGBoost en 4 de 5</div>
<p>Como la red aprende patrones locales del fuego (no "este lugar se quema"),
funciona también donde no entrenó.</p>"""),
    "cubo": ("El cubo de datos de IA 2", f"""
<p>IA 1 trabajaba con hexágonos fijos y el total de 2012-2023. IA 2 rearma los
datos como un <b>cubo</b>: una grilla regular de <b>{num(len(df))} zonas</b> de
0,1° (~11 km) sobre la Patagonia argentina, por <b>{num(len(H['meses']))}
meses</b>, de enero de 2012 a {MESES[int(H['meses'][-1][5:]) - 1]} de
{H['meses'][-1][:4]}. Cada casilla vale 1 si hubo al menos un foco VIIRS ese
mes en esa zona.</p>
<p>La grilla regular es lo que permite usar una <b>red convolucional</b>: el
mapa de cada mes es una imagen.</p>
<p>Se divide <b>por tiempo</b>, nunca al azar, para no usar el futuro para
predecir el pasado:</p>
<div class="ft-dato">entrenamiento 2012-2021<br>validación 2022-2023 (elegir modelo y umbral)<br>
prueba 2024-2026 (medir una sola vez)</div>"""),
}

# ------------------------------------------------------------------ portada
with st.container(key="pag_inicio"):
    st.markdown(f"""
<div class="nav">
  <div class="marca"><span class="glifo"></span><span>Patagon<b>IA</b></span></div>
  <div class="estado"><i></i>Alertas activas · satélite cada 1 h</div>
</div>
""", unsafe_allow_html=True)

    ancho_max = max(esperadas, prom_mes, float(max_mes.zonas))
    st.markdown(f"""
<div class="hero" id="inicio">
  <div class="aparece">
    <div class="sec-et"><b>{NUMERO['inicio']}</b>{ROTULO['inicio']} · pronóstico de
    {meta['mes_texto']} {meta['anio']}</div>
    <h1>Este {meta['mes_texto']}, el riesgo de incendio se concentra en
    {top3[0]}, {top3[1]} y {top3[2]}.</h1>
    <p class="bajada">Una red neuronal convolucional mira dónde hubo fuego el
    último mes y la historia de cada lugar, y estima la probabilidad de que
    aparezca <b>al menos un foco</b> en cada zona de ~11 km de la Patagonia
    argentina. Cuando el satélite detecta uno, un bot avisa por Telegram.</p>
    <div class="aviso"><span class="tag">Académico</span><span>No reemplaza
    al <b>Servicio Nacional de Manejo del Fuego</b>. Ante un incendio, llamá
    al <b>911</b>.</span></div>
  </div>
  <div class="comparar aparece d2">
    <div class="rotulo">Zonas con foco {t('esperadas', 'esperadas')} en {meta['mes_texto']}</div>
    <div class="fila-barra"><span>Pronóstico {meta['anio']}</span>
      <div class="b"><span style="width:{esperadas / ancho_max * 100:.0f}%;background:{FUEGO}"></span></div>
      <span class="v">{num(esperadas)}</span></div>
    <div class="fila-barra"><span>Promedio 2012-25</span>
      <div class="b"><span style="width:{prom_mes / ancho_max * 100:.0f}%;background:{NEUTRO_2}"></span></div>
      <span class="v">{num(prom_mes)}</span></div>
    <div class="fila-barra"><span>Máximo ({int(max_mes.anio)})</span>
      <div class="b"><span style="width:{max_mes.zonas / ancho_max * 100:.0f}%;background:{NEUTRO}"></span></div>
      <span class="v">{num(max_mes.zonas)}</span></div>
  </div>
</div>
{kpi_html()}
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ mapa
@st.fragment
def pagina_mapa() -> None:
    """Página del mapa. Es un fragmento: tocar la lista recalcula solo esto."""
    seccion("mapa", "¿Dónde puede haber fuego este mes?",
            "Probabilidad de al menos un foco este mes, zona por zona.")
    col_mapa, col_lado = st.columns([2.55, 1], gap="large")
    with col_lado:
        x_umbral = float(posicion(np.array(1.0))) * 100   # r = 1: riesgo alto
        st.markdown(f"""<div class="leyenda">{cabecera('llama', 'Riesgo este mes', 'riesgo-alto', meta['mes_texto'][:3] + ' ' + str(meta['anio']))}
  <div style="position:relative">
    <div class="barra" style="background:{degradado_css()}"></div>
    <div class="umbral" style="left:{x_umbral:.1f}%"></div></div>
  <div class="marcas" style="position:relative;height:1rem">
    <span style="position:absolute;left:{x_umbral:.1f}%;transform:translateX(-50%);text-transform:none;letter-spacing:0">▲ {t('riesgo-alto', 'riesgo alto')}</span>
    <span style="position:absolute;right:0">Muy alto</span></div>
</div>""", unsafe_allow_html=True)
        hay_focos = bool(len(focos))
        ver_focos = (st.toggle(f"Focos de las últimas 24 h ({num(len(focos))})",
                               value=True) if hay_focos else False)
        vista = zonas
        st.markdown(f"<div style='margin-top:.9rem'>{cabecera('lista', 'Zonas a vigilar', None, f'{len(vista)} grupos')}</div>",
                    unsafe_allow_html=True)
        with st.container(key="lista_zonas"):
            sel_k = st.radio(
                "Zonas a vigilar", list(range(len(vista) + 1)),
                label_visibility="collapsed", key="zona_elegida",
                on_change=lambda: st.session_state.pop("prov_mapa", None),
                format_func=lambda k: ("Toda la Patagonia" if k == 0 else
                                       f"{k:02d} {vista.nombre.iloc[k - 1]}"),
                captions=[(f"vista: {st.session_state['prov_mapa']} · tocá para volver"
                           if st.session_state.get("prov_mapa") else
                           "tocá una zona para acercar")] + [
                    f"{r.provincia} · {num(r.celdas)} zonas · máx {pct(r.maximo, 0)}"
                    for r in vista.itertuples()])
        elegida = vista.iloc[sel_k - 1] if sel_k else None

    with col_mapa:
        capas = [
            pdk.Layer("BitmapLayer", image=pdk.types.String(meta["imagen"]),
                      bounds=meta["caja"]),
            pdk.Layer("PolygonLayer", data=[{
                "poligono": FLARING, "titulo": "Franja excluida: el modelo no la analiza",
                "detalle": "Filtro de flaring de Vaca Muerta (heredado de IA 1): al "
                           "norte de −39,5° y al este de −70°. Incluye el Alto Valle "
                           "y el Valle Medio."}],
                get_polygon="poligono", get_fill_color=[146, 152, 162, 38],
                get_line_color=[146, 152, 162, 150], line_width_min_pixels=1,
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
                          radius_min_pixels=9, get_fill_color=[76, 201, 240, 45]),
                pdk.Layer("ScatterplotLayer", data=focos,
                          get_position="[longitude, latitude]", get_radius=3000,
                          radius_min_pixels=4, get_fill_color=[76, 201, 240, 255],
                          get_line_color=[11, 12, 14, 255], stroked=True,
                          line_width_min_pixels=1.5, pickable=True)]
        # Números del ranking sobre el mapa, en el centro de cada grupo.
        # Con toda la Patagonia, del 1 al 10; con zoom sobre una zona, todos
        # los números que caen en la vista (también del 11 en adelante).
        numerada = vista.assign(k=[f"{k + 1:02d}" for k in range(len(vista))])
        if elegida is None:
            en_vista = numerada.head(10)
        else:
            en_vista = numerada[(numerada.lat - elegida.lat).abs().lt(2.0)
                                & (numerada.lon - elegida.lon).abs().lt(4.5)]
        marcas = pd.DataFrame({"lat": en_vista.lat, "lon": en_vista.lon,
                               "k": en_vista.k,
                               "titulo": en_vista.k + " · " + en_vista.nombre + " · " + en_vista.provincia,
                               "detalle": [
                                   ("" if r.km < 15 else
                                    f"A ~{r.km:.0f} km al {r.rumbo} de {corto(r.localidad)} · ")
                                   + f"{num(r.celdas)} zonas en riesgo alto · máximo {pct(r.maximo, 0)}"
                                   for r in en_vista.itertuples()]})
        capas += [
            pdk.Layer("ScatterplotLayer", data=marcas, get_position="[lon, lat]",
                      get_radius=1, radius_min_pixels=10, radius_max_pixels=10,
                      get_fill_color=[11, 12, 14, 225], stroked=True,
                      get_line_color=[236, 234, 230, 235], line_width_min_pixels=1,
                      pickable=True),
            pdk.Layer("TextLayer", data=marcas, get_position="[lon, lat]",
                      get_text="k", get_size=10, get_color=[236, 234, 230, 255],
                      get_text_anchor="'middle'", get_alignment_baseline="'center'",
                      font_family=pdk.types.String("Geist Mono, monospace"),
                      font_weight=600)]
        if elegida is not None:
            vista_mapa = pdk.ViewState(latitude=float(elegida.lat),
                                       longitude=float(elegida.lon), zoom=6.6,
                                       min_zoom=ZOOM_MIN, transition_duration=900)
            capas.append(pdk.Layer(
                "ScatterplotLayer",
                data=[{"lat": float(elegida.lat), "lon": float(elegida.lon)}],
                get_position="[lon, lat]", get_radius=32000, filled=False,
                stroked=True, get_line_color=[236, 234, 230, 230],
                line_width_min_pixels=1.5))
        elif st.session_state.get("prov_mapa") in set(PROV.prov):
            pv = PROV[PROV.prov == st.session_state["prov_mapa"]].iloc[0]
            lat_c, lon_c = (pv.lat0 + pv.lat1) / 2, (pv.lon0 + pv.lon1) / 2
            ancho = max(pv.lon1 - pv.lon0, (pv.lat1 - pv.lat0) * 1.5, 1.5)
            vista_mapa = pdk.ViewState(latitude=float(lat_c), longitude=float(lon_c),
                                       zoom=float(8.4 - np.log2(ancho)),
                                       min_zoom=ZOOM_MIN, transition_duration=900)
            capas.append(pdk.Layer(
                "GeoJsonLayer", {"type": "FeatureCollection", "features": [
                    f for f in provincias_geo()["features"]
                    if f["properties"]["nombre"] == pv.prov]},
                stroked=True, filled=False, get_line_color=[255, 179, 92, 230],
                line_width_min_pixels=2))
        else:
            vista_mapa = pdk.ViewState(latitude=-46.4, longitude=-67.2, zoom=3.95,
                                       min_zoom=ZOOM_MIN, transition_duration=900)
        with st.container(key="caja_mapa"):
            st.pydeck_chart(pdk.Deck(layers=capas, map_style=MAPA_BASE,
                                     initial_view_state=vista_mapa,
                                     tooltip=TOOLTIP),
                            height=600, width="stretch")
            marca_zoom("caja_mapa", vista_mapa.zoom)
        st.markdown(f"<p class='nota' style='margin:.35rem 0 0'>La "
                    f"{t('franja', 'franja gris')} del norte no se analiza."
                    + (" Puntos celestes: focos de las últimas 24 h."
                       if ver_focos and hay_focos else "")
                    + "</p>", unsafe_allow_html=True)

with st.container(key="pag_mapa"):
    pagina_mapa()

# ------------------------------------------------------------------ tu zona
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


@st.cache_data
def mini_mapa(la0: float, lo0: float, _df: pd.DataFrame, mes: str,
              mascara: np.ndarray) -> tuple[str, int, int, float, float]:
    """Recorte del riesgo alrededor de una localidad (PNG suave) y su escala.

    Devuelve la imagen, su ancho y alto en píxeles y los km por píxel en x e y,
    para dibujar encima el círculo de RADIO_KM.
    """
    dlat, dlon, esc = 0.8, 1.35, 8
    f0 = int(round((LAT_MAX - (la0 + dlat)) / RES)); f1 = int(round((LAT_MAX - (la0 - dlat)) / RES))
    c0 = int(round(((lo0 - dlon) - LON_MIN) / RES)); c1 = int(round(((lo0 + dlon) - LON_MIN) / RES))
    nf, nc = f1 - f0, c1 - c0
    rgba = np.zeros((nf, nc, 4), dtype=np.float32)
    rgba[..., :3] = (16, 18, 22)                          # fuera de lo analizado
    rgba[..., 3] = 255
    ff, cc = np.meshgrid(np.arange(f0, f1), np.arange(c0, c1), indexing="ij")
    dentro = (ff >= 0) & (cc >= 0) & (ff < mascara.shape[0]) & (cc < mascara.shape[1])
    tierra = np.zeros_like(dentro)
    tierra[dentro] = mascara[ff[dentro], cc[dentro]]
    rgba[tierra, :3] = TIERRA[:3]
    sub = _df[(_df.f >= f0) & (_df.f < f1) & (_df.c >= c0) & (_df.c < c1)]
    col = colorear(sub.r.to_numpy()).astype(np.float32)
    a = col[:, 3:4] / 255
    i, j = sub.f.to_numpy() - f0, sub.c.to_numpy() - c0
    rgba[i, j, :3] = col[:, :3] * a + rgba[i, j, :3] * (1 - a)
    im = (Image.fromarray(rgba.astype(np.uint8), "RGBA")
          .resize((nc * esc, nf * esc), Image.NEAREST)
          .filter(ImageFilter.GaussianBlur(esc * 0.55)))
    buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    km_x = RES * 111.32 * np.cos(np.radians(la0)) / esc
    km_y = RES * 110.57 / esc
    return url, nc * esc, nf * esc, float(km_x), float(km_y)


def barras_epoca(por_mes: pd.DataFrame, mes_num: int) -> str:
    """Época del año al estilo de la referencia (HTML, llena su tarjeta): barras
    redondeadas grises, el mes actual en naranja con su valor, promedio con
    etiqueta a la izquierda y el mes en una pastilla."""
    tope = float(por_mes.zonas.max()) * 1.2 or 1
    prom = float(por_mes.zonas.mean())
    cols = "".join(
        f"<div class='gb-col'><div class='gb-bar{' act' if r.m == mes_num else ''}' "
        f"style='height:{max(r.zonas / tope * 100, 1.5):.1f}%' "
        f"title='{MESES[r.m - 1]}: {num(r.zonas, 1)} zonas con foco (promedio por año)'>"
        + (f"<em>{num(r.zonas, 1)}</em>" if r.m == mes_num else "") + "</div></div>"
        for r in por_mes.itertuples())
    eje = "".join(f"<span class='{'act' if r.m == mes_num else ''}'>{r.mes}</span>"
                  for r in por_mes.itertuples())
    return (f"<div class='gb'><div class='gb-area'>"
            f"<div class='gb-prom' style='bottom:{prom / tope * 100:.1f}%'>"
            f"<span>prom {num(prom, 1)}</span></div>"
            f"<div class='gb-barras'>{cols}</div></div>"
            f"<div class='gb-eje'>{eje}</div></div>")


def grafico_barras(etq: list[str], vals: list[float], fmt, act: int | None = None,
                   tu: int | None = None, prom: bool = True, oculto: bool = False,
                   tips: list[str] | None = None) -> str:
    """Barras al estilo de la referencia (HTML que llena su tarjeta).

    act: barra destacada en naranja con su valor; tu: barra marcada con borde y
    pastilla clara (la respuesta del usuario); oculto: barras punteadas sin datos.
    """
    tope = max(vals) * 1.2 or 1
    media = float(np.mean(vals))
    cols = []
    for i, (e, v) in enumerate(zip(etq, vals)):
        cl = ("fantasma" if oculto else "") + (" act" if i == act and not oculto else "") \
            + (" tu" if i == tu else "")
        alto_b = 62 if oculto else max(v / tope * 100, 1.5)
        dentro = ""
        if not oculto and i == act:
            dentro = f"<em>{fmt(v)}</em>"
        elif not oculto and i == tu:
            dentro = "<em class='tu-et'>vos</em>"
        tip = "" if oculto else (tips[i] if tips else f"{e}: {fmt(v)}")
        cols.append(f"<div class='gb-col'><div class='gb-bar {cl}' style='height:{alto_b:.1f}%' "
                    f"title='{tip}'>{dentro}</div></div>")
    eje = "".join(f"<span class='{'act' if i == act and not oculto else ''}"
                  f"{' tu' if i == tu else ''}'>{e}</span>" for i, e in enumerate(etq))
    linea = ("" if oculto or not prom else
             f"<div class='gb-prom' style='bottom:{media / tope * 100:.1f}%'>"
             f"<span>prom {fmt(media)}</span></div>")
    return (f"<div class='gb'><div class='gb-area'>{linea}<div class='gb-barras'>"
            f"{''.join(cols)}</div></div><div class='gb-eje'>{eje}</div></div>")


def barras_anio(por_anio: pd.DataFrame) -> str:
    """Por año (HTML): barras finas, el año de más fuego con un punto y su valor."""
    tope = float(por_anio.zonas.max()) or 1
    cols = "".join(
        f"<div class='gb-col'><div class='gb-bar fina{' act' if z == tope else ''}' "
        f"style='height:{max(z / tope * 100, 3):.1f}%' title='{a}: {num(z)} zonas-mes con foco'>"
        + (f"<i></i><em>{a} · {num(z)}</em>" if z == tope else "") + "</div></div>"
        for a, z in zip(por_anio.anio, por_anio.zonas))
    return (f"<div class='gb anio'><div class='gb-area'><div class='gb-barras'>{cols}</div></div>"
            f"<div class='gb-eje extremos'><span>{por_anio.anio.min()}</span>"
            f"<span>{por_anio.anio.max()}</span></div></div>")


@st.fragment
def pagina_zona() -> None:
    """Página de la localidad. Es un fragmento: cambiar de localidad recalcula solo esto."""
    seccion("tu-zona", "¿Cómo viene tu zona?",
            "El riesgo de este mes alrededor de cada localidad, y su historia.")
    nombres = sorted({n for n, *_ in LOCALIDADES})
    por_defecto = localidad_mas_expuesta(df, meta["mes"])
    z1, z2 = st.columns([1, 1.55], gap="medium")
    with z1:
        st.markdown(cabecera("pin", "Tu localidad", "radio",
                             f"radio {RADIO_KM} km"), unsafe_allow_html=True)
        elegida_loc = st.selectbox("Localidad", nombres, label_visibility="collapsed",
                                   index=nombres.index(por_defecto), format_func=corto)
        la0, lo0 = next((la, lo) for n, _, la, lo in LOCALIDADES if n == elegida_loc)
        prov0 = next(p for n, p, *_ in LOCALIDADES if n == elegida_loc)
        dx = (df.lon - lo0) * 111.32 * np.cos(np.radians(la0))
        dy = (df.lat - la0) * 110.57
        cerca = df[np.hypot(dx, dy) <= RADIO_KM]
        if not len(cerca):
            st.markdown("<p class='nota'>No hay zonas analizadas cerca de esta "
                        "localidad (puede estar en la franja excluida).</p>",
                        unsafe_allow_html=True)
            return
        peor = cerca.loc[cerca.prob.idxmax()]
        niv = nivel_de(float(peor.r))
        n_alto = int((cerca.r >= 1).sum())
        claves = set(zip(cerca.f, cerca.c))
        sel = np.array([(a, b) in claves for a, b in zip(H["f"], H["c"])])
        t_sel = H["t"][sel]
        zm = pd.Series(np.ones(len(t_sel)), index=t_sel).groupby(level=0).sum()
        s = serie[["mes", "anio", "m"]].copy()
        s["zonas"] = s.index.map(zm).fillna(0)
        hist = s[s.anio <= 2025]
        mismo = hist[hist.m == meta["mes_num"]]
        anios_fuego, anios_tot = int((mismo.zonas > 0).sum()), len(mismo)
        ultimo = s[s.zonas > 0].mes.max()
        url, w, h, kx, ky = mini_mapa(la0, lo0, df, meta["mes"], H["etiqueta"])
        st.markdown(f"""
<div class="local">
  <div class="local-n"><span class="kn2">{num(float(peor.prob) * 100)}<small>%</small></span>
    {chip(niv, COLOR_NIVEL[niv])}</div>
  <div class="local-d">riesgo de la zona más expuesta · {prov0}</div>
  <div class="local-pq"><b>{t('porque', 'Por qué')}</b>{peor.por_que}.</div>
  <div class="local-datos">
    <div><b>{num(n_alto)}</b><span>de {num(len(cerca))} zonas en riesgo alto</span></div>
    <div><b>{anios_fuego}/{anios_tot}</b><span>{MESES[meta['mes_num'] - 1]}s con fuego, 2012-25</span></div>
    <div><b>{(MES_CORTO[ultimo.month - 1] + ' ' + str(ultimo.year)[2:]) if pd.notna(ultimo) else '—'}</b><span>último foco a {RADIO_KM} km</span></div>
  </div>
  <div class="minimapa">
    <img src="{url}" alt="Riesgo alrededor de {corto(elegida_loc)}">
    <svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid slice">
      <ellipse cx="{w / 2}" cy="{h / 2}" rx="{RADIO_KM / kx:.1f}" ry="{RADIO_KM / ky:.1f}"
        fill="none" stroke="#ECEAE6" stroke-width="1.5" stroke-dasharray="4 4" opacity=".8"/>
      <circle cx="{w / 2}" cy="{h / 2}" r="4" fill="#ECEAE6"/>
    </svg>
    <span class="mm-et">{corto(elegida_loc)}</span>
  </div>
</div>""", unsafe_allow_html=True)
    with z2:
        por_mes = hist.groupby("m").zonas.mean().reset_index()
        por_mes["mes"] = por_mes.m.map(lambda k: MES_CORTO[k - 1])
        por_anio = hist.groupby("anio").zonas.sum().reset_index()
        actual = float(por_mes.loc[por_mes.m == meta["mes_num"], "zonas"].iloc[0])
        with st.container(key="card_epoca"):
            st.markdown(cabecera("calendario", "Época del año", None,
                                 "zonas con foco · prom. por año"), unsafe_allow_html=True)
            st.markdown(f"<div class='card-num'>{num(actual, 1)}<small>zonas en "
                        f"{MESES[meta['mes_num'] - 1]}</small></div>", unsafe_allow_html=True)
            st.markdown(barras_epoca(por_mes, meta["mes_num"]), unsafe_allow_html=True)
        with st.container(key="card_anio"):
            st.markdown(cabecera("barras", "Por año", None, "zonas-mes con foco"),
                        unsafe_allow_html=True)
            st.markdown(barras_anio(por_anio), unsafe_allow_html=True)


with st.container(key="pag_zona"):
    pagina_zona()

# ------------------------------------------------------------------ cuándo
@st.fragment
def pagina_cuando() -> None:
    """Juego de estacionalidad. Fragmento: responder recalcula solo esto."""
    seccion("cuando", "¿Cuándo se quema la Patagonia?",
            "Antes de mirar: ¿en qué mes creés que el satélite detecta más focos?")
    respuesta = st.segmented_control("Tu respuesta", MES_CORTO,
                                     label_visibility="collapsed", key="juego")
    prom = serie[serie.anio <= 2025].groupby("m").agg(
        focos=("focos", "mean"), zonas=("zonas", "mean")).reset_index()
    i_focos, i_zonas = int(prom.focos.idxmax()), int(prom.zonas.idxmax())
    tu = MES_CORTO.index(respuesta) if respuesta else None
    oculto = respuesta is None
    if oculto:
        linea = "<span class='res-hint'>Elegí un mes para ver la respuesta.</span>"
    else:
        bien = tu == i_focos
        linea = (f"<span class='res-tag {'ok' if bien else 'casi'}'>{'Bien' if bien else 'Casi'}</span>"
                 f"<span>El pico de focos es en <b>{MESES[i_focos]}</b>"
                 + ("" if bien else f", no en {MESES[tu]}") + f". Pero hay "
                 f"{t('dos-temporadas', 'dos temporadas')}: mirá las dos tarjetas.</span>")
    st.markdown(f"<div class='resultado'>{linea}</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_g_focos"):
        st.markdown(cabecera("llama", "Cuántos focos", None,
                             "detecciones · promedio por mes"), unsafe_allow_html=True)
        st.markdown("<div class='card-num'>" + ("?" if oculto else
                    f"{num(prom.focos[i_focos])}<small>en {MESES[i_focos]}</small>")
                    + "</div>", unsafe_allow_html=True)
        st.markdown(grafico_barras(MES_CORTO, prom.focos.tolist(), num, act=i_focos,
                                   tu=tu, oculto=oculto), unsafe_allow_html=True)
    with c2, st.container(key="card_g_zonas"):
        st.markdown(cabecera("pin", "Cuántas zonas", None,
                             "zonas distintas con foco · promedio"), unsafe_allow_html=True)
        st.markdown("<div class='card-num'>" + ("?" if oculto else
                    f"{num(prom.zonas[i_zonas])}<small>en {MESES[i_zonas]}</small>")
                    + "</div>", unsafe_allow_html=True)
        st.markdown(grafico_barras(MES_CORTO, prom.zonas.tolist(), num, act=i_zonas,
                                   tu=tu, oculto=oculto), unsafe_allow_html=True)
    if not oculto:
        st.markdown(f"<p class='nota' style='margin:0'>Por eso el modelo predice "
                    f"{t('al-menos-uno', 'al menos un foco por zona')} y no la "
                    f"cantidad.</p>", unsafe_allow_html=True)


with st.container(key="pag_cuando"):
    pagina_cuando()

# ------------------------------------------------------------------ serie
PERIODOS = [("Entrenamiento", "ent", 2012, 2021), ("Validación", "val", 2022, 2023),
            ("Prueba", "pru", 2024, 2026)]


def serie_html() -> str:
    """Serie mensual 2012-2026 como barras finas, con los períodos de la
    división temporal como bandas y el mes de más fuego marcado con un pin."""
    n = len(serie)
    tope = float(serie.zonas.max()) * 1.18
    i_max = int(serie.zonas.idxmax())
    clase = {nom: c for nom, c, *_ in PERIODOS}
    barras = "".join(
        f"<i class='{clase[r.periodo]}{' pin' if k == i_max else ''}' "
        f"style='height:{max(r.zonas / tope * 100, .8):.1f}%' "
        f"title='{MES_CORTO[r.m - 1]} {r.anio} · {num(r.zonas)} zonas con foco · "
        f"{num(r.focos)} detecciones · {r.periodo.lower()}'>"
        + (f"<em>{MES_CORTO[r.m - 1]} {r.anio} · {num(r.zonas)}</em>" if k == i_max else "")
        + "</i>" for k, r in enumerate(serie.itertuples()))
    bandas, fondo = "", ""
    for nom, c, a, b in PERIODOS:
        sel = serie[(serie.anio >= a) & (serie.anio <= b)]
        if not len(sel):
            continue
        izq, ancho = sel.index.min() / n * 100, len(sel) / n * 100
        bandas += (f"<div class='bd {c}' style='left:{izq:.2f}%;width:{ancho:.2f}%'>"
                   f"<b>{nom}</b><span>{a}–{str(sel.anio.max())[2:]}</span></div>")
        fondo += f"<div class='fd {c}' style='left:{izq:.2f}%;width:{ancho:.2f}%'></div>"
    anios = "".join(
        f"<span style='left:{k / n * 100:.2f}%'>{r.anio}</span>"
        for k, r in enumerate(serie.itertuples()) if r.m == 1 and r.anio % 2 == 0)
    return (f"<div class='sr'><div class='sr-bandas'>{bandas}</div>"
            f"<div class='sr-area'>{fondo}<div class='sr-barras'>{barras}</div></div>"
            f"<div class='sr-eje'>{anios}</div></div>")


def periodos_html() -> str:
    """Un mini KPI por período: meses, zonas-mes con fuego y tasa de positivos."""
    out = []
    for nom, c, a, b in PERIODOS:
        sel = serie[(serie.anio >= a) & (serie.anio <= b)]
        if not len(sel):
            continue
        tasa = sel.zonas.sum() / (len(df) * len(sel))
        out.append(
            f"<div class='pk {c}'><div class='pk-et'><i></i>{nom} · {a}–{str(sel.anio.max())[2:]}</div>"
            f"<div class='pk-datos'><div><b>{len(sel)}</b><span>meses</span></div>"
            f"<div><b>{num(sel.zonas.sum())}</b><span>zonas-mes con fuego</span></div>"
            f"<div><b>{pct(tasa, 2)}</b><span>{t('al-menos-uno', 'positivos')}</span></div></div></div>")
    return f"<div class='pks'>{''.join(out)}</div>"


with st.container(key="pag_serie"):
    seccion("serie", "Quince años de focos, mes a mes",
            f"Zonas con fuego en cada mes, y cómo se partió el tiempo para "
            f"{t('division', 'entrenar y evaluar')} el modelo.")
    with st.container(key="card_g_serie"):
        st.markdown(cabecera("barras", "Zonas con fuego por mes", None,
                             f"{len(serie)} meses · {serie.clave.iloc[0][:4]}–{serie.clave.iloc[-1][:4]}"),
                    unsafe_allow_html=True)
        st.markdown(serie_html(), unsafe_allow_html=True)
    st.markdown(periodos_html(), unsafe_allow_html=True)

# ------------------------------------------------------------------ provincias
def tarjeta_provincia(r, destacada: bool) -> str:
    """Mini dashboard de una provincia: riesgo de este mes y último año."""
    tope = max(r.ultimo, r.prom, 1)
    color = ROJO if r.cambio > .1 else (VERDE if r.cambio < -.1 else SUAVE)
    return f"""
<div class="pv{' top' if destacada else ''}">
  <div class="pv-cab"><b>{r.prov}</b><span class="pv-pill">{pct(r.pct_alto, 0)} de sus zonas</span></div>
  <div class="pv-n">{num(r.alto)}<small>zonas en riesgo alto</small></div>
  <div class="pv-cmp">
    <div class="pv-f"><span>últ. 12 meses</span><div><i style="width:{r.ultimo / tope * 100:.0f}%"></i></div><b>{num(r.ultimo)}</b></div>
    <div class="pv-f prom"><span>prom. anual</span><div><i style="width:{r.prom / tope * 100:.0f}%"></i></div><b>{num(r.prom)}</b></div>
  </div>
  <div class="pv-pie"><span class="pv-cambio" style="color:{color if not destacada else '#0B0C0E'}">{'+' if r.cambio > 0 else ''}{num(r.cambio * 100)} % vs. promedio</span>
    <span class="pv-ir">Ver en el mapa →</span></div>
</div>"""


with st.container(key="pag_provincias"):
    seccion("provincias", "Provincia por provincia",
            f"Riesgo de este mes y fuego del último año contra el promedio. Ojo con "
            f"los {t('nrt', 'datos de 2026')}.")
    for fila in range(0, len(PROV), 3):
        cols = st.columns(3, gap="small")
        for col, (k, r) in zip(cols, list(PROV.iloc[fila:fila + 3].iterrows())):
            with col, st.container(key=f"pv_{k}"):
                st.markdown(tarjeta_provincia(r, k == 0), unsafe_allow_html=True)
                st.button(f"Ver {r.prov} en el mapa", key=f"btn_pv_{k}",
                          on_click=ir_a_provincia, args=(r.prov,))

# ------------------------------------------------------------------ lo que mira
LADO = 15                                  # recuadro de la CNN (zonas por lado)


@st.cache_data
def capas_cnn(mes: str) -> dict:
    """Las 3 capas que entran a la CNN, en toda la grilla (para recortar).

    Como en patagonia.py: focos del último mes observado, tierra y la
    climatología del mes a pronosticar (frecuencia de foco 2012-2021).
    """
    forma = H["etiqueta"].shape
    t_ult = len(H["meses"]) - 1
    focos = np.zeros(forma, dtype=np.float32)
    sel = H["t"] == t_ult
    focos[H["f"][sel], H["c"][sel]] = H["n"][sel]
    ruta = AQUI.parent / "salida" / "mascara_argentina.npz"
    tierra = (np.load(ruta)["tierra"].astype(bool) if ruta.exists()
              else H["etiqueta"].astype(bool))
    mes_obj = int(mes[5:])
    anios = np.array([int(m[:4]) for m in H["meses"]])
    mes_t = np.array([int(m[5:]) for m in H["meses"]])
    t_ok = np.nonzero((anios <= 2021) & (mes_t == mes_obj))[0]
    hubo = np.isin(H["t"], t_ok)
    clim = np.zeros(forma, dtype=np.float32)
    np.add.at(clim, (H["f"][hubo], H["c"][hubo]), 1.0)
    clim /= max(len(t_ok), 1)
    return {"focos": focos, "tierra": tierra, "clim": clim,
            "mes_focos": H["meses"][t_ult]}


def recorte(a: np.ndarray, f: int, c: int) -> np.ndarray:
    """Recuadro LADO x LADO centrado en (f, c); fuera de la grilla, ceros."""
    r = LADO // 2
    pad = np.pad(a, r)
    return pad[f:f + LADO, c:c + LADO]


def imagen_capa(v: np.ndarray, tierra: np.ndarray, tipo: str) -> str:
    """Una capa del recuadro como PNG de píxeles nítidos."""
    rgba = np.zeros(v.shape + (4,), dtype=np.uint8)
    rgba[...] = (14, 16, 19, 255)                         # mar / fuera
    if tipo == "tierra":
        rgba[tierra] = (92, 98, 108, 255)
    else:
        rgba[tierra] = TIERRA
        if tipo == "focos":
            k = np.clip(np.log1p(v) / np.log1p(max(v.max(), 1)), 0, 1)
            col = np.array([255, 107, 44])
        else:
            k = np.clip(v / max(v.max(), .05), 0, 1)
            col = np.array([255, 179, 92])
        hay = v > 0
        base = np.array(TIERRA[:3], dtype=float)
        mezcla = base + (col - base) * (0.35 + 0.65 * k[..., None])
        rgba[hay, :3] = mezcla[hay].astype(np.uint8)
    return png_url(rgba, escala=12)


@st.fragment
def pagina_mira() -> None:
    """Qué entra a la CNN para una zona. Fragmento: elegir zona recalcula solo esto."""
    seccion("mira", "Lo que mira la red",
            f"Para cada zona, la CNN mira un {t('recuadro', 'recuadro de 15 × 15')} "
            f"con tres capas y devuelve una probabilidad.")
    cap = capas_cnn(meta["mes"])
    opciones = list(range(min(len(zonas), 25)))
    k = st.selectbox("Zona", opciones, key="zona_mira", label_visibility="collapsed",
                     format_func=lambda i: f"{i + 1:02d} · {zonas.nombre.iloc[i]} · {zonas.provincia.iloc[i]}")
    g = zonas.iloc[k]
    celdas = alto[(alto.localidad == g.localidad) & (alto.provincia == g.provincia)]
    centro = celdas.loc[celdas.prob.idxmax()]
    f0, c0 = int(centro.f), int(centro.c)
    tie = recorte(cap["tierra"].astype(np.float32), f0, c0) > 0
    focos_r = recorte(cap["focos"], f0, c0)
    clim_r = recorte(cap["clim"], f0, c0)
    m_f = cap["mes_focos"]
    mes_f = f"{MESES[int(m_f[5:]) - 1]} {m_f[:4]}"
    tarjetas = [
        ("llama", "Focos", mes_f, imagen_capa(focos_r, tie, "focos"),
         f"{num(int(focos_r.sum()))} detecciones en el recuadro"),
        ("pin", "Tierra", "fija", imagen_capa(tie.astype(np.float32), tie, "tierra"),
         f"{num(int(tie.sum()))} de 225 zonas son tierra"),
        ("calendario", "Climatología", f"{meta['mes_texto']} · 2012-21",
         imagen_capa(clim_r, tie, "clim"),
         f"fuego en {pct(float(clim_r[LADO // 2, LADO // 2]), 0)} de los {meta['mes_texto']}s (zona central)"),
    ]
    cuerpo = ""
    for i, (ic, tit, sub, img, pie) in enumerate(tarjetas):
        cuerpo += (f"<div class='cn-tar'>{cabecera(ic, tit, None, sub)}"
                   f"<div class='cn-img'><img src='{img}' alt='{tit}'><span class='cn-centro'></span></div>"
                   f"<div class='cn-pie'>{pie}</div></div>")
        cuerpo += "<div class='cn-op'>+</div>" if i < 2 else "<div class='cn-op'>→</div>"
    niv = nivel_de(float(centro.r))
    cuerpo += (f"<div class='cn-tar cn-sal'>{cabecera('barras', 'Salida de la CNN', 'riesgo-alto', meta['mes_texto'])}"
               f"<div class='cn-res'><div class='cn-num'>{num(float(centro.prob) * 100, 1)}<small>%</small></div>"
               f"{chip(niv, COLOR_NIVEL[niv])}"
               f"<p>probabilidad de al menos un foco en la zona central en {meta['mes_texto']}</p>"
               f"<div class='cn-arq'>4 capas convolucionales · {num(meta['metricas'].get('parametros', 0))} parámetros<br>"
               f"+ mes como seno y coseno · {t('memoria', 'sin memoria de 6 meses')}</div></div></div>")
    st.markdown(f"<div class='cn'>{cuerpo}</div>", unsafe_allow_html=True)


with st.container(key="pag_mira"):
    pagina_mira()

mascara = H["etiqueta"]                   # zonas analizadas (la usa la máquina del tiempo)

# ------------------------------------------------------------------ máquina
@st.cache_data
def resumen_prueba(_pr: dict, _h: dict, mascara: np.ndarray, umbral: float,
                   clave: str) -> pd.DataFrame:
    """Por mes de prueba: zonas con fuego, cuántas estaban marcadas (aciertos),
    cuántas marcó el modelo y las falsas alarmas."""
    t_de = {m: i for i, m in enumerate(_h["meses"])}
    ff, cc = np.nonzero(mascara)
    filas = []
    for i, m in enumerate(_pr["meses"]):
        sel = _h["t"] == t_de[m]
        obs = np.zeros(mascara.shape, dtype=bool)
        obs[_h["f"][sel], _h["c"][sel]] = True
        o = obs[ff, cc]
        marc = _pr["prob"][i] >= umbral
        filas.append({"mes": m, "zonas": int(o.sum()), "aciertos": int((o & marc).sum()),
                      "marcadas": int(marc.sum()), "falsas": int((marc & ~o).sum())})
    out = pd.DataFrame(filas)
    out["acierto"] = out.aciertos / out.zonas.clip(lower=1)
    return out


@st.fragment
def pagina_maquina() -> None:
    """Pronóstico contra realidad en los 35 meses de prueba. Fragmento."""
    seccion("maquina", "Máquina del tiempo",
            "Los 35 meses de prueba, que el modelo nunca vio. Tocá una barra: el "
            "color es lo que pronosticó y los puntos celestes, el fuego real.")
    umbral = meta["umbral"]
    res = resumen_prueba(PR, H, mascara, umbral, meta["mes"])
    pm = list(res.mes)
    prom = res.aciertos.sum() / max(res.zonas.sum(), 1)
    i = st.session_state.get("mes_maq", int(res.zonas.idxmax()))
    i = 0 if i is None else i
    elegido, fila = pm[i], res.iloc[i]
    m1, m2 = st.columns([2.1, 1], gap="medium")
    with m1:
        img, caja = superficie_mes(i, PR, mascara, umbral)
        t_de = {m: k for k, m in enumerate(H["meses"])}
        filas_m, cols_m = np.nonzero(mascara)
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
        capas_t = [pdk.Layer("BitmapLayer", image=pdk.types.String(img), bounds=caja)
                   ] + capas_base(rotulos=False) + [
            pdk.Layer("ScatterplotLayer", data=obs, get_position="[lon, lat]",
                      get_radius=4500, radius_min_pixels=3,
                      get_fill_color=[76, 201, 240, 230],
                      get_line_color=[11, 12, 14, 255], stroked=True,
                      line_width_min_pixels=1, pickable=True)]
        with st.container(key="caja_maquina"):
            st.pydeck_chart(pdk.Deck(
                layers=capas_t, map_style=MAPA_BASE,
                initial_view_state=pdk.ViewState(latitude=-46.4, longitude=-67.2, zoom=3.65,
                                                 min_zoom=ZOOM_MIN),
                tooltip=TOOLTIP), height=460, width="stretch")
            marca_zoom("caja_maquina", 3.65)
    with m2, st.container(key="card_maq"):
        mes_txt = f"{MESES[int(elegido[5:]) - 1]} {elegido[:4]}"
        st.markdown(f"""{cabecera('calendario', mes_txt.capitalize(), 'anticipadas', 'prueba')}
<div class="mq">
  <div class="mq-n">{num(fila.acierto * 100)}<small>%</small></div>
  <div class="mq-d">de las zonas con fuego estaban marcadas</div>
  <div class="mq-filas">
    <div><span>zonas con fuego</span><b>{num(fila.zonas)}</b></div>
    <div><span>anticipadas</span><b class="ok">{num(fila.aciertos)}</b></div>
    <div><span>marcadas por el modelo</span><b>{num(fila.marcadas)}</b></div>
    <div><span>{t('falsas-alarmas', 'falsas alarmas')}</span><b>{num(fila.falsas)}</b></div>
  </div>
</div>""", unsafe_allow_html=True)
    # Barras clicables: cada barra es un mes de prueba; su alto, el % de zonas
    # con fuego que estaban marcadas. Valor del mes elegido arriba, promedio
    # con su etiqueta y los meses abajo.
    alturas = "".join(
        f".st-key-barras_maq [role=radiogroup] > div:nth-child({k + 1}) label::after"
        f"{{height:{max(a, .03) * 100:.0f}%}}"
        f".st-key-barras_maq [role=radiogroup] > div:nth-child({k + 1}):has(input:checked) label::before"
        f"{{content:'{num(a * 100)} %';bottom:calc({max(a, .03) * 100:.0f}% + 4px)}}"
        for k, a in enumerate(res.acierto))
    st.markdown(f"<style>{alturas} .st-key-barras_maq [role=radiogroup]::before"
                f"{{bottom:{prom * 100:.0f}%}} .st-key-barras_maq [role=radiogroup]::after"
                f"{{content:'prom {num(prom * 100)} %';bottom:{prom * 100:.0f}%}}</style>"
                f"<div class='mq-tit'><b>Zonas con fuego anticipadas, mes a mes</b>"
                f"<span>cada barra es un mes de prueba · tocá una para verla en el mapa</span></div>",
                unsafe_allow_html=True)
    with st.container(key="barras_maq"):
        st.radio("Mes de prueba", list(range(len(pm))), index=int(res.zonas.idxmax()),
                 key="mes_maq", horizontal=True, label_visibility="collapsed",
                 format_func=lambda k: f"{MES_CORTO[int(pm[k][5:]) - 1]} {pm[k][2:4]}")
    sel_i = st.session_state.get("mes_maq", int(res.zonas.idxmax()))
    meses_eje = "".join(
        f"<span class='{'act' if k == sel_i else ''}{' ene' if m.endswith('-01') else ''}'>"
        + (f"{m[2:4]}" if m.endswith("-01") else MES_CORTO[int(m[5:]) - 1][0])
        + "</span>" for k, m in enumerate(pm))
    st.markdown(f"<div class='mq-eje'>{meses_eje}</div>", unsafe_allow_html=True)


with st.container(key="pag_maquina"):
    if PR is not None:
        pagina_maquina()

# ------------------------------------------------------------------ alertas
ICONO.update({
    "reloj": '<circle cx="12" cy="12" r="8"/><path d="M12 8v4l3 2"/>',
    "capas": '<path d="M12 4l8 4-8 4-8-4 8-4z"/><path d="M4 12l8 4 8-4"/><path d="M4 16l8 4 8-4"/>',
    "envio": '<path d="M21 4L3 11l7 3 3 7 8-17z"/><path d="M10 14l11-10"/>',
    "campana": '<path d="M6 16V11a6 6 0 0 1 12 0v5l2 2H4l2-2z"/><path d="M10 20a2 2 0 0 0 4 0"/>',
})


def fila_alerta(fecha: str, hora: str, donde: str, nivel: str, riesgo: float) -> str:
    """Una fila de la lista de alertas."""
    es = nivel == "ALARMA"
    return (f"<div class='al'><div>{chip('Alarma' if es else 'Aviso', ROJO if es else BRASA)}</div>"
            f"<div class='al-q'><b>{donde}</b><span>{fecha} · {hora} UTC</span></div>"
            f"<div class='al-r'>{pct(riesgo, 1)}<span>riesgo de la zona</span></div></div>")


def lugar(lat: np.ndarray, lon: np.ndarray) -> list[str]:
    """Nombre corto de dónde cayó cada foco."""
    loc, prov, dist = mas_cercana(np.asarray(lat), np.asarray(lon))
    return [f"{corto(l)}, {p}" if d < 8 else f"A {d:.0f} km de {corto(l)}, {p}"
            for l, p, d in zip(loc, prov, dist)]


with st.container(key="pag_alertas"):
    seccion("alertas", "Alertas en vivo",
            f"Cada hora {t('bot', 'el bot')} cruza los focos nuevos del satélite con el "
            f"mapa de riesgo y avisa por Telegram.")
    ruta_h = AQUI / "estado" / "alertas.csv"
    hist = pd.read_csv(ruta_h) if ruta_h.exists() else pd.DataFrame(
        columns=["acq_date", "acq_time", "latitude", "longitude", "riesgo", "nivel"])
    n_tot = len(hist)
    n_alarma = int((hist.nivel == "ALARMA").sum()) if n_tot else 0
    desde = hist.acq_date.min() if n_tot else None
    dias = ((pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.to_datetime(desde)).days + 1
            if desde else 0)
    st.markdown(f"""<div class="pks al-kpis">
  <div class="pk"><div class="pk-et"><i style="background:#FF6B2C"></i>Focos registrados</div>
    <div class="al-k">{num(n_tot)}</div><span class="al-ks">detectados por el bot en zonas analizadas</span></div>
  <div class="pk"><div class="pk-et"><i style="background:#F04438"></i>Alarmas</div>
    <div class="al-k">{pct(n_alarma / n_tot, 0) if n_tot else '—'}</div>
    <span class="al-ks">{num(n_alarma)} cayeron en una zona marcada en riesgo alto</span></div>
  <div class="pk"><div class="pk-et"><i style="background:#5BC49A"></i>En producción</div>
    <div class="al-k">{num(dias)}<small> {'día' if dias == 1 else 'días'}</small></div>
    <span class="al-ks">{'desde el ' + desde if desde else 'sin registros todavía'} · corre cada hora</span></div>
</div>""", unsafe_allow_html=True)
    a1, a2 = st.columns([2, 1], gap="small")
    with a1, st.container(key="card_alertas"):
        vivos = ""
        if estado_focos is None and len(focos):
            vivos = "".join(fila_alerta(str(f.acq_date), f.hora[:5], f.donde, f.nivel, f.riesgo)
                            for f in focos.head(8).itertuples())
        h = hist.iloc[::-1].head(150)
        filas = "".join(
            fila_alerta(str(r.acq_date), f"{int(r.acq_time):04d}"[:2] + ":" + f"{int(r.acq_time):04d}"[2:],
                        d, r.nivel, float(r.riesgo))
            for r, d in zip(h.itertuples(), lugar(h.latitude, h.longitude))) if len(h) else ""
        aviso_vivo = ("" if estado_focos is None else
                      "<div class='al-nota'>Sin clave de NASA FIRMS en esta copia: se muestra "
                      "el historial que registró el bot.</div>" if estado_focos == "sin_clave" else
                      "<div class='al-nota'>NASA FIRMS no respondió; se reintenta en 30 minutos.</div>")
        st.markdown(cabecera("campana", "Últimas alertas", None,
                             f"{num(len(focos))} focos en 24 h" if vivos else "historial del bot")
                    + aviso_vivo
                    + "<div class='al-lista'>"
                    + (f"<div class='al-sep'>Últimas 24 horas</div>{vivos}<div class='al-sep'>Historial</div>" if vivos else "")
                    + (filas or "<div class='al-nota'>Todavía no hay focos registrados.</div>")
                    + "</div>", unsafe_allow_html=True)
    with a2, st.container(key="card_bot"):
        if len(focos):
            f = focos.iloc[0]
            ej_nivel = "🔴 ALARMA" if f.nivel == "ALARMA" else "🟠 Aviso"
            ej_donde, ej_hora = f.donde, f"{f.acq_date} {f.hora}"
            ej_riesgo, ej_lat, ej_lon = pct(f.riesgo, 0), f.latitude, f.longitude
        elif n_tot:
            r = hist.iloc[-1]
            ej_nivel = "🔴 ALARMA" if r.nivel == "ALARMA" else "🟠 Aviso"
            ej_donde = lugar([r.latitude], [r.longitude])[0]
            hh = f"{int(r.acq_time):04d}"
            ej_hora = f"{r.acq_date} {hh[:2]}:{hh[2:]} UTC"
            ej_riesgo, ej_lat, ej_lon = pct(float(r.riesgo), 0), r.latitude, r.longitude
        else:
            g0 = df.sort_values("prob", ascending=False).iloc[0]
            ej_nivel, ej_donde = "🔴 ALARMA", g0.titulo
            ej_hora, ej_riesgo = "—", pct(g0.prob, 0)
            ej_lat, ej_lon = g0.lat, g0.lon
        pasos = "".join(
            f"<div class='bp' title='{tx}'><span class='ico'><svg viewBox='0 0 24 24'>{ICONO[ic]}</svg></span>"
            f"<b>{ti}</b></div>"
            for ic, ti, tx in [("reloj", "Cada hora", "pide a NASA FIRMS los focos de las últimas 24 h"),
                               ("capas", "Cruza con el mapa", "descarta el flaring y ubica cada foco en el riesgo del mes"),
                               ("envio", "Avisa", "alarma si la zona estaba marcada; aviso si no")])
        pasos = pasos.replace("</div><div class='bp'", "</div><i>→</i><div class='bp'")
        st.markdown(f"""{cabecera('envio', 'El bot de Telegram', 'bot', 'así llega')}
<div class="telegram tg-chico">
  <div class="tg-msg">{ej_nivel}: foco detectado por satélite
📍 {ej_donde}
<span class="link">{ej_lat:.3f}, {ej_lon:.3f} · ver en el mapa</span>
🕒 {ej_hora}
Riesgo pronosticado para la zona en {meta['mes_texto']}: {ej_riesgo}</div>
</div>
<div class="bpasos">{pasos}</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ qué hacer
ICONO.update({
    "casa": '<path d="M4 11l8-6 8 6"/><path d="M6 10v9h12v-9"/><path d="M10 19v-5h4v5"/>',
    "edificio": '<rect x="5" y="4" width="14" height="16" rx="1.5"/><path d="M9 8h2M13 8h2M9 12h2M13 12h2M10 20v-3h4v3"/>',
    "escudo": '<path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/>',
})


def acciones(items: list[tuple[str, str]]) -> str:
    """Lista de acciones con el mismo estilo que los límites."""
    return "<div class='lims'>" + "".join(
        f"<div class='lim'><span class='ico'><svg viewBox='0 0 24 24'>"
        f"{ICONO['llama']}</svg></span><div><b>{a}</b><span>{d}</span></div></div>"
        for a, d in items) + "</div>"


with st.container(key="pag_que_hacer"):
    seccion("que-hacer", "¿Qué hago con este pronóstico?",
            "El mapa sirve si termina en una decisión. Qué conviene hacer en las "
            "zonas en riesgo alto o muy alto, según quién seas.")
    n_alto, n_muy = len(alto), int((df.r >= 3).sum())
    nivel_txt = (f"Este {meta['mes_texto']}: {num(n_alto)} zonas en riesgo alto, "
                 f"{num(n_muy)} de ellas muy alto. Buscá la tuya en el mapa o en "
                 f"«Tu localidad».")
    vecinos = acciones([
        ("No hagas fuego al aire libre", "Ni fogones, ni quema de residuos, pastizales o ramas."),
        ("Apagá todo del todo", "Brasas y colillas, con agua y revolviendo hasta que no quede calor."),
        ("Si ves humo, avisá", "Llamá al 100 o al 911 diciendo dónde. No te acerques al fuego."),
        ("Respetá las prohibiciones", "Parques nacionales y municipios cortan el uso del fuego en temporada."),
    ])
    municipios = acciones([
        ("Suspender quemas autorizadas", "No habilitar quemas en las zonas marcadas mientras dure el mes."),
        ("Avisar a la población", "Radio y redes, sobre todo los días de más calor, viento y sequedad."),
        ("Coordinar con la brigada", "Compartir el ranking de zonas a vigilar con el servicio provincial."),
        ("Revisar accesos y agua", "Caminos para llegar y reservas o cisternas en las zonas de muy alto riesgo."),
    ])
    brigadas = acciones([
        ("Priorizar recorridas", "Torres, patrullas y vuelos sobre las zonas del ranking, de mayor a menor."),
        ("Pre-posicionar recursos", "Equipos y personal cerca de las zonas en riesgo muy alto."),
        ("Verificar cada alerta", "Las alarmas de Telegram marcan focos nuevos en zonas que se esperaban."),
        ("Mantener cortafuegos", "Limpieza de banquinas, picadas y bordes de campo antes del verano."),
    ])
    st.markdown(f"""<p class="hacer-nivel">{nivel_txt}</p>
<div class="fin">
  <div class="fin-c">{cabecera('casa', 'Vecinos y turistas')}{vecinos}</div>
  <div class="fin-c">{cabecera('edificio', 'Municipios y Defensa Civil')}{municipios}</div>
  <div class="fin-c">{cabecera('escudo', 'Brigadas, productores y guardaparques')}{brigadas}</div>
</div>
<div class="tels">
  <div class="tel urg"><b>911</b><span>Emergencias</span></div>
  <div class="tel"><b>100</b><span>Bomberos</span></div>
  <div class="tel"><b>103</b><span>Defensa Civil</span></div>
  <div class="tel"><b>107</b><span>Emergencias médicas</span></div>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ proyecto
def tarjeta_materia(color: str, materia: str, pregunta: str, tecnica: str, n: str,
                    n_et: str, clave: str, pasa: str = "") -> str:
    """Una materia del proyecto: pregunta, técnica, un número y qué le pasó a la siguiente."""
    return (f"<div class='mat c-{color}'><div class='ket'>{materia}</div>"
            f"<div class='mat-p'>{pregunta}</div><div class='mat-t'>{tecnica}</div>"
            f"<div class='mat-n'>{n}<small>{n_et}</small></div>"
            + (f"<div class='mat-pasa'>{pasa}</div>" if pasa else "")
            + f"<span class='kbtn termino' data-t='{clave}' tabindex='0'><b></b>Ver más</span></div>")


with st.container(key="pag_proyecto"):
    seccion("proyecto", "De Minería de Datos a IA 2",
            "Tres materias, un mismo problema: de describir dónde se quema a "
            "pronosticar dónde y cuándo, y avisar en el momento.")
    st.markdown(f"""<div class="mats">
{tarjeta_materia('grafito', 'Minería de Datos y Big Data', '¿Qué ambientes se queman?',
                 'K-Means + Apriori en KNIME', '1.980', 'hexágonos H3 · 22 variables', 'mineria',
                 'A IA 1: el dataset y la hipótesis de los perfiles')}
<div class="mat-fl">→</div>
{tarjeta_materia('brasa', 'IA y Aprendizaje Automático I', '¿Dónde hay más actividad?',
                 'Random Forest y XGBoost con validación cruzada', 'F1 0,60', 'XGBoost · AUC-PR 0,65', 'ia1',
                 'A IA 2: el filtro de flaring y qué variables importan')}
<div class="mat-fl">→</div>
{tarjeta_materia('fuego', 'IA y Aprendizaje Automático II · este trabajo', '¿Dónde y cuándo?',
                 'CNN contra LSTM, CNN + LSTM, XGBoost y líneas de base',
                 f"{num(veces_azar)}×", f"el azar · PR-AUC {num(met.get('pr_auc', 0), 2)}", 'metricas',
                 'En producción: app, bot de alertas y pronóstico mensual')}
</div>
<div class="hall-t">Lo que cambió en el camino</div>
<div class="halls">
  <div class="hall"><div class="hall-n">56,7 %</div><div class="hall-d">de las detecciones eran
    {t('flaring', 'antorchas de gas')}, no incendios</div></div>
  <div class="hall"><div class="hall-n">28 %</div><div class="hall-d">del dataset de Minería
    {t('omision', 'faltaba')}: el corredor andino húmedo</div></div>
  <div class="hall con"><div class="hall-c">La conclusión de Minería se
    {t('inversion', 'invirtió')}: el mayor riesgo no está en la estepa cálida y seca, sino en el
    bosque andino húmedo y remoto.</div></div>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ modelo
ICONO.update({
    "satelite": '<path d="M5 19l4-4"/><rect x="9" y="5" width="6" height="6" rx="1" transform="rotate(45 12 8)"/><path d="M3 14a7 7 0 0 0 7 7"/>',
    "grilla": '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 10h16M4 16h16M10 4v16M16 4v16"/>',
    "recorte": '<path d="M7 3v4H3M17 3v4h4M7 21v-4H3M17 21v-4h4"/><rect x="9" y="9" width="6" height="6"/>',
    "red": '<circle cx="6" cy="7" r="2"/><circle cx="6" cy="17" r="2"/><circle cx="18" cy="12" r="2"/><path d="M8 7.5l8 4M8 16.5l8-4"/>',
    "porcentaje": '<path d="M5 19L19 5"/><circle cx="7" cy="7" r="2"/><circle cx="17" cy="17" r="2"/>',
})


@st.cache_data
def grupos_espaciales(mascara: np.ndarray) -> np.ndarray:
    """Mismo reparto que patagonia.bloques_espaciales: bloques de 2° x 2°
    asignados a 5 grupos (folds) equilibrados, con semilla 42."""
    alto, ancho = mascara.shape
    k = round(2.0 / RES)
    bf, bc = np.arange(alto) // k, np.arange(ancho) // k
    ids = bf[:, None] * (bc.max() + 1) + bc[None, :]
    tam = np.bincount(ids[mascara], minlength=ids.max() + 1)
    rng = np.random.default_rng(42)
    orden = sorted(np.nonzero(tam)[0], key=lambda b: (-tam[b], rng.random()))
    carga, asig = np.zeros(5), np.full(ids.max() + 1, -1)
    for b in orden:
        g = int(np.argmin(carga)); asig[b] = g; carga[g] += tam[b]
    return asig[ids]


COLOR_GRUPO = [(255, 107, 44), (255, 179, 92), (236, 234, 230), (146, 152, 162), (91, 196, 154)]


def comparacion_html() -> str:
    """PR-AUC en prueba de cada modelo: barras horizontales, la CNN resaltada
    y el azar como línea punteada."""
    ruta = AQUI / "modelo" / "comparacion.json"
    c = {k.replace(" sin clima", ""): v["pr_auc"] for k, v in json.loads(ruta.read_text()).items()}
    orden = sorted(c.items(), key=lambda kv: -kv[1])
    tope = max(c.values()) * 1.12
    azar = met.get("tasa_pos", 0)
    claves = {"Persistencia": "persistencia", "Climatología": "climatologia", "XGBoost": "xgboost",
              "CNN": "cnn"}
    filas = "".join(
        f"<div class='hb{' act' if n == meta['modelo'] else ''}'>"
        f"<span class='hb-n'>{t(claves[n], n) if n in claves else n}</span>"
        f"<div class='hb-b'><i style='width:{v / tope * 100:.1f}%'></i></div>"
        f"<b>{num(v, 3)}</b></div>" for n, v in orden)
    return (f"<div class='hbs'><div class='hb-azar' style='left:calc(7.2rem + (100% - 10.6rem) * {azar / tope:.4f})'>"
            f"<span>azar {num(azar, 3)}</span></div>{filas}</div>")


def espacial_html() -> str:
    """Validación espacial: por grupo, PR-AUC de la CNN y si le gana a cada rival."""
    e = json.loads((DATOS / "espacial.json").read_text())
    g = grupos_espaciales(H["etiqueta"])
    rgba = np.zeros(g.shape + (4,), dtype=np.uint8)        # fuera de lo analizado: transparente
    for k, col in enumerate(COLOR_GRUPO):
        rgba[(g == k) & H["etiqueta"]] = col + (255,)
    gana_c = sum(f["CNN"] > f["Climatología"] for f in e)
    gana_x = sum(f["CNN"] > f["XGBoost"] for f in e)
    marca = lambda ok: "<span class='ok'>✓</span>" if ok else "<span class='no'>✗</span>"
    filas = "".join(
        f"<div class='eg'><span class='eg-n'><i style='background:rgb{COLOR_GRUPO[f['fold']]}'></i>Grupo {f['fold'] + 1}</span>"
        f"<b>{num(f['CNN'], 3)}</b>{marca(f['CNN'] > f['Climatología'])}{marca(f['CNN'] > f['XGBoost'])}</div>"
        for f in e)
    return (f"<div class='esp'><img src='{png_url(rgba, 2)}' alt='Grupos espaciales'>"
            f"<div class='esp-t'><div class='eg eg-cab'><span>grupo</span><span>CNN</span>"
            f"<span>vs. clim.</span><span>vs. XGB</span></div>{filas}"
            f"<div class='esp-res'>Le gana a la climatología en <b>{gana_c} de {len(e)}</b> y al "
            f"XGBoost en <b>{gana_x} de {len(e)}</b>.</div></div></div>")


with st.container(key="pag_modelo"):
    seccion("modelo", "Cómo funciona",
            "De la detección satelital a la alerta, y cómo se comprobó que funciona.")
    pasos = [("satelite", "Satélite", "satelite"), ("grilla", "Grilla mensual", "cubo"),
             ("recorte", "Recuadro 15 × 15", "recuadro"), ("red", "CNN", "cnn"),
             ("porcentaje", "Probabilidad", "submuestreo"), ("envio", "App y alertas", "bot")]
    linea = "<i>→</i>".join(
        f"<span class='mp termino' data-t='{cl}' tabindex='0'><span class='ico'><svg viewBox='0 0 24 24'>"
        f"{ICONO[ic]}</svg></span>{ti}</span>" for ic, ti, cl in pasos)
    st.markdown(f"<div class='mpasos'>{linea}</div>", unsafe_allow_html=True)
    v1, v2 = st.columns(2, gap="small")
    with v1, st.container(key="card_g_comp"):
        st.markdown(cabecera("barras", "Contra qué se comparó", None, "PR-AUC en 2024-2026"),
                    unsafe_allow_html=True)
        st.markdown(comparacion_html(), unsafe_allow_html=True)
    with v2, st.container(key="card_g_esp"):
        st.markdown(cabecera("grilla", "¿Funciona en zonas que no vio?", "espacial",
                             "validación espacial"), unsafe_allow_html=True)
        st.markdown(espacial_html(), unsafe_allow_html=True)

# ------------------------------------------------------------------ seguimiento
@st.cache_data
def seguimiento() -> pd.DataFrame:
    """Pronóstico contra lo observado, mes a mes (app/estado/monitoreo.csv)."""
    ruta = AQUI / "estado" / "monitoreo.csv"
    if not ruta.exists():
        return pd.DataFrame()
    return pd.read_csv(ruta, dtype={"mes": str}).dropna(subset=["pr_auc"]).reset_index(drop=True)


def seguimiento_html(sg: pd.DataFrame) -> str:
    """PR-AUC de la red y de la climatología por mes, con el cambio de
    satélite marcado y los meses de producción sombreados."""
    n = len(sg)
    tope = float(max(sg.pr_auc.max(), sg.pr_auc_clim.max())) * 1.12
    x = lambda k: (k + .5) / n * 100  # noqa: E731
    y = lambda v: 100 - v / tope * 100  # noqa: E731
    linea = lambda col: " ".join(f"{x(k):.2f},{y(v):.2f}" for k, v in enumerate(sg[col]))  # noqa: E731
    svg = (f"<svg viewBox='0 0 100 100' preserveAspectRatio='none'>"
           f"<polyline points='{linea('pr_auc_clim')}' fill='none' stroke='#5C626C' stroke-width='1.6' "
           f"vector-effect='non-scaling-stroke'/>"
           f"<polyline points='{linea('pr_auc')}' fill='none' stroke='#FF6B2C' stroke-width='2.2' "
           f"vector-effect='non-scaling-stroke' stroke-linejoin='round'/></svg>")
    extra = "".join(f"<div class='gl' style='top:{y(v):.2f}%'><span>{num(v, 1)}</span></div>"
                    for v in np.arange(.1, tope, .1))
    prod = sg.index[sg.origen == "produccion"]
    if len(prod):
        extra += f"<div class='prod' style='left:{prod.min() / n * 100:.2f}%;right:0'></div>"
    cambio = sg.index[sg.satelite == "NOAA-20"]
    if len(cambio):
        extra += (f"<div class='cambio' style='left:{cambio.min() / n * 100:.2f}%'>"
                  f"<span>NOAA-20</span></div>")
    hit = "".join(
        f"<i title='{MES_CORTO[int(r.mes[5:]) - 1]} {r.mes[:4]} · red {num(r.pr_auc, 3)} · "
        f"climatología {num(r.pr_auc_clim, 3)} · detectó {pct(r.recall, 0)} de "
        f"{num(r.positivos)} zonas con foco · {'prueba' if r.origen == 'test' else 'producción'}'></i>"
        for r in sg.itertuples())
    eje = "".join(f"<span style='left:{x(k):.2f}%'>{r.mes[:4]}</span>"
                  for k, r in enumerate(sg.itertuples()) if r.mes.endswith("-01"))
    return (f"<div class='sg'><div class='sg-ley'><span><i style='background:#FF6B2C'></i>Red (CNN)</span>"
            f"<span><i style='background:#5C626C'></i>Climatología de cada zona</span>"
            f"<span><i style='background:rgba(255,107,44,.25);height:9px'></i>Meses en producción</span></div>"
            f"<div class='sg-area'>{extra}{svg}<div class='sg-hit'>{hit}</div></div>"
            f"<div class='sg-eje'>{eje}</div></div>")


SG = seguimiento()
if len(SG):
    with st.container(key="pag_seguimiento"):
        seccion("seguimiento", "¿Sigue acertando?",
                "Cada mes, cuando ya se sabe dónde hubo fuego, el pronóstico se compara con lo que pasó.")
        with st.container(key="card_g_seg"):
            st.markdown(cabecera("barras", "PR-AUC de cada mes pronosticado", "pr-auc",
                                 f"{len(SG)} meses · {SG.mes.iloc[0][:4]}–{SG.mes.iloc[-1][:4]}"),
                        unsafe_allow_html=True)
            st.markdown(seguimiento_html(SG), unsafe_allow_html=True)
        gana = int((SG.pr_auc > SG.pr_auc_clim).sum())
        n_prod = int((SG.origen == "produccion").sum())
        ult = SG.iloc[-1]
        st.markdown(
            f"<div class='pks'>"
            f"<div class='pk sg1'><div class='pk-et'><i></i>Meses evaluados</div>"
            f"<div class='pk-datos'><div><b>{len(SG)}</b><span>en total</span></div>"
            f"<div><b>{len(SG) - n_prod}</b><span>de prueba</span></div>"
            f"<div><b>{n_prod}</b><span>en producción</span></div></div></div>"
            f"<div class='pk sg2'><div class='pk-et'><i></i>Contra la climatología</div>"
            f"<div class='pk-datos'><div><b>{gana} de {len(SG)}</b><span>meses le gana</span></div>"
            f"<div><b>{num(SG.pr_auc.median(), 3)}</b><span>PR-AUC mediana red</span></div>"
            f"<div><b>{num(SG.pr_auc_clim.median(), 3)}</b><span>mediana climatología</span></div></div></div>"
            f"<div class='pk sg3'><div class='pk-et'><i></i>Último mes · {MES_CORTO[int(ult.mes[5:]) - 1]} {ult.mes[:4]}</div>"
            f"<div class='pk-datos'><div><b>{num(ult.pr_auc, 3)}</b><span>PR-AUC red</span></div>"
            f"<div><b>{pct(ult.recall, 0)}</b><span>focos anticipados</span></div>"
            f"<div><b>{ult.satelite}</b><span>satélite</span></div></div></div></div>",
            unsafe_allow_html=True)

# ------------------------------------------------------------------ límites
ICONO.update({
    "ojo": '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="2.5"/>',
    "nube": '<path d="M7 18h10a4 4 0 0 0 0-8 6 6 0 0 0-11.3 1.5A3.3 3.3 0 0 0 7 18z"/>',
    "prohibido": '<circle cx="12" cy="12" r="8"/><path d="M6.5 6.5l11 11"/>',
    "carpeta": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "gente": '<circle cx="9" cy="8" r="3"/><path d="M3 19a6 6 0 0 1 12 0"/><circle cx="17" cy="9" r="2.3"/><path d="M15.5 14.5A5 5 0 0 1 21 19"/>',
})

with st.container(key="pag_limites"):
    seccion("limites", "Qué no es y con qué está hecho",
            "Lo que no hay que pedirle al modelo, la ficha técnica y el equipo.")
    mm, prueba_m = meta["metricas"], meta["metricas"].get("test", {})
    limites = "".join(
        f"<div class='lim'><span class='ico'><svg viewBox='0 0 24 24'>{ICONO[ic]}</svg></span>"
        f"<div><b>{ti}</b><span>{tx}</span></div></div>"
        for ic, ti, tx in [
            ("ojo", "Detecta focos, no incendios",
             f"Son {t('satelite', 'detecciones satelitales')}: incluyen quemas agrícolas y se pierden focos bajo nubes o humo."),
            ("nube", "No usa el pronóstico del tiempo",
             f"Se probó sumar clima de NASA POWER y {t('memoria', 'no mejoró')}."),
            ("prohibido", "No analiza la franja de flaring",
             f"El Alto Valle y el Valle Medio quedan dentro de la {t('franja', 'franja excluida')}."),
            ("reloj", "Los datos de 2026 son preliminares",
             f"Desde agosto son {t('nrt', 'de tiempo casi real')} y pueden contar de menos."),
            ("pin", "No mide en el terreno",
             f"No tiene sensores propios. Proyectos como {t('firenova', 'FireNova')} miden en el "
             f"lugar: se complementan.")])
    ficha = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in [
        ("Modelo", f"{meta['modelo']} · {num(mm.get('parametros', 0))} parámetros · semilla con mejor validación"),
        ("Entrada", "recuadro 15 × 15 · focos del último mes, tierra, climatología + mes"),
        ("Datos", f"{num(len(df))} zonas de 0,1° × {num(len(H['meses']))} meses · NASA FIRMS VIIRS"),
        ("División", "train 2012-21 · val 2022-23 · prueba 2024-26 · validación espacial 5 grupos"),
        ("Umbral", f"{pct(meta['umbral'], 2)} · recall 70 % en validación"),
        ("Prueba", f"PR-AUC {num(prueba_m.get('pr_auc', 0), 3)} · ROC-AUC {num(prueba_m.get('roc_auc', 0), 2)} · "
                   f"recall {pct(prueba_m.get('recall', 0), 0)} · precisión {pct(prueba_m.get('precision', 0), 1)}"),
        ("Export", f"TensorFlow Lite · {num(mm.get('kb_tflite', 0))} KB"),
        ("Stack", "Keras · scikit-learn · XGBoost · Streamlit · pydeck · GitHub Actions"),
    ])
    st.markdown(f"""<div class="fin">
  <div class="fin-c">{cabecera('prohibido', 'Qué no es')}<div class="lims">{limites}</div></div>
  <div class="fin-c">{cabecera('red', 'Ficha técnica', None, 'modelo en uso')}<dl class="ficha">{ficha}</dl></div>
  <div class="fin-c">{cabecera('gente', 'El equipo y el repo')}
    <div class="eq"><b>Grupo 3</b><span>Juan Cruz Chocobares · Agustín Formenti · Victoria Ortiz</span></div>
    <div class="eq"><b>UCA Rosario · 2026</b><span>Licenciatura en Ciencia de Datos</span></div>
    <div class="repo">
      <div><code>knime/</code><span>Minería de Datos y Big Data</span></div>
      <div><code>notebooks/ · app/</code><span>IA y Aprendizaje Automático I</span></div>
      <div><code>ia2/</code><span>IA y Aprendizaje Automático II</span></div>
    </div>
    <a class="repo-link" href="https://github.com/aformen9/PatagonIA" target="_blank" rel="noopener">github.com/aformen9/PatagonIA ↗</a>
  </div>
</div>
<div class="aviso-fin"><span class="tag">Académico</span><span>Trabajo académico · <b>no reemplaza al
  Servicio Nacional de Manejo del Fuego</b> · ante un incendio, llamá al <b>911</b>.</span>
  <span class="aviso-dat">Datos: NASA FIRMS (VIIRS) · mapa © OpenStreetMap, © CARTO · pronóstico de {mes_largo}</span></div>""",
                unsafe_allow_html=True)

# ------------------------------------------------------------------ índice
# Línea de tiempo fija a la derecha: un punto por sección, se enciende la
# sección visible y la línea se llena con el avance. Streamlit no ejecuta
# <script> en markdown, así que se inyecta desde un componente invisible
# (mismo origen que la página) sobre el documento principal.
componentes.html("""
<script>
(() => {
  const P = window.parent, D = P.document;
  const SECS = %s;
  const GLOS = %s;
  const IR_A = %s;
  let riel = D.getElementById("riel");
  if (!riel) { riel = D.createElement("nav"); riel.id = "riel"; D.body.appendChild(riel); }
  const presentes = SECS.filter(([id]) => D.getElementById(id));
  riel.innerHTML = '<div class="riel-linea"><span class="riel-prog"></span></div>' +
    presentes.map(([id, t], k) =>
      `<a href="#${id}" data-id="${id}" aria-label="${t}"><span><em>${String(k + 1).padStart(2, "0")}</em>${t}</span><i></i></a>`
    ).join("");
  const desplazable = () => {
    for (const sel of ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', "section.main"]) {
      const el = D.querySelector(sel);
      if (el && el.scrollHeight > el.clientHeight + 20) return el;
    }
    return D.scrollingElement;
  };
  // Cada sección es una página de pantalla completa (contenedor pag_*); el
  // CSS hace el snap y acá solo se calcula dónde empieza cada una.
  const pagina = id => {
    const el = D.getElementById(id);
    return (el && el.closest('[class*="st-key-pag_"]')) || el;
  };
  const destino = (sc, k) => {
    const base = sc === D.scrollingElement ? 0 : sc.getBoundingClientRect().top;
    return pagina(presentes[k][0]).getBoundingClientRect().top - base + sc.scrollTop;
  };
  riel.querySelectorAll("a").forEach((a, k) => a.addEventListener("click", e => {
    e.preventDefault();
    riel.classList.add("elegido");   // se cierra al elegir...
    const sc = desplazable();
    sc.scrollTo({top: Math.max(destino(sc, k), 0), behavior: "smooth"});
  }));
  riel.addEventListener("mouseleave", () => riel.classList.remove("elegido"));  // ...y se reinicia al salir

  // Términos: clic en una palabra subrayada abre su explicación al costado.
  P.__glosario = GLOS;
  let ficha = D.getElementById("ficha-termino");
  if (!ficha) {
    ficha = D.createElement("aside"); ficha.id = "ficha-termino";
    ficha.innerHTML = '<button class="ft-cerrar" aria-label="Cerrar">×</button>' +
      '<div class="ft-rotulo">Explicación</div><h3></h3><div class="ft-cuerpo"></div>';
    D.body.appendChild(ficha);
  }
  const cerrarFicha = () => {
    D.getElementById("ficha-termino").classList.remove("abierta");
    D.querySelectorAll(".termino.activo").forEach(x => x.classList.remove("activo"));
  };
  if (P.__terminoClic) D.removeEventListener("click", P.__terminoClic, true);
  if (P.__terminoTecla) D.removeEventListener("keydown", P.__terminoTecla, true);
  P.__terminoClic = e => {
    const tt = e.target.closest && e.target.closest(".termino");
    if (tt) {
      const g = P.__glosario[tt.dataset.t]; if (!g) return;
      const f = D.getElementById("ficha-termino");
      f.querySelector("h3").textContent = g[0];
      f.querySelector(".ft-cuerpo").innerHTML = g[1];
      f.scrollTop = 0; f.classList.add("abierta");
      D.querySelectorAll(".termino.activo").forEach(x => x.classList.remove("activo"));
      tt.classList.add("activo"); e.preventDefault(); return;
    }
    if (e.target.closest && (e.target.closest(".ft-cerrar") || !e.target.closest("#ficha-termino"))) cerrarFicha();
  };
  P.__terminoTecla = e => {
    if (e.key === "Escape") cerrarFicha();
    if ((e.key === "Enter" || e.key === " ") && e.target.classList && e.target.classList.contains("termino")) {
      e.preventDefault(); e.stopImmediatePropagation(); e.target.click();
    }
  };
  D.addEventListener("click", P.__terminoClic, true);
  D.addEventListener("keydown", P.__terminoTecla, true);
  // Paginación: cada gesto de rueda o tecla pasa exactamente una página.
  // No se intercepta si el gesto es para algo de adentro (mapa con zoom,
  // listas con scroll propio) o si la página es más alta que la pantalla y
  // todavía queda contenido por ver (expander abierto, pantalla chica).
  const actual = sc => {
    let a = 0;
    presentes.forEach((_, k) => { if (destino(sc, k) <= sc.scrollTop + 8) a = k; });
    return a;
  };
  let ocupado = false, calma;
  const ir = (sc, dir) => {
    const k = actual(sc), sig = Math.min(Math.max(k + dir, 0), presentes.length - 1);
    if (sig === k) return;
    ocupado = true;
    sc.scrollTo({top: Math.max(destino(sc, sig), 0), behavior: "smooth"});
  };
  const liberar = () => { clearTimeout(calma); calma = setTimeout(() => { ocupado = false; }, 260); };
  const nativo = (sc, dir, objetivo) => {
    for (let n = objetivo; n && n !== sc; n = n.parentElement) {
      if (n.matches && n.matches('[data-testid="stDeckGlJsonChart"], [data-testid="stDataFrame"], .vega-embed')) return true;
      // Algo con scroll propio (lista de zonas, tablas): la rueda es suya,
      // aunque esté en el principio o el final. No cambia de página.
      const st = P.getComputedStyle(n);
      if (/(auto|scroll)/.test(st.overflowY) && n.scrollHeight > n.clientHeight + 2) return true;
    }
    const caja = pagina(presentes[actual(sc)][0]).getBoundingClientRect();
    const vista = sc === D.scrollingElement ? {top: 0, bottom: P.innerHeight} : sc.getBoundingClientRect();
    return dir > 0 ? caja.bottom > vista.bottom + 4 : caja.top < vista.top - 4;
  };
  // Mismo corte que el CSS: en pantallas chicas no hay páginas completas.
  const sinPaginas = () => P.matchMedia("(max-width: 1000px), (max-height: 540px)").matches;
  const rueda = e => {
    if (sinPaginas()) return;
    if (e.target.closest && e.target.closest("#ficha-termino")) return;
    if (e.ctrlKey || Math.abs(e.deltaY) < Math.abs(e.deltaX) || Math.abs(e.deltaY) < 2) return;
    const sc = desplazable(), dir = e.deltaY > 0 ? 1 : -1;
    if (!ocupado && nativo(sc, dir, e.target)) return;
    e.preventDefault();
    if (ocupado) { liberar(); return; }
    ir(sc, dir); liberar();
    setTimeout(liberar, 650);
  };
  const tecla = e => {
    if (sinPaginas()) return;
    const t = e.target;
    if (t && (t.isContentEditable || /INPUT|TEXTAREA|SELECT/.test(t.tagName) || t.closest('[role="listbox"],[role="slider"]'))) return;
    const dir = {PageDown: 1, ArrowDown: 1, " ": e.shiftKey ? -1 : 1, PageUp: -1, ArrowUp: -1}[e.key];
    if (!dir) return;
    const sc = desplazable();
    if (nativo(sc, dir, null)) return;
    e.preventDefault();
    if (!ocupado) { ir(sc, dir); setTimeout(liberar, 650); }
  };
  if (P.__pagRueda) D.removeEventListener("wheel", P.__pagRueda, {capture: true});
  if (P.__pagTecla) D.removeEventListener("keydown", P.__pagTecla, true);
  P.__pagRueda = rueda; P.__pagTecla = tecla;
  D.addEventListener("wheel", rueda, {capture: true, passive: false});
  D.addEventListener("keydown", tecla, true);
  let quieto;
  const actualizar = () => {
    const sc = desplazable();
    let activo = 0;
    presentes.forEach(([id], k) => {
      if (k && destino(sc, k) <= sc.scrollTop + P.innerHeight * 0.5) activo = k;
    });
    riel.querySelectorAll("a").forEach((a, k) => {
      a.classList.toggle("activo", k === activo);
      a.classList.toggle("pasado", k < activo);
    });
    const tot = sc.scrollHeight - sc.clientHeight;
    const linea = riel.querySelector(".riel-linea");
    riel.querySelector(".riel-prog").style.height =
      (tot > 0 ? Math.min(sc.scrollTop / tot, 1) : 0) * linea.clientHeight + "px";
  };
  const alMover = e => {
    // Solo cuenta el scroll de la página: no el de la lista de zonas ni el
    // reacomodo que hace Streamlit al recalcular.
    const sc = desplazable();
    if (e && e.target !== sc && e.target !== D) return;
    if (Math.abs(sc.scrollTop - (P.__ultimoTop || 0)) < 3) return;
    P.__ultimoTop = sc.scrollTop;
    riel.classList.add("moviendo");
    clearTimeout(quieto);
    quieto = setTimeout(() => riel.classList.remove("moviendo"), 1400);
    P.requestAnimationFrame(actualizar);
  };
  if (P.__rielMover) D.removeEventListener("scroll", P.__rielMover, true);
  P.__rielMover = alMover;
  D.addEventListener("scroll", alMover, true);
  if (IR_A) setTimeout(() => {
    const k = presentes.findIndex(([id]) => id === IR_A);
    const sc = desplazable();
    if (k >= 0) sc.scrollTo({top: Math.max(destino(sc, k), 0), behavior: "smooth"});
  }, 350);
  P.__ultimoTop = desplazable().scrollTop;
  actualizar(); setTimeout(actualizar, 600);

  // Flecha que salta abajo de la lista de zonas mientras quede lista por ver.
  const flechaLista = () => {
    const lista = D.querySelector(".st-key-lista_zonas");
    if (!lista) return;
    const caja = lista.parentElement;
    caja.style.position = "relative";
    let fl = caja.querySelector(":scope > .flecha-lista");
    let so = caja.querySelector(":scope > .sombra-lista");
    if (!fl) {
      so = D.createElement("div"); so.className = "sombra-lista"; caja.appendChild(so);
      fl = D.createElement("div"); fl.className = "flecha-lista"; fl.textContent = "↓"; caja.appendChild(fl);
    }
    const ver = () => {
      const falta = lista.scrollHeight - lista.clientHeight - lista.scrollTop > 6;
      fl.classList.toggle("oculta", !falta); so.classList.toggle("oculta", !falta);
    };
    if (!lista.dataset.flecha) { lista.dataset.flecha = "1"; lista.addEventListener("scroll", ver, {passive: true}); }
    ver();
  };
  // Zoom propio: un clic manda a deck.gl el mismo gesto que la rueda, en el
  // centro del mapa (deck.gl maneja la vista e ignora los botones del mapa base).
  const zoomMapas = () => {
    D.querySelectorAll('[data-testid="stDeckGlJsonChart"]').forEach(m => {
      if (m.querySelector(".zoom-mapa")) return;
      const z = D.createElement("div"); z.className = "zoom-mapa";
      z.innerHTML = '<button aria-label="Acercar">+</button><button aria-label="Alejar">−</button>';
      m.style.position = "relative"; m.appendChild(z);
      z.querySelectorAll("button").forEach((bt, i) => bt.addEventListener("click", e => {
        e.preventDefault(); e.stopPropagation();
        const lienzo = m.querySelector("canvas"); if (!lienzo) return;
        const r = lienzo.getBoundingClientRect();
        lienzo.dispatchEvent(new P.WheelEvent("wheel", {deltaY: i ? 180 : -180, deltaMode: 0,
          clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
          bubbles: true, cancelable: true}));
      }));
    });
  };
  // Panel "zonas con foco esperadas": mismo margen libre en los 4 lados,
  // dentro del espacio entre el texto, el índice lateral y las tarjetas.
  const centrarPanel = () => {
    const hero = D.querySelector(".hero"), c = D.querySelector(".hero .comparar"),
          k = D.querySelector(".kpis");
    if (!hero || !c || !k) return;
    if (P.innerWidth <= 1000) { c.style.cssText = ""; return; }
    const izq = hero.children[0].getBoundingClientRect();
    const sep = parseFloat(P.getComputedStyle(hero).columnGap) || 0;
    c.style.alignSelf = "start"; c.style.marginTop = "0px";
    const alto = c.getBoundingClientRect().height;
    const m = Math.max((k.getBoundingClientRect().top - izq.top - alto) / 2, 12);
    c.style.marginTop = m + "px";
    // a la izquierda se mide hasta donde termina el texto (la línea más
    // larga del titular o del párrafo), no hasta el borde de su columna
    const rango = D.createRange();
    let finTexto = izq.left;
    hero.children[0].querySelectorAll("h1, p, .aviso").forEach(el => {
      rango.selectNodeContents(el);
      for (const r of rango.getClientRects()) if (r.width > 0) finTexto = Math.max(finTexto, r.right);
    });
    c.style.marginLeft = (m - (izq.right + sep - finTexto)) + "px";
    // a la derecha se mide hasta la columna de puntos del índice
    const punto = D.querySelector("#riel a i");
    const borde = punto && P.getComputedStyle(riel).display !== "none"
      ? punto.getBoundingClientRect().left : hero.getBoundingClientRect().right;
    c.style.marginRight = (m - (borde - hero.getBoundingClientRect().right)) + "px";
  };
  // Zoom según el alto real. deck.gl calcula la vista para el alto con que se
  // crea el mapa (ALTO_BASE) y al achicarlo por CSS recorta arriba y abajo. El
  // mapa deja su zoom objetivo en una marca oculta; acá se lleva el mapa al zoom
  // mínimo (un tope fijo) y desde ahí se sube exactamente a
  // zoom + log2(alto real / alto base). Es absoluto: repetirlo no lo descalibra.
  const ALTO_BASE = {"caja_mapa": 600, "caja_maquina": 460};
  const ZMIN = 2.0;
  const rueda1 = (lienzo, r, dy) => lienzo.dispatchEvent(new P.WheelEvent("wheel", {
    deltaY: dy, deltaMode: 0, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
    bubbles: true, cancelable: true}));
  // deck.gl calcula cada gesto desde el último estado ya dibujado: los pasos
  // se mandan de a uno, con una pausa corta entre cada uno.
  const espera = ms => new Promise(ok => setTimeout(ok, ms));
  const ajustarZoom = (forzar) => {
    D.querySelectorAll(".zoom-obj").forEach(async mk => {
      const caja = mk.dataset.caja, base = ALTO_BASE[caja];
      const m = D.querySelector(`.st-key-${caja} [data-testid="stDeckGlJsonChart"]`);
      const lienzo = m && m.querySelector("canvas");
      if (!lienzo || !base) return;
      const r = lienzo.getBoundingClientRect();
      if (r.height < 50) return;
      const clave = mk.dataset.t + "|" + Math.round(r.height);
      if (!forzar && m.dataset.zoomClave === clave) return;
      m.dataset.zoomClave = clave;
      if (m.__ajustando) return;
      m.__ajustando = true;
      const dpr = P.devicePixelRatio || 1;
      for (let k = 0; k < 9; k++) { rueda1(lienzo, r, 5000 * dpr); await espera(30); }  // al zoom mínimo
      let falta = parseFloat(mk.dataset.zoom) + Math.log2(r.height / base) - ZMIN;
      while (falta > 0.01) {
        const paso = Math.min(falta, 0.9);
        const x = -Math.log(Math.pow(2, 1 - paso) - 1);             // inversa de la rueda de deck.gl
        rueda1(lienzo, r, -100 * x * dpr); await espera(30);
        falta -= paso;
      }
      m.__ajustando = false;
      if (!m.dataset.observado) {
        m.dataset.observado = "1";
        new P.ResizeObserver(() => { clearTimeout(m.__tz); m.__tz = setTimeout(() => ajustarZoom(false), 250); }).observe(lienzo);
      }
    });
  };
  const alCambiar = () => { flechaLista(); zoomMapas(); centrarPanel();
                            clearTimeout(P.__tZoom); P.__tZoom = setTimeout(() => ajustarZoom(false), 1000); };
  setTimeout(() => ajustarZoom(false), 1600);
  flechaLista(); zoomMapas(); centrarPanel(); setTimeout(alCambiar, 800);
  if (P.__alRedim) P.removeEventListener("resize", P.__alRedim);
  P.__alRedim = () => { clearTimeout(P.__tRedim); P.__tRedim = setTimeout(centrarPanel, 120); };
  P.addEventListener("resize", P.__alRedim);
  if (P.__obsLista) P.__obsLista.disconnect();
  P.__obsLista = new P.MutationObserver(() => { clearTimeout(P.__tObs); P.__tObs = setTimeout(alCambiar, 250); });
  P.__obsLista.observe(D.querySelector('[data-testid="stMain"]') || D.body, {childList: true, subtree: true});
})();
</script>
""" % (json.dumps(SECCIONES, ensure_ascii=False),
       json.dumps(GLOSARIO, ensure_ascii=False),
       json.dumps(st.session_state.pop("ir_a", None))), height=0)
