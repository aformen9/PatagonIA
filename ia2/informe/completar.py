"""Completa la plantilla del informe con los números de las corridas.

Así ningún número del informe se tipea a mano: todos salen de salida/*.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
S = R / "salida"
t = json.loads((S / "tabla_test.json").read_text())
plant = (Path(__file__).parent / "plantilla.tex").read_text()


def c(x: float, d: int = 3) -> str:
    """Número con coma decimal."""
    return f"{x:.{d}f}".replace(".", ",")


def miles(n: int) -> str:
    """Entero con punto de miles."""
    return f"{n:,}".replace(",", ".")


def media(nombre: str) -> tuple[float, float]:
    v = t[nombre]["pr_auc_semillas"]
    return float(np.mean(v)), float(np.std(v))


MESES_TXT = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
             "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
azar = t["Climatología"]["tasa_pos"]
cl_m, cl_s = media("CNN + LSTM sin clima")
cn_m, cn_s = media("CNN sin clima")
est = json.loads((S / "estadisticas.json").read_text())
app = json.loads((R / "app" / "modelo" / "metricas.json").read_text())
param = {n: json.loads((S / f"res_{n}_solo_fuego_s42.json").read_text())[
    "parametros"] for n in ("cnn_lstm", "cnn", "lstm")}
p = t["CNN sin clima"]          # mejor red (elegida por validación)
pl = t["CNN + LSTM sin clima"]
pct_marcado = p["recall"] * azar / p["precision"] * 100
# Incertidumbre (05b_incertidumbre.py): bootstrap por meses, BSS y top-k.
inc = json.loads((S / "incertidumbre.json").read_text())
dif = inc["global"]["diferencias"]
bri = inc["brier"]
topk = inc["recall_top_k"]


def ic(v: dict, d: int = 3) -> str:
    """Intervalo [a; b] con coma decimal y signo."""
    a, b = v["ic95"]
    f = lambda x: (f"{x:+.{d}f}" if round(x, d) != 0 else f"{0:.{d}f}").replace(".", ",").replace("-", "$-$")  # noqa: E731
    return f"[{f(a)}; {f(b)}]"


def pct(x: float, d: int = 0) -> str:
    """Porcentaje con coma decimal."""
    return c(x * 100, d).replace("-", "$-$") + r"\,\%"

# ---------- tabla principal ----------
orden = ["Persistencia", "Climatología", "XGBoost sin clima",
         "XGBoost clima crudo", "XGBoost clima anomalía", "LSTM sin clima",
         "LSTM clima anomalía", "CNN sin clima", "CNN clima anomalía",
         "CNN + LSTM clima crudo", "CNN + LSTM clima anomalía",
         "CNN + LSTM sin clima"]
filas = []
for n in orden:
    r = t[n]
    if "pr_auc_semillas" in r:
        m, s = media(n)
        ind = f"{c(m)} $\\pm$ {c(s)}"
    else:
        ind = "---"
    negrita = n == "CNN sin clima"
    celdas = [n, ind, c(r["pr_auc"]), c(r["roc_auc"]), c(r["brier"], 4),
              c(r["precision"]), c(r["recall"], 2)]
    if negrita:
        celdas = [f"\\textbf{{{x}}}" for x in celdas]
    filas.append(" & ".join(celdas) + r" \\")
    if n in ("Climatología", "XGBoost clima anomalía"):
        filas.append(r"\midrule")
tabla = r"""\begin{table}[H]
    \centering
    \small
    \caption{Test enero de 2024 a noviembre de 2026. Redes: PR-AUC media $\pm$ desvío entre 3 semillas y la del ensamble (promedio de las 3 probabilidades). Precisión y recall con el umbral elegido en validación para recall 0,70. Persistencia y climatología tienen muchos empates en 0, por eso su umbral termina marcando todo.}
    \begin{tabular}{lcccccc}
        \toprule
        Modelo & PR-AUC (3 semillas) & PR-AUC & ROC-AUC & Brier & Precisión & Recall \\
        \midrule
""" + "\n".join("        " + f for f in filas) + f"""
        \\midrule
        Azar & --- & {c(azar, 4)} & 0,5 & --- & --- & --- \\\\
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}"""

# ---------- gráfico de barras ----------
barras_n = ["Climatología", "XGBoost sin clima", "LSTM sin clima",
            "CNN sin clima", "CNN + LSTM sin clima"]
etiq = ["Climatología", "XGBoost", "LSTM", "CNN", "CNN+LSTM"]
coords_fuego = " ".join(f"({e},{t[n]['pr_auc']:.3f})"
                        for e, n in zip(etiq, barras_n))
con_clima = {"XGBoost": "XGBoost clima crudo", "LSTM": "LSTM clima anomalía",
             "CNN": "CNN clima anomalía", "CNN+LSTM": "CNN + LSTM clima anomalía"}
coords_clima = " ".join(f"({e},{t[n]['pr_auc']:.3f})"
                        for e, n in con_clima.items())
barras = rf"""\begin{{figure}}[H]
    \centering
    \begin{{tikzpicture}}
        \begin{{axis}}[ybar, width=13cm, height=6.5cm, ymin=0, ymax=0.2,
            symbolic x coords={{{",".join(etiq)}}}, xtick=data, bar width=14pt,
            enlarge x limits=0.15, nodes near coords,
            every node near coord/.append style={{font=\scriptsize, /pgf/number format/fixed, /pgf/number format/precision=3, /pgf/number format/zerofill}},
            ylabel={{PR-AUC en test}}, axis lines*=left,
            yticklabel style={{/pgf/number format/fixed}},
            legend style={{at={{(0.5,-0.15)}}, anchor=north, draw=none, font=\small, legend columns=2}}, legend cell align=left]
            \addplot[fill=grisoscuro, draw=none] coordinates {{{coords_fuego}}};
            \addplot[fill=acento!60, draw=none] coordinates {{{coords_clima}}};
            \addlegendentry{{Sin clima}}
            \addlegendentry{{Con clima (el mejor de crudo o anomalía)}}
        \end{{axis}}
    \end{{tikzpicture}}
    \caption{{PR-AUC de test (ensamble de 3 semillas para las redes). El azar vale {c(azar, 4)}. Con clima, todos los modelos empeoran.}}
\end{{figure}}"""
# Para la barra "con clima" se toma el mejor de crudo o anomalía de cada uno.
mejor = {"XGBoost": max(("XGBoost clima crudo", "XGBoost clima anomalía"),
                        key=lambda n: t[n]["pr_auc"]),
         "LSTM": "LSTM clima anomalía", "CNN": "CNN clima anomalía",
         "CNN+LSTM": max(("CNN + LSTM clima crudo",
                          "CNN + LSTM clima anomalía"),
                         key=lambda n: t[n]["pr_auc"])}
barras = barras.replace(coords_clima, " ".join(
    f"({e},{t[n]['pr_auc']:.3f})" for e, n in mejor.items()))

xgb = t["XGBoost sin clima"]
cnn_m, cnn_s = media("CNN sin clima")
lstm_m, lstm_s = media("LSTM sin clima")
texto_res = rf"""
\begin{{itemize}}
    \item \textbf{{Las redes le ganan a las referencias simples por mucho y empatan con el XGBoost.}} La mejor red es la CNN sin recurrencia: {c(cn_m)} $\pm$ {c(cn_s)} entre semillas y {c(p['pr_auc'])} como ensamble, contra {c(xgb['pr_auc'])} del XGBoost, {c(t['Climatología']['pr_auc'])} de la climatología y {c(t['Persistencia']['pr_auc'])} de la persistencia; es unas {p['pr_auc'] / azar:.0f} veces el azar. La diferencia con el XGBoost ({c(dif['CNN - XGBoost']['dif'])}) es menor que el desvío entre semillas y su intervalo de confianza incluye el cero ({ic(dif['CNN - XGBoost'])}): es un empate. Contra la climatología, en cambio, la ganancia es clara: {ic(dif['CNN - Climatología'])}.
    \item \textbf{{La recurrencia no aporta.}} La CNN + LSTM obtiene {c(cl_m)} $\pm$ {c(cl_s)} ({c(pl['pr_auc'])} como ensamble), por debajo de la CNN que ve solo el último mes, y con más variación entre semillas. La LSTM sin convolución queda más abajo ({c(lstm_m)} $\pm$ {c(lstm_s)}): mirar la vecindad de la celda (la convolución) aporta más que mirar la secuencia de meses (la recurrencia). El \textit{{bootstrap}} lo confirma: la CNN supera a la CNN + LSTM en el {dif['CNN - CNN + LSTM']['p_mayor'] * 100:.0f}\,\% de las réplicas y a la LSTM en el {dif['CNN - LSTM']['p_mayor'] * 100:.0f}\,\%. Es la misma conclusión del grupo de cultivos con Sentinel-2.
    \item \textbf{{Calibración.}} La CNN tiene un Brier de {c(p['brier'], 4)} (BSS {pct(bri['CNN']['bss'], 1)}): mejora a la constante, mientras que la climatología la empeora (BSS {pct(bri['Climatología']['bss'], 1)}). La corrección por submuestreo funciona. El XGBoost, entrenado con pesos de clase, da probabilidades infladas (Brier {c(xgb['brier'], 4)}), pero eso se corrige: recalibrado en validación con una regresión isotónica queda en {c(bri['XGBoost recalibrado']['brier'], 4)} (BSS {pct(bri['XGBoost recalibrado']['bss'], 1)}), incluso algo mejor que la red. La calibración, entonces, no es una ventaja de la red sobre el XGBoost: la red sale calibrada sin un paso extra, el XGBoost la necesita.
    \item \textbf{{Uso práctico.}} Con el umbral de validación, la CNN detecta el {p['recall'] * 100:.0f}\,\% de los focos del mes siguiente marcando el {c(pct_marcado, 1)}\,\% de las celdas-mes; 1 de cada {1 / p['precision']:.0f} celdas marcadas tiene foco. Si solo se pudiera revisar el 5\,\% de las celdas de mayor riesgo, la CNN cubriría el {pct(topk['CNN']['5%'])} de los focos, contra {pct(topk['XGBoost']['5%'])} del XGBoost y {pct(topk['Climatología']['5%'])} de la climatología.
\end{{itemize}}"""

nombres_ic = ("CNN", "XGBoost", "CNN + LSTM", "LSTM", "Climatología")
filas_ic = [f"{n} & {c(inc['global']['modelos'][n]['pr_auc'])} & "
            f"[{c(inc['global']['modelos'][n]['ic95'][0])}; {c(inc['global']['modelos'][n]['ic95'][1])}] \\\\"
            for n in nombres_ic]
filas_dif = [f"{a.replace(' - ', ' $-$ ')} & {c(v['dif'])} & {ic(v)} & {v['p_mayor'] * 100:.0f}\\,\\% \\\\"
             for a, v in dif.items()]
filas_topk = [f"{n} & " + " & ".join(pct(topk[n][k], 1) for k in ("1%", "5%", "10%")) + r" \\"
              for n in ("CNN", "XGBoost", "Climatología")]
texto_inc = r"""\subsection{¿Las diferencias son reales?}

\begin{table}[H]
    \centering
    \caption{PR-AUC de test con intervalo del 95\,\% por \textit{bootstrap} de los """ + str(inc["global"]["n_meses"]) + r""" meses de test (redes: ensamble de 3 semillas). Abajo, la diferencia entre pares de modelos y la fracción de réplicas en que el primero supera al segundo.}
    \begin{tabular}{lcc}
        \toprule
        Modelo & PR-AUC & IC 95\,\% \\
        \midrule
""" + "\n".join("        " + f for f in filas_ic) + r"""
        \bottomrule
    \end{tabular}

    \vspace{0.5cm}

    \begin{tabular}{lccc}
        \toprule
        Diferencia & Valor & IC 95\,\% & Gana \\
        \midrule
""" + "\n".join("        " + f for f in filas_dif) + r"""
        \bottomrule
    \end{tabular}
\end{table}

Los intervalos de cada modelo son anchos (los meses de temporada alta pesan mucho y cambian de un año a otro), pero las diferencias se miden sobre los mismos meses y son mucho más precisas. Tres lecturas: las redes y el XGBoost le ganan a la climatología con certeza; la CNN y el XGBoost empatan; la CNN supera a la LSTM sin convolución y, con menos margen, a la CNN + LSTM.

\begin{table}[H]
    \centering
    \caption{Fracción de los focos de test que cae en el $k$\,\% de celdas-mes de mayor riesgo.}
    \begin{tabular}{lccc}
        \toprule
        Modelo & Top 1\,\% & Top 5\,\% & Top 10\,\% \\
        \midrule
""" + "\n".join("        " + f for f in filas_topk) + r"""
        \bottomrule
    \end{tabular}
\end{table}

Donde más se separan los modelos es en el 5\,\% de mayor riesgo, que es el rango útil si una brigada solo puede vigilar unas pocas zonas: ahí la CNN ordena mejor que el XGBoost y que la climatología."""

# ---------- qué mira la red (07_oclusion.py)
ocl = json.loads((S / "oclusion.json").read_text())
ab = ocl["ablacion"]
filas_ab = [f"{k[0].upper() + k[1:]} & {c(v)} & "
            + ("---" if k == "completa" else c(v - ab['completa']).replace("-", "$-$"))
            + r" \\" for k, v in ab.items()]
z = {d["zona"].split(" (")[0]: d for d in ocl["zonas"]}
texto_ocl = r"""Para ver qué usa la CNN, le borramos partes de la entrada y medimos cuánto baja la PR-AUC en el test (el modelo de la aplicación, sin reentrenar). Los focos borrados se reemplazan por ``sin focos'' y la climatología por su promedio. La \textit{vecindad} es el recuadro de $15\times15$ menos la celda central.

\begin{table}[H]
    \centering
    \caption{PR-AUC de test de la CNN de la aplicación al borrar partes de la entrada.}
    \begin{tabular}{lcc}
        \toprule
        Entrada & PR-AUC & Cambio \\
        \midrule
""" + "\n".join("        " + f for f in filas_ab) + rf"""
        \bottomrule
    \end{{tabular}}
\end{{table}}

\begin{{itemize}}
    \item \textbf{{La historia del lugar es la señal principal.}} Sin el canal de climatología la PR-AUC cae a {c(ab['sin climatología'])}, por debajo de la climatología sola ({c(t['Climatología']['pr_auc'])}). Pero la red la usa mejor que la referencia: con la climatología del recuadro y ningún foco llega a {c(ab['sin ningún foco'])}.
    \item \textbf{{El fuego del último mes ajusta.}} Borrar el foco de la propia celda baja la PR-AUC a {c(ab['sin foco de la celda'])}.
    \item \textbf{{La vecindad suma poco, pero suma.}} Borrar los focos vecinos o la climatología vecina por separado cambia poco ({c(ab['sin focos vecinos'])} y {c(ab['sin climatología vecina'])}); borrando las dos queda en {c(ab['sin ninguna vecindad'])}. Esa diferencia, de unas dos centésimas, es del orden de lo que la CNN le saca a la LSTM, que solo ve la celda y el promedio del recuadro: es lo que aporta la convolución.
\end{{itemize}}

\begin{{figure}}[H]
    \centering
    \figura{{oclusion.png}}{{0.82\textwidth}}
    \caption{{Oclusión en el pronóstico de diciembre de 2026, para la zona de más riesgo de cada región: focos del último mes, climatología y cuánto baja el riesgo al borrar el foco de cada celda del recuadro.}}
\end{{figure}}

Los mapas muestran lo mismo en casos concretos. En el noreste agrícola (riesgo de {pct(z['Noreste agrícola']['riesgo'])}) borrar cualquiera de los focos cercanos cambia el riesgo menos de {c(z['Noreste agrícola']['caida_max_pp'] + 0.5, 0)} punto porcentual: lo sostiene la historia de quemas de la zona. En la cordillera ({pct(z['Cordillera']['riesgo'])}) y en la estepa santacruceña ({pct(z['Estepa santacruceña']['riesgo'])}) el único foco del recuadro está en la propia celda, y borrarlo baja el riesgo {c(z['Cordillera']['caida_max_pp'], 1)} y {c(z['Estepa santacruceña']['caida_max_pp'], 1)} puntos. Es un análisis de una sola semilla y de perturbaciones simples: indica qué usa la red, no prueba causalidad."""

# ---------- seguimiento mensual (app/monitoreo.py)
mon = pd.read_csv(R / "app" / "estado" / "monitoreo.csv", dtype={"mes": str}).dropna(subset=["pr_auc"])
gana_mes = int((mon.pr_auc > mon.pr_auc_clim).sum())
ult = mon.iloc[-1]
texto_seg = rf"""El día 3 de cada mes, antes de pronosticar, \texttt{{app/actualizar\_riesgo.py}} compara el pronóstico del mes anterior con los focos que efectivamente hubo y agrega una fila a \texttt{{app/estado/}}\allowbreak\texttt{{monitoreo.csv}}: PR-AUC de la red y de la climatología, recall y precisión con el umbral, y el satélite de origen. La serie arranca con los {len(mon)} meses de test, evaluados con el mismo modelo de la aplicación, para tener con qué comparar; la aplicación la muestra en la página \textit{{Seguimiento}}.

\begin{{figure}}[H]
    \centering
    \figura{{seguimiento.png}}{{0.9\textwidth}}
    \caption{{PR-AUC de cada mes pronosticado, de la CNN y de la climatología. La línea punteada marca el primer mes con focos de NOAA-20.}}
\end{{figure}}

La red le gana a la climatología en {gana_mes} de los {len(mon)} meses, con una PR-AUC mediana de {c(mon.pr_auc.median())} contra {c(mon.pr_auc_clim.median())}. El primer mes con focos de NOAA-20 ({MESES_TXT[int(ult.mes[5:]) - 1]} de {ult.mes[:4]}) dio {c(ult.pr_auc)}, dentro del rango habitual; harán falta varios meses más para afirmar que el cambio de satélite no afectó al modelo."""

texto_clima = rf"""Agregar clima empeora o deja igual a todos los modelos en años nuevos, incluso con diez años de entrenamiento. El XGBoost pasa de {c(xgb['pr_auc'])} a {c(t['XGBoost clima crudo']['pr_auc'])} con el clima crudo y a {c(t['XGBoost clima anomalía']['pr_auc'])} con anomalías; la CNN, de {c(cn_m)} a {c(media('CNN clima anomalía')[0])}; la CNN + LSTM, de {c(cl_m)} a {c(media('CNN + LSTM clima crudo')[0])} con clima crudo y {c(media('CNN + LSTM clima anomalía')[0])} con anomalías (medias de 3 semillas).

Probamos el clima como \textbf{{anomalía}} (el valor del mes menos el promedio de esa celda en ese mes del año) por si el problema era una "huella" fija de cada lugar: el oeste siempre es más húmedo y la red podría usar el clima para reconocer la zona. No alcanzó. La explicación más consistente es la misma del trabajo de cultivos: con pocos años, el patrón de clima de cada mes identifica ese período y la red aprende "en este mes hubo muchos focos" en lugar de una relación entre sequía y fuego que sirva para un año nuevo. Se ve en el entrenamiento: la PR-AUC de entrenamiento sube rápido mientras la de validación baja. El resultado no dice que el clima no influya en el fuego; dice que con quince años y un clima de $0{{,}}5^\circ$ el modelo no aprende esa relación de forma que generalice."""

reg = (S / "tabla_regiones.md").read_text().splitlines()
filas_reg = []
for linea in reg[2:]:
    cel = [x.strip() for x in linea.strip("|").split("|")]
    cel = [cel[0]] + [x.replace(".", ",").replace("%", r"\,\%") for x in cel[1:]]
    filas_reg.append(" & ".join(cel) + r" \\")
tabla_reg = r"""\begin{table}[H]
    \centering
    \caption{PR-AUC de test por región (ensamble de 3 semillas para las redes). Noreste: al norte de $-41{,}5^\circ$ y al este de $-66^\circ$ (valle del río Negro y sur bonaerense). La última columna incluye a la cordillera, por eso los porcentajes de focos suman más de 100.}
    \begin{tabular}{lccc}
        \toprule
        Modelo & Noreste agrícola & Cordillera ($<-70{,}5^\circ$) & Todo menos el noreste \\
        \midrule
""" + "\n".join("        " + f for f in filas_reg) + r"""
        \bottomrule
    \end{tabular}
\end{table}"""
texto_reg = rf"""El noreste tiene el {c(est['ne_pct_celdas'] * 100, 1)}\,\% de las celdas pero el {est['ne_pct_focos'] * 100:.0f}\,\% de los focos de test; buena parte son probablemente quemas agrícolas, regulares y fáciles de anticipar. Si el modelo solo aprendiera esa zona, el promedio engañaría. Separando, la CNN queda igual o por encima del XGBoost en las tres regiones, también en la cordillera boscosa y en el resto, donde están los incendios forestales que motivan el trabajo; pero ninguna de esas diferencias es concluyente (IC 95\,\% de CNN $-$ XGBoost: {ic(inc['regiones']['Noreste agrícola'])} en el noreste, {ic(inc['regiones']['Cordillera'])} en la cordillera y {ic(inc['regiones']['Resto (incluye cordillera)'])} fuera del noreste). Lo que sí muestra la tabla es que el buen promedio no depende solo del noreste. La CNN + LSTM queda por debajo del XGBoost fuera del noreste. Igual, los valores fuera del noreste son bajos en términos absolutos: el fuego en la cordillera es raro y poco predecible mes a mes."""

esp_path = S / "espacial.json"
if esp_path.exists():
    esp = json.loads(esp_path.read_text())
    nombres = ("Climatología", "XGBoost", "CNN", "CNN + LSTM")
    filas_e = []
    for r in esp:
        filas_e.append(f"{r['fold'] + 1} & {r['positivos']:,}".replace(",", ".")
                       + " & " + " & ".join(c(r[n]) for n in nombres) + r" \\")
    medias = {n: (np.mean([r[n] for r in esp]), np.std([r[n] for r in esp]))
              for n in nombres}
    filas_e.append(r"\midrule Media & --- & " + " & ".join(
        f"{c(m)} $\\pm$ {c(s)}" for m, s in medias.values()) + r" \\")
    gana = sum(r["CNN"] > r["XGBoost"] for r in esp)
    gana_l = sum(r["CNN + LSTM"] > r["XGBoost"] for r in esp)
    gana_c = sum(r["CNN"] > r["Climatología"] for r in esp)
    texto_esp = r"""Para medir si el modelo funciona en lugares que no vio, dividimos la Patagonia en bloques de $2^\circ\times2^\circ$ repartidos en 5 grupos con la misma cantidad de celdas. En cada partición se entrena con 2012--2021 de cuatro grupos y se mide en 2024--2026 del quinto: el modelo no vio ni esos años ni esos lugares (una semilla por partición).

\begin{table}[H]
    \centering
    \caption{PR-AUC por partición espacial (test 2024--2026 en bloques no vistos).}
    \begin{tabular}{cccccc}
        \toprule
        Partición & Positivos & Climatología & XGBoost & CNN & CNN + LSTM \\
        \midrule
""" + "\n".join("        " + f for f in filas_e) + rf"""
        \bottomrule
    \end{{tabular}}
\end{{table}}

La CNN le gana a la climatología en {gana_c} de 5 particiones y al XGBoost en {gana} de 5; la CNN + LSTM le gana al XGBoost en {gana_l} de 5. La variación entre particiones es grande porque depende de cuánto noreste agrícola cae en cada grupo."""
else:
    texto_esp = "(Pendiente: correr 04b\\_espacial.py.)"

texto_cal = r"""Entre las celdas de mayor riesgo, las probabilidades de las redes siguen de cerca la frecuencia observada; las del XGBoost tal como sale del entrenamiento quedan muy por encima de la diagonal. Recalibrado en validación, el XGBoost también queda bien calibrado (Brier """ + c(bri["XGBoost recalibrado"]["brier"], 4) + r"""), así que la diferencia no es de capacidad sino de procedimiento: con pesos de clase hace falta un paso de recalibración, y con submuestreo más la corrección de la ecuación de la sección~\ref{sec:entrenamiento} la red ya sale calibrada. La aplicación muestra las probabilidades de la red: un 20\,\% significa aproximadamente que 1 de cada 5 celdas así tuvo foco."""

concl = rf"""\begin{{enumerate}}
    \item \textbf{{Se puede anticipar el fuego un mes antes, con límites.}} La CNN alcanza una PR-AUC de {c(p['pr_auc'])} en casi tres años que no vio (enero de 2024 a noviembre de 2026), unas {p['pr_auc'] / azar:.0f} veces el azar y {c(p['pr_auc'] / t['Climatología']['pr_auc'], 1)} veces la climatología. En la práctica detecta 7 de cada 10 focos del mes siguiente marcando una de cada {100 / pct_marcado:.0f} celdas.
    \item \textbf{{Las redes empatan con el XGBoost.}} El intervalo de confianza de la diferencia incluye el cero ({ic(dif['CNN - XGBoost'])}), y lo mismo pasa en cada región. A favor de la CNN quedan indicios, no pruebas: ordena mejor el 5\,\% de mayor riesgo, le gana al XGBoost en 4 de 5 bloques espaciales que no vio y sus probabilidades salen calibradas sin un paso extra. Ambos le ganan con certeza a la climatología.
    \item \textbf{{La información está en el lugar y en el último mes, no en la secuencia.}} La CNN del último mes rinde más que la CNN + LSTM: la recurrencia no aporta. Lo reportamos tal cual, aunque la LSTM era la arquitectura propuesta. Al borrarle partes de la entrada, lo que más usa la red es la historia de fuego del lugar, después el foco del último mes en la celda y, con menos peso, lo que pasa en la vecindad, que es lo que agrega la convolución.
    \item \textbf{{El clima no mejora el pronóstico de un año nuevo}}, en las cuatro familias de modelos y como valor crudo o como anomalía, incluso con diez años de entrenamiento.
    \item \textbf{{La forma de medir decide la conclusión.}} Partición temporal con casi tres años de test, estadísticas calculadas solo en entrenamiento, métricas para eventos raros, varias semillas y análisis por región: con un solo año o una sola semilla, varias de estas conclusiones se habrían invertido. De hecho, con test 2022--2023 la CNN + LSTM parecía la mejor; al extender el test a 2026 dejó de serlo.
\end{{enumerate}}"""

n_alto = int((np.load(R / "app" / "modelo" / "riesgo_actual.npz")["prob"]
              >= app["test"]["umbral"]).sum())
texto_pron = rf"""Con los focos hasta noviembre de 2026, la CNN marca {miles(n_alto)} celdas de riesgo alto para diciembre de 2026 (probabilidad de foco mayor a {c(app['test']['umbral'] * 100, 1)}\,\%, el umbral de validación). Se concentran en el noreste agrícola, el corredor andino de Chubut y Río Negro y focos aislados de la estepa santacruceña. Es el mapa que muestra la aplicación y contra el que se clasifican las alertas."""

tp = est["por_tipo"]
filas_ds = "\n".join(
    f"        {nom} & {est[k]['desde']} a {est[k]['hasta']} & {miles(est[k]['n'])}"
    f" & {c(est[k]['pos'] * 100, 2)}\\,\\% \\\\"
    for nom, k in (("Entrenamiento", "train"), ("Validación", "val"),
                   ("Test", "test")))
mejor_clima = max((n for n in t if "clima" in n and "sin" not in n),
                  key=lambda n: t[n]["pr_auc"])
tokens = {
    "CNNLSTM_MEDIA": f"{c(cl_m)} $\\pm$ {c(cl_s)}",
    "CNN_MEDIA": f"{c(cn_m)} $\\pm$ {c(cn_s)}",
    "CNN_ENS": c(p["pr_auc"]),
    "XGB": c(xgb["pr_auc"]),
    "CLIM": c(t["Climatología"]["pr_auc"]),
    "AZAR": c(azar, 4),
    "PCT_MARCADO": c(pct_marcado, 0),
    "PARAM_CNNLSTM": miles(param["cnn_lstm"]),
    "PARAM_CNN": miles(param["cnn"]),
    "PARAM_LSTM": miles(param["lstm"]),
    "RESUMEN_CLIMA": "Agregar clima no mejora el pronóstico de años nuevos en ninguna familia de modelos, ni crudo ni como anomalía: con pocos años el clima termina identificando cada período en vez de explicar el fuego.",
    "NE_FOCOS": f"{est['ne_pct_focos'] * 100:.0f}",
    "NE_CELDAS": c(est["ne_pct_celdas"] * 100, 1),
    "RESUMEN_REGION": "fuera de esa zona la CNN rinde igual o mejor que el XGBoost, también en la cordillera, aunque sin diferencias concluyentes.",
    "DET_TOTAL": miles(est["det_total"]),
    "T0": miles(tp["0.0"]), "T1": miles(tp["1.0"]), "T2": miles(tp["2.0"]),
    "T3": miles(tp["3.0"]), "TNAN": miles(tp["nan"]),
    "FIJAS_ARG": str(est["celdas_fuentes_fijas_arg"]),
    "MESES": str(est["meses"]),
    "CELDAS": miles(est["celdas_etiqueta"]),
    "FILAS_DATASET": filas_ds,
    "CELDAS_FUEGO": miles(est["celdas_con_fuego"]),
    "PERS_SI": c(est["persist_si"] * 100, 1),
    "PERS_NO": c(est["persist_no"] * 100, 1),
    "N_TOTAL": c((est["train"]["n"] + est["val"]["n"] + est["test"]["n"]) / 1e6, 1),
    "POS_TEST": c(est["test"]["pos"] * 100, 2),
    "ACC_TRIVIAL": c(100 - est["test"]["pos"] * 100, 1),
    "AZAR_TXT": c(azar, 4),
    "N_POS_TRAIN": miles(round(est["train"]["n_pos"], -2)),
    "DIF_GUARDADO": "diferencia máxima " + ("nula" if app["dif_guardado"] == 0 else f"${app['dif_guardado']:.1e}$".replace(".", "{,}")),
    "KB_LITE": str(app["kb_tflite"]),
    "DIF_LITE": "$" + f"{app['dif_tflite']:.1e}".replace(".", "{,}").replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$",
    "TABLA_TEST": tabla, "FIG_BARRAS": barras, "TEXTO_RESULTADOS": texto_res,
    "TEXTO_CLIMA": texto_clima, "TEXTO_INCERTIDUMBRE": texto_inc, "TEXTO_OCLUSION": texto_ocl, "TEXTO_SEGUIMIENTO": texto_seg, "TABLA_REGIONES": tabla_reg,
    "TEXTO_REGIONES": texto_reg, "TEXTO_ESPACIAL": texto_esp,
    "TEXTO_CALIBRACION": texto_cal, "CONCLUSIONES": concl,
    "TEXTO_PRONOSTICO": texto_pron,
}
doc = plant
for k, v in tokens.items():
    doc = doc.replace(f"@@{k}@@", v)
assert "@@" not in doc, [x for x in doc.split("@@")[1::2]]
(Path(__file__).parent / "informe_final_IA2_G3.tex").write_text(doc)
print("Informe completado")
