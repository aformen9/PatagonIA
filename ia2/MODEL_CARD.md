# Ficha del modelo · PatagonIA IA 2

| | |
|---|---|
| **Modelo** | CNN de 28.177 parámetros (`cnn_solo_fuego_s42`): la semilla con mejor PR-AUC de validación de la arquitectura con mejor validación media |
| **Versión** | Entrenado en 2026 con datos hasta diciembre de 2021; exportado a TensorFlow Lite (117 KB) |
| **Equipo** | Grupo 3: Juan Cruz Chocobares, Agustín Formenti y Victoria Ortiz · UCA Rosario |
| **Código** | `04_redes.py` (arquitectura), `06_exportar_app.py` (exportación), `app/modelo/` (pesos en uso) |

## Qué hace

Para cada zona de 0,1° (unos 11 km) de la Patagonia argentina, estima la
probabilidad de que el satélite detecte **al menos un foco de calor el mes
siguiente**. La entrada es un recuadro de 15 × 15 zonas centrado en la zona con:
los focos del último mes, tierra o mar, y la climatología de la zona (frecuencia
histórica de foco en ese mes del año, calculada solo con 2012-2021), más el mes
a predecir.

## Uso previsto

- Priorizar zonas para vigilar o prevenir en el mes que viene.
- Clasificar como **alarma** los focos nuevos que caen en zonas de riesgo alto
  (bot de Telegram).
- Docencia: ejemplo completo de pronóstico espacio-temporal con evaluación sin
  fuga y puesta en producción.

## Uso NO previsto

- Reemplazar al Servicio Nacional de Manejo del Fuego o a los sistemas
  oficiales de alerta. Ante un incendio: **911**.
- Decidir dónde **no** hace falta vigilar: el modelo pierde 3 de cada 10 focos
  con el umbral elegido.
- Pronosticar el tamaño, la intensidad o la duración de un incendio.
- Usarlo fuera de la Argentina continental al sur de 38° S, o en la franja de
  flaring de Vaca Muerta, que se excluye.

## Datos

- **Focos:** NASA FIRMS, VIIRS S-NPP 375 m (2012 a octubre de 2026) y NOAA-20
  (desde noviembre de 2026). Solo detecciones de tipo "vegetación"; se excluyen
  volcanes, fuentes fijas y flaring.
- **Partición temporal:** entrenamiento 2012-2021, validación 2022-2023 (umbral,
  frenado y elección del modelo), test enero de 2024 a noviembre de 2026.
- **Desbalance:** 0,53 % de positivos en test.

## Métricas (test, 2024-01 a 2026-11)

| Métrica | CNN de la app | Climatología | XGBoost |
|---|---|---|---|
| PR-AUC (azar = 0,0053) | 0,162 | 0,098 | 0,149 |
| ROC-AUC | 0,894 | 0,753 | 0,882 |
| Recall / precisión con el umbral (1,5 %) | 0,70 / 0,04 | — | 0,69 / 0,05 |
| Focos en el 5 % de zonas de más riesgo (ensamble) | 60 % | 54 % | 54 % |
| Brier skill score (ensamble) | +6,3 % | −3,8 % | +8,3 % recalibrado |

- Contra la climatología gana con certeza (IC 95 % de la diferencia de PR-AUC
  [+0,042; +0,071], *bootstrap* por meses). Contra el XGBoost es un **empate**
  ([−0,008; +0,019]).
- Le gana a la climatología en los 35 meses de test.
- En bloques espaciales no vistos: PR-AUC media 0,150 (XGBoost 0,130).

## Límites conocidos

- **Las etiquetas son detecciones, no incendios:** incluyen quemas agrícolas (el
  noreste concentra el 38 % de los focos) y se pierden focos bajo nubes o humo.
- **Lo que más usa es la historia del lugar.** Sin la climatología, la PR-AUC
  cae a 0,086. Un año con fuego en zonas sin antecedentes va a estar subestimado.
- **El clima no mejoró el pronóstico** con 10 años de entrenamiento: el modelo no
  sabe si este verano es más seco que lo normal.
- **Cambio de satélite** (S-NPP → NOAA-20 en noviembre de 2026): el primer mes dio
  PR-AUC 0,162, dentro de lo normal, pero falta más tiempo para confirmarlo.
- Una sola semilla en producción: otra semilla da PR-AUC entre 0,14 y 0,16.

## Seguimiento

Cada mes `app/actualizar_riesgo.py` compara el pronóstico anterior con los focos
observados y lo agrega a `app/estado/monitoreo.csv`; la app lo muestra en la
página *Seguimiento*. Criterio que proponemos para revisar el modelo: varios meses seguidos por debajo de la
climatología, o PR-AUC mediana de los últimos 6 meses por debajo de 0,10.
