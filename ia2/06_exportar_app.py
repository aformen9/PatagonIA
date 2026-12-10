"""PatagonIA · IA 2 — Paso 6: exportar el modelo y el mapa de riesgo para la app.

1. Carga el modelo elegido (.keras) y verifica que, sobre test, reproduce
   exactamente las predicciones guardadas por 04_redes.py.
2. Pronostica el mes siguiente al último mes con datos (enero de 2024) para
   todas las celdas argentinas y lo guarda en app/modelo/riesgo_actual.npz.
3. Exporta el modelo a TensorFlow Lite (más liviano para servir) y verifica que
   da las mismas probabilidades que Keras.
4. Copia las métricas de test a app/modelo/metricas.json.

Uso:  python 06_exportar_app.py cnn_lstm_solo_fuego_s42
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent))
import patagonia as P  # noqa: E402

S = Path("salida")
DESTINO = Path("app/modelo")
TASA_NEG = 0.08
HISTORIA, LADO = 6, 15


def _cargar_redes():
    """Importa 04_redes.py (el nombre empieza con un número)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("redes", "04_redes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def corregir(p: np.ndarray) -> np.ndarray:
    """Misma corrección por submuestreo de negativos que en 04_redes.py."""
    return TASA_NEG * p / (TASA_NEG * p + 1 - p)


def main(corrida: str) -> None:
    """Exporta la corrida pedida."""
    modo = "anom" if "_anom" in corrida else ("_clima" in corrida)
    cubo = P.cargar_cubo(S, con_clima=modo)
    rec = P.Recortador(cubo, HISTORIA, LADO, clim=P.climatologia(cubo))
    # Las capas Lambda no se pueden reconstruir desde el archivo solo: se arma
    # la misma arquitectura con el código de 04_redes.py y se cargan los pesos.
    redes = _cargar_redes()
    nombre = corrida.split("_solo_fuego")[0].split("_anom")[0].split("_clima")[0]
    modelo = redes.construir(nombre, rec.canales)
    modelo.load_weights(S / f"modelo_{corrida}.keras")

    # 1. Reproducibilidad: el modelo guardado da lo mismo que en el notebook.
    idx_t = P.indices(cubo, P.ANIOS_TEST, HISTORIA)
    muestra = idx_t[:: max(len(idx_t) // 4000, 1)]
    x, mes = rec(muestra)
    p_ahora = corregir(modelo.predict([x, mes], verbose=0).ravel())
    guardado = np.load(S / f"pred_{corrida}.npz")["test"][
        :: max(len(idx_t) // 4000, 1)]
    dif = float(np.abs(p_ahora - guardado).max())
    print(f"Diferencia máxima con las predicciones guardadas: {dif:.2e}")
    assert dif < 1e-4, "El modelo guardado no reproduce los resultados"

    # 2. Pronóstico del mes siguiente al último dato (todas las celdas).
    t_fin = len(cubo.meses) - 1
    filas, cols = np.nonzero(cubo.etiqueta)
    idx = np.column_stack([np.full(len(filas), t_fin), filas, cols])
    ultimo = cubo.meses[t_fin]
    anio, m = int(ultimo[:4]), int(ultimo[5:])
    anio_o, mes_o = (anio + 1, 1) if m == 12 else (anio, m + 1)
    probs = []
    for i in range(0, len(idx), 2048):
        xb, mb = rec(idx[i:i + 2048], mes_objetivo=mes_o)
        probs.append(modelo.predict([xb, mb], verbose=0).ravel())
    prob = np.full(cubo.etiqueta.shape, np.nan, dtype=np.float32)
    prob[filas, cols] = corregir(np.concatenate(probs))

    res = json.loads((S / f"res_{corrida}.json").read_text())
    umbral = res["test"]["umbral"]
    DESTINO.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DESTINO / "riesgo_actual.npz", prob=prob,
                        etiqueta=cubo.etiqueta, umbral=np.float32(umbral),
                        mes=np.array(f"{anio_o}-{mes_o:02d}"))
    print(f"Riesgo para {anio_o}-{mes_o:02d}: media {np.nanmean(prob):.3%}, "
          f"celdas sobre el umbral ({umbral:.3f}): "
          f"{int((prob >= umbral).sum()):,}")

    # 3. TensorFlow Lite y verificación.
    # Con la LSTM desenrollada no hacen falta operaciones de TensorFlow
    # (Flex): el modelo corre con el intérprete de TFLite común.
    para_lite = redes.construir(nombre, rec.canales, desenrollar=True)
    para_lite.set_weights(modelo.get_weights())
    conv = tf.lite.TFLiteConverter.from_keras_model(para_lite)
    tflite = conv.convert()
    (DESTINO / "modelo.tflite").write_bytes(tflite)
    interp = tf.lite.Interpreter(model_content=tflite)
    entradas = interp.get_input_details()
    xb, mb = rec(muestra[:64])
    p_keras = modelo.predict([xb, mb], verbose=0).ravel()
    p_lite = []
    for k in range(len(xb)):
        valores = [mb[k:k + 1] if len(d["shape"]) == 2 else xb[k:k + 1]
                   for d in entradas]
        for d, v in zip(entradas, valores):
            interp.resize_tensor_input(d["index"], v.shape)
        interp.allocate_tensors()
        for d, v in zip(entradas, valores):
            interp.set_tensor(d["index"], v)
        interp.invoke()
        p_lite.append(interp.get_tensor(
            interp.get_output_details()[0]["index"]).ravel()[0])
    dif_lite = float(np.abs(np.array(p_lite) - p_keras).max())
    print(f"TFLite: {len(tflite) / 1024:.0f} KB, diferencia máxima con Keras: "
          f"{dif_lite:.2e}")
    assert dif_lite < 1e-4, "TFLite no reproduce a Keras"

    modelo.save_weights(DESTINO / "modelo.weights.h5")
    shutil.copy("04_redes.py", DESTINO / "redes.py")   # arquitectura
    (DESTINO / "metricas.json").write_text(json.dumps(
        {"corrida": corrida, "test": res["test"],
         "parametros": res["parametros"], "canales": rec.canales,
         "arquitectura": nombre, "dif_guardado": dif, "dif_tflite": dif_lite,
         "kb_tflite": round(len(tflite) / 1024), "mes_pronostico":
         f"{anio_o}-{mes_o:02d}"}, indent=2, ensure_ascii=False))
    # Comparación con las otras propuestas, para la pestaña "Sobre el modelo"
    tabla = Path("salida/tabla_test.json")
    if tabla.exists():
        t = json.loads(tabla.read_text())
        claves = ["Persistencia", "Climatología", "XGBoost sin clima",
                  "LSTM sin clima", "CNN + LSTM sin clima", "CNN sin clima"]
        (DESTINO / "comparacion.json").write_text(json.dumps(
            {k: t[k] for k in claves if k in t}, indent=2, ensure_ascii=False))
    print(f"Listo: {DESTINO}")


if __name__ == "__main__":
    main(sys.argv[1])
