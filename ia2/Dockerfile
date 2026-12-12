# PatagonIA · IA 2 — imagen de la app (mapa de riesgo, alertas, seguimiento).
#
# Construir y correr, parado en ia2/:
#   docker build -t patagonia-ia2 .
#   docker run --rm -p 8501:8501 patagonia-ia2
# y abrir http://localhost:8501
#
# La imagen trae solo lo que la app necesita para mostrarse: el código de
# app/, el pronóstico vigente y los pesos (app/modelo), el historial resumido
# (app/datos), el estado de alertas y seguimiento (app/estado) y la máscara de
# tierra. No trae TensorFlow ni los datos crudos: el pronóstico se recalcula
# afuera, en GitHub Actions, y la imagen se reconstruye con el mapa nuevo.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/ia2

# Dependencias primero: si solo cambia el código, Docker reutiliza esta capa.
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY .streamlit/ .streamlit/
COPY app/ app/
COPY salida/mascara_argentina.npz salida/

# Sin privilegios de root dentro del contenedor.
RUN useradd --create-home patagonia && chown -R patagonia /srv/ia2
USER patagonia

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", \
     "--server.address=0.0.0.0", "--server.headless=true"]
