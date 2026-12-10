"""Modo demo: la app con focos simulados (sin clave de FIRMS).

Correr desde la raíz:  streamlit run app/demo_focos.py
"""
import os, runpy, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import alertas
os.environ["FIRMS_MAP_KEY"] = "demo"
alertas.focos_recientes = lambda clave, dias=1: pd.DataFrame({
    "latitude": [-40.85, -40.6, -42.95, -45.9, -50.0],
    "longitude": [-62.95, -63.2, -71.3, -67.6, -70.0],
    "acq_date": ["2026-12-02"] * 5, "acq_time": [1530, 1532, 412, 1710, 1711],
    "frp": [12.3, 5.0, 30.1, 8.2, 3.1], "confidence": ["h", "n", "h", "n", "l"]})
runpy.run_path(str(Path(__file__).parent / "app.py"), run_name="__main__")
