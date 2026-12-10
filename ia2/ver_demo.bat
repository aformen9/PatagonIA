@echo off
cd /d "%~dp0"
echo Instalando lo necesario para la app (la primera vez tarda un poco)...
where py >/dev/null 2>/dev/null && (set PY=py) || (set PY=python)
%PY% -m pip install -q streamlit pydeck pandas numpy scipy altair
echo Abriendo PatagonIA (modo demo, focos simulados). Para cerrarla, cerra esta ventana.
%PY% -m streamlit run app\demo_focos.py
pause
