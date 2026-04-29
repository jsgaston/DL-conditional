@echo off
:: DL Trader - Setup VPS Windows
title DL Trader - Setup VPS

echo.
echo  ============================================================
echo   DL Trader - Configuracion VPS Windows
echo  ============================================================
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python no encontrado. Instala Python 3.9+ y anadelo al PATH.
    pause
    exit /b 1
)
echo [OK] Python encontrado.

set SCRIPT_DIR=%~dp0
set TRAINER=%SCRIPT_DIR%dl_trader_trainer.py
set LOG_DIR=%APPDATA%\MetaQuotes\Terminal\Common\Files

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

echo [INFO] Instalando dependencias Python...

pip install --upgrade pip --quiet
pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
echo [OK] PyTorch (CPU) instalado.
pip install onnx onnxruntime pandas numpy scikit-learn yfinance schedule --quiet
echo [OK] onnx, pandas, sklearn, yfinance, schedule instalados.
pip install MetaTrader5 --quiet
echo [OK] MetaTrader5 API instalado.

echo.
echo [TEST] Verificando importaciones...
python -c "import torch,onnx,onnxruntime,pandas,sklearn,yfinance,schedule; print('  Todas las dependencias OK')"

echo.
echo [INFO] Creando tareas en Task Scheduler...

set TASK_NAME=DL_Trader_Trainer
schtasks /delete /tn "%TASK_NAME%" /f >nul 2>&1
schtasks /create /tn "%TASK_NAME%" /tr "python \"%TRAINER%\" --once" /sc DAILY /st 03:00 /f >nul 2>&1
echo [OK] Tarea %TASK_NAME% creada (diaria a las 03:00).

set RUN_BAT=%SCRIPT_DIR%run_trainer.bat
(
echo @echo off
echo title DL Trader Trainer
echo cd /d "%SCRIPT_DIR%"
echo python dl_trader_trainer.py
echo pause
) > "%RUN_BAT%"
echo [OK] Script manual: %RUN_BAT%

echo.
echo  ============================================================
echo   INSTALACION COMPLETADA
echo  ============================================================
echo.
echo  Pasos siguientes:
echo.
echo  1. Edita dl_trader_trainer.py:
echo       CFG["SYMBOL"]    = tu simbolo (EURUSD, XAUUSD...)
echo       CFG["TIMEFRAME"] = temporalidad (H1, H4...)
echo       CFG["MT5_FILES"] = ruta a Common\Files de MT5
echo.
echo  2. Primer entrenamiento:
echo       python dl_trader_trainer.py --once
echo.
echo  3. En MT5 MetaEditor:
echo       - Copia DL_Trader_EA_v1.mq5 a MQL5\Experts\
echo       - Compila el EA
echo       - Los modelos se guardan en Common\Files automaticamente
echo.
echo  4. Logs: %LOG_DIR%\dl_trainer_v1.log
echo.
pause
