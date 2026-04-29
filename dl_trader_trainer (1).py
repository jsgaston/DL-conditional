#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════╗
║  DL Trader Trainer v1.0                                          ║
║  Trainer automático para VPS Windows con MT5 + PyTorch + ONNX   ║
║                                                                  ║
║  Features (secuencia, 8):                                        ║
║    Close, Return, RSI, MACD, MACD_Signal, ATR, BB_pct, StochK   ║
║                                                                  ║
║  Features (condición, 4):                                        ║
║    ATR, BB_width, RSI, EMA_dist                                  ║
║                                                                  ║
║  Uso:                                                            ║
║    python dl_trader_trainer.py                  → bucle N horas  ║
║    python dl_trader_trainer.py --once           → entrenar 1 vez ║
║    python dl_trader_trainer.py --test           → validar ONNX   ║
║    python dl_trader_trainer.py --cutoff 2024-01-01              ║
║      → entrena SOLO con datos hasta esa fecha                    ║
║      → guarda modelo en Common\Files                             ║
║      → úsalo en MT5 Strategy Tester desde esa fecha hasta hoy   ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, sys, time, logging, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
import onnx
import onnxruntime as ort
from datetime import datetime, timedelta

# ─── Dependencia opcional: schedule ──────────────────────────────────────────
try:
    import schedule
    SCHEDULE_OK = True
except ImportError:
    SCHEDULE_OK = False

# ─── Dependencia opcional: MetaTrader5 ───────────────────────────────────────
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

try:
    import yfinance as yf
    YF_AVAILABLE = True
except ImportError:
    YF_AVAILABLE = False

# ════════════════════════════════════════════════════════════════════
#   CONFIGURACIÓN  –  ajusta estos valores para tu VPS
# ════════════════════════════════════════════════════════════════════
CFG = {
    # ── Símbolo y temporalidad ──────────────────────────────────────
    "SYMBOL"        : "EURUSD",    # Símbolo MT5 ("XAUUSD", "GBPUSD", ...)
    "TIMEFRAME"     : "H1",        # "M15","M30","H1","H4","D1"
    "BARS"          : 8000,        # Número de velas a descargar

    # ── Arquitectura LSTM (debe coincidir con el EA) ─────────────────
    "SEQ_LEN"       : 30,          # Ventana temporal (barras)
    "INPUT_FEATS"   : 8,           # Nº features de secuencia
    "COND_FEATS"    : 4,           # Nº features de condición
    "HIDDEN_DIM"    : 128,         # Unidades LSTM
    "NUM_LAYERS"    : 2,           # Capas LSTM
    "DROPOUT"       : 0.2,

    # ── Entrenamiento ────────────────────────────────────────────────
    "BATCH_SIZE"    : 32,
    "EPOCHS"        : 120,
    "LR"            : 0.001,
    "WEIGHT_DECAY"  : 1e-5,
    "SPLIT_RATIO"   : 0.80,        # 80% train, 20% val
    "EARLY_STOP"    : 20,          # Paciencia (épocas sin mejora)

    # ── Paths VPS ────────────────────────────────────────────────────
    # Carpeta Common\Files de MT5 (accesible desde el EA con FILE_COMMON)
    "MT5_FILES"     : r"C:\Users\Administrator\AppData\Roaming\MetaQuotes\Terminal\Common\Files",
    "MODEL_NAME"    : "dl_model_v1.onnx",
    "SCALER_NAME"   : "dl_scaler_v1.txt",
    "STATUS_NAME"   : "dl_status_v1.txt",
    "LOG_NAME"      : "dl_trainer_v1.log",

    # ── Scheduler ────────────────────────────────────────────────────
    "RETRAIN_HOURS" : 24,          # Reentrenar cada N horas

    # ── yfinance fallback (símbolo alternativo) ──────────────────────
    "YF_SYMBOL"     : "EURUSD=X",  # Si MT5 no disponible
}

# Asegurar que la carpeta existe
os.makedirs(CFG["MT5_FILES"], exist_ok=True)

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_FILE = os.path.join(CFG["MT5_FILES"], CFG["LOG_NAME"])
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("DLTrader")


# ════════════════════════════════════════════════════════════════════
#   INDICADORES TÉCNICOS
# ════════════════════════════════════════════════════════════════════

def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-10)
    return (100 - 100 / (1 + rs)) / 100.0   # normalizado 0-1

def calc_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_f = series.ewm(span=fast,   adjust=False).mean()
    ema_s = series.ewm(span=slow,   adjust=False).mean()
    macd  = ema_f - ema_s
    sig   = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig

def calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def calc_bollinger(series: pd.Series, period: int = 20, num_std: float = 2.0):
    sma   = series.rolling(period).mean()
    std   = series.rolling(period).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    bb_pct   = (series - lower) / (upper - lower + 1e-10)   # posición [0,1]
    bb_width = (upper - lower) / (sma + 1e-10)              # amplitud relativa
    return bb_pct, bb_width

def calc_stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                    k_period: int = 14, d_period: int = 3):
    low_min  = low.rolling(k_period).min()
    high_max = high.rolling(k_period).max()
    k = 100 * (close - low_min) / (high_max - low_min + 1e-10)
    d = k.rolling(d_period).mean()
    return k / 100.0, d / 100.0   # normalizado 0-1

def build_features(df: pd.DataFrame):
    """
    Construye las matrices de features a partir de OHLCV.

    Retorna:
        seq_df  : DataFrame (n, 8)  – features de secuencia
        cond_df : DataFrame (n, 4)  – features de condición
    """
    df = df.copy()

    # ── Features de secuencia ────────────────────────────────────────
    df["return"]     = df["Close"].pct_change()
    df["rsi"]        = calc_rsi(df["Close"], 14)
    df["macd"], df["macd_sig"] = calc_macd(df["Close"])
    df["atr"]        = calc_atr(df["High"], df["Low"], df["Close"], 14)
    df["bb_pct"], df["bb_width"] = calc_bollinger(df["Close"], 20, 2.0)
    df["stoch_k"], _ = calc_stochastic(df["High"], df["Low"], df["Close"], 14, 3)
    df["ema20"]      = df["Close"].ewm(span=20, adjust=False).mean()
    df["ema_dist"]   = (df["Close"] - df["ema20"]) / (df["ema20"] + 1e-10)

    df.dropna(inplace=True)

    # Orden fijo – debe coincidir EXACTAMENTE con el EA
    seq_cols  = ["Close", "return", "rsi", "macd", "macd_sig",
                 "atr", "bb_pct", "stoch_k"]          # 8 features
    cond_cols = ["atr", "bb_width", "rsi", "ema_dist"] # 4 features

    log.info(f"Features calculadas: {len(df)} filas válidas "
             f"(seq={seq_cols}, cond={cond_cols})")
    return df[seq_cols], df[cond_cols]


# ════════════════════════════════════════════════════════════════════
#   DESCARGA DE DATOS
# ════════════════════════════════════════════════════════════════════

_TF_MT5 = {
    "M1":  1,  "M5":  5,  "M15": 15, "M30": 30,
    "H1":  16385, "H4": 16388, "D1": 16408
}
_TF_YF = {
    "M1":"1m","M5":"5m","M15":"15m","M30":"30m",
    "H1":"1h","H4":"4h","D1":"1d"
}

def _rename_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    rename = {c: c.capitalize() for c in df.columns}
    return df.rename(columns=rename)

def download_mt5(symbol: str, timeframe: str, bars: int,
                 date_to: datetime = None) -> pd.DataFrame:
    """
    date_to=None  -> ultimas `bars` velas desde hoy.
    date_to=fecha -> desde (date_to - 5 anos) hasta date_to usando copy_rates_range.
    """
    if not MT5_AVAILABLE:
        raise RuntimeError("MetaTrader5 no instalado")
    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() fallo: {mt5.last_error()}")
    try:
        tf_const = getattr(mt5, f"TIMEFRAME_{timeframe}", None)
        if tf_const is None:
            raise ValueError(f"Timeframe no soportado: {timeframe}")

        if date_to is not None:
            date_from = date_to - timedelta(days=5 * 365)
            rates = mt5.copy_rates_range(symbol, tf_const, date_from, date_to)
            log.info(f"MT5 range: {date_from.date()} -> {date_to.date()}")
        else:
            rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, bars)

        if rates is None or len(rates) == 0:
            raise RuntimeError(f"copy_rates devolvio vacio: {mt5.last_error()}")

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df.set_index("time", inplace=True)
        df.rename(columns={
            "open":"Open","high":"High","low":"Low",
            "close":"Close","tick_volume":"Volume"
        }, inplace=True)
        log.info(f"MT5: {len(df)} velas de {symbol} {timeframe} "
                 f"({df.index[0].date()} -> {df.index[-1].date()})")
        return df[["Open","High","Low","Close","Volume"]]
    finally:
        mt5.shutdown()

def download_yfinance(symbol: str, timeframe: str, bars: int,
                      date_to: datetime = None) -> pd.DataFrame:
    if not YF_AVAILABLE:
        raise RuntimeError("yfinance no instalado")
    interval = _TF_YF.get(timeframe, "1h")
    # Si hay cutoff, pedir desde 5 anos antes; si no, usar bars normales
    if date_to is not None:
        start = (date_to - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
        end   = date_to.strftime("%Y-%m-%d")
    else:
        mult_hours = {"1m":1/60,"5m":1/12,"15m":1/4,"30m":0.5,
                      "1h":1,"4h":4,"1d":24}
        hours     = bars * mult_hours.get(interval, 1)
        days_back = max(int(hours / 6.5) + 30, 90)
        start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        end   = None
    yf_sym = CFG["YF_SYMBOL"]
    df = yf.download(yf_sym, start=start, end=end, interval=interval, progress=False)
    df = _rename_cols(df)
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    if date_to is None:
        df = df.tail(bars)
    log.info(f"yfinance: {len(df)} velas de {yf_sym} ({interval}) "
             f"({df.index[0].date()} -> {df.index[-1].date()})")
    return df

def get_data(cutoff: str = None) -> pd.DataFrame:
    """
    Si cutoff='YYYY-MM-DD':
      - descarga datos desde 5 anos ANTES del cutoff hasta el cutoff
      - el modelo nunca ve datos del periodo de backtest
    Si cutoff=None: descarga las ultimas CFG['BARS'] velas.
    """
    sym  = CFG["SYMBOL"]
    tf   = CFG["TIMEFRAME"]
    bars = CFG["BARS"]

    # Convertir cutoff a datetime para pasarlo a las funciones de descarga
    date_to = datetime.strptime(cutoff, "%Y-%m-%d") if cutoff else None

    df = None
    if MT5_AVAILABLE:
        try:
            df = download_mt5(sym, tf, bars, date_to=date_to)
        except Exception as e:
            log.warning(f"MT5 fallo ({e}) -> usando yfinance")

    if df is None:
        if YF_AVAILABLE:
            df = download_yfinance(sym, tf, bars, date_to=date_to)
        else:
            raise RuntimeError("No hay fuente de datos disponible.")

    if cutoff:
        # Recorte de seguridad: garantizar que no hay nada >= cutoff
        df = df[df.index < pd.Timestamp(cutoff)]
        log.info(f"Datos listos para backtest: {len(df)} filas "
                 f"({df.index[0].date()} -> {df.index[-1].date()})")
        if len(df) < CFG["SEQ_LEN"] + 200:
            raise ValueError(
                f"Solo {len(df)} filas antes del cutoff {cutoff}. "
                f"El simbolo tiene suficiente historia en MT5?"
            )

    return df


# ════════════════════════════════════════════════════════════════════
#   DATASET
# ════════════════════════════════════════════════════════════════════

class TradingDataset(Dataset):
    def __init__(self, seq: np.ndarray, cond: np.ndarray, seq_len: int):
        self.seq  = torch.tensor(seq,  dtype=torch.float32)
        self.cond = torch.tensor(cond, dtype=torch.float32)
        self.L    = seq_len

    def __len__(self):
        return len(self.seq) - self.L

    def __getitem__(self, idx):
        x    = self.seq[idx: idx + self.L]      # (L, 8)
        y    = self.seq[idx + self.L, 0]         # Close scaled (target)
        cond = self.cond[idx + self.L]            # (4,)
        return x, y, cond


# ════════════════════════════════════════════════════════════════════
#   MODELO
# ════════════════════════════════════════════════════════════════════

class ConditionalLSTM(nn.Module):
    """
    LSTM con rama de condicionamiento:
        - Rama principal: LSTM sobre la secuencia de features
        - Rama condición: FC sobre features de contexto actual
        - Fusión: concatenar + LayerNorm + FC de salida
    """
    def __init__(self, input_dim, hidden_dim, num_layers, cond_dim, dropout=0.2):
        super().__init__()
        self.lstm     = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=dropout if num_layers>1 else 0)
        self.cond_fc  = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm     = nn.LayerNorm(hidden_dim * 2)
        self.head     = nn.Linear(hidden_dim * 2, 1)
        self.hd       = hidden_dim
        self.nl       = num_layers

    def forward(self, x, cond, h0, c0):
        lstm_out, _ = self.lstm(x, (h0, c0))
        last        = lstm_out[:, -1, :]                  # (B, H)
        cond_out    = self.cond_fc(cond)                  # (B, H)
        combined    = torch.cat([last, cond_out], dim=1)  # (B, 2H)
        combined    = self.norm(combined)
        return self.head(combined)                        # (B, 1)


# ════════════════════════════════════════════════════════════════════
#   SCALER → ARCHIVO DE TEXTO LEGIBLE POR EL EA
# ════════════════════════════════════════════════════════════════════

def save_scalers(seq_sc: MinMaxScaler, cond_sc: MinMaxScaler):
    """
    Guarda los parámetros de normalización en un archivo de texto
    que el EA puede leer fácilmente (formato clave TAB valores CSV).
    """
    path = os.path.join(CFG["MT5_FILES"], CFG["SCALER_NAME"])
    tmp  = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("# DL Trader Scaler v1 – generado por dl_trader_trainer.py\n")
        f.write(f"# Generado: {datetime.now()}\n")
        f.write(f"# Símbolo: {CFG['SYMBOL']}  TF: {CFG['TIMEFRAME']}\n")
        f.write("# Orden seq: Close,Return,RSI,MACD,MACDSig,ATR,BB_pct,StochK\n")
        f.write("# Orden cond: ATR,BB_width,RSI,EMA_dist\n")
        f.write("SEQ_MIN\t" + "\t".join(f"{v:.10f}" for v in seq_sc.data_min_) + "\n")
        f.write("SEQ_MAX\t" + "\t".join(f"{v:.10f}" for v in seq_sc.data_max_) + "\n")
        f.write("COND_MIN\t" + "\t".join(f"{v:.10f}" for v in cond_sc.data_min_) + "\n")
        f.write("COND_MAX\t" + "\t".join(f"{v:.10f}" for v in cond_sc.data_max_) + "\n")
    os.replace(tmp, path)
    log.info(f"Scalers guardados → {path}")


# ════════════════════════════════════════════════════════════════════
#   ENTRENAMIENTO PRINCIPAL
# ════════════════════════════════════════════════════════════════════

def train(cutoff: str = None):
    log.info("=" * 65)
    log.info(f"  INICIO DE ENTRENAMIENTO  {datetime.now()}")
    if cutoff:
        log.info(f"  MODO BACKTEST – datos hasta: {cutoff}")
        log.info(f"  Usa el Strategy Tester de MT5 desde {cutoff} hasta hoy")
    log.info("=" * 65)

    # Marcar estado como "entrenando"
    _write_status("TRAINING", 0.0, "Descargando datos...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── 1. Datos ──────────────────────────────────────────────────────
    df = get_data(cutoff=cutoff)
    seq_df, cond_df = build_features(df)

    n = len(seq_df)
    if n < CFG["SEQ_LEN"] + 200:
        msg = f"Datos insuficientes: {n} filas (mínimo {CFG['SEQ_LEN']+200})"
        log.error(msg)
        _write_status("ERROR", 0.0, msg)
        return

    # ── 2. Normalización ──────────────────────────────────────────────
    seq_sc  = MinMaxScaler(feature_range=(0, 1))
    cond_sc = MinMaxScaler(feature_range=(0, 1))
    seq_sc.fit(seq_df.values)
    cond_sc.fit(cond_df.values)

    seq_scaled  = seq_sc.transform(seq_df.values)
    cond_scaled = cond_sc.transform(cond_df.values)

    save_scalers(seq_sc, cond_sc)

    # ── 3. Datasets ───────────────────────────────────────────────────
    split = int(n * CFG["SPLIT_RATIO"])
    L     = CFG["SEQ_LEN"]

    train_ds = TradingDataset(seq_scaled[:split],  cond_scaled[:split],  L)
    val_ds   = TradingDataset(seq_scaled[split:],  cond_scaled[split:],  L)

    train_dl = DataLoader(train_ds, batch_size=CFG["BATCH_SIZE"],
                          shuffle=True,  drop_last=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=CFG["BATCH_SIZE"],
                          shuffle=False, drop_last=False, num_workers=0)

    log.info(f"Train: {len(train_ds)} muestras  |  Val: {len(val_ds)} muestras")

    # ── 4. Modelo, optimizer, scheduler ──────────────────────────────
    H = CFG["HIDDEN_DIM"]
    NL = CFG["NUM_LAYERS"]
    model = ConditionalLSTM(
        input_dim=CFG["INPUT_FEATS"],
        hidden_dim=H,
        num_layers=NL,
        cond_dim=CFG["COND_FEATS"],
        dropout=CFG["DROPOUT"]
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=CFG["LR"],
                                  weight_decay=CFG["WEIGHT_DECAY"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG["EPOCHS"])

    # ── 5. Bucle de entrenamiento ─────────────────────────────────────
    best_val   = float("inf")
    best_state = None
    patience   = 0
    EPOCHS     = CFG["EPOCHS"]

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        tr_loss = 0.0
        for xb, yb, cb in train_dl:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            h0 = torch.zeros(NL, xb.size(0), H, device=device)
            c0 = torch.zeros(NL, xb.size(0), H, device=device)
            optimizer.zero_grad()
            pred = model(xb, cb, h0, c0).squeeze(-1)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
        sched.step()

        # Validation cada 5 épocas
        if epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            vl = 0.0
            with torch.no_grad():
                for xb, yb, cb in val_dl:
                    xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
                    h0 = torch.zeros(NL, xb.size(0), H, device=device)
                    c0 = torch.zeros(NL, xb.size(0), H, device=device)
                    pred = model(xb, cb, h0, c0).squeeze(-1)
                    vl += criterion(pred, yb).item()
            vl /= max(len(val_dl), 1)
            tr_avg = tr_loss / max(len(train_dl), 1)
            log.info(f"Epoch {epoch:>4}/{EPOCHS} | "
                     f"Train: {tr_avg:.6f} | Val: {vl:.6f} | "
                     f"LR: {sched.get_last_lr()[0]:.6f}")

            if vl < best_val:
                best_val   = vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience   = 0
            else:
                patience += 5
                if patience >= CFG["EARLY_STOP"]:
                    log.info(f"Early stopping en epoch {epoch}")
                    break

    # ── 6. Cargar mejores pesos ───────────────────────────────────────
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    # ── 7. Exportar ONNX ──────────────────────────────────────────────
    onnx_path = os.path.join(CFG["MT5_FILES"], CFG["MODEL_NAME"])
    tmp_path  = onnx_path + ".tmp"

    dummy_x    = torch.zeros(1, L,  CFG["INPUT_FEATS"])
    dummy_cond = torch.zeros(1,      CFG["COND_FEATS"])
    dummy_h0   = torch.zeros(NL, 1, H)
    dummy_c0   = torch.zeros(NL, 1, H)

    torch.onnx.export(
        model.cpu(),
        (dummy_x, dummy_cond, dummy_h0, dummy_c0),
        tmp_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input_x", "input_cond", "h0", "c0"],
        output_names=["output"],
        dynamic_axes={
            "input_x":   {0: "batch"},
            "input_cond":{0: "batch"},
            "h0":        {1: "batch"},
            "c0":        {1: "batch"},
            "output":    {0: "batch"}
        }
    )

    # Verificar ONNX
    m = onnx.load(tmp_path)
    onnx.checker.check_model(m)

    # Test rápido con OnnxRuntime
    sess = ort.InferenceSession(tmp_path)
    tx   = np.zeros((1, L, CFG["INPUT_FEATS"]), dtype=np.float32)
    tc   = np.zeros((1, CFG["COND_FEATS"]),     dtype=np.float32)
    th0  = np.zeros((NL, 1, H),                  dtype=np.float32)
    tc0  = np.zeros((NL, 1, H),                  dtype=np.float32)
    out  = sess.run(None, {"input_x": tx, "input_cond": tc, "h0": th0, "c0": tc0})
    log.info(f"Test ONNX OK → salida shape: {out[0].shape}, val: {out[0][0,0]:.6f}")

    # Reemplazar modelo atómicamente
    os.replace(tmp_path, onnx_path)
    log.info(f"Modelo ONNX guardado → {onnx_path}")

    # ── 8. Métricas finales ───────────────────────────────────────────
    _eval_metrics(model, val_dl, seq_sc, device, H, NL, CFG["INPUT_FEATS"])

    # ── 9. Estado final ───────────────────────────────────────────────
    _write_status("READY", best_val,
                  f"Entrenado {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log.info(f"  Entrenamiento completado. Val MSE: {best_val:.6f}")
    log.info("=" * 65)


def _eval_metrics(model, val_dl, seq_sc, device, H, NL, input_feats):
    """Calcula MAE, RMSE, R² y hit-rate en el set de validación."""
    model.eval()
    preds, actuals = [], []
    with torch.no_grad():
        for xb, yb, cb in val_dl:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            h0 = torch.zeros(NL, xb.size(0), H, device=device)
            c0 = torch.zeros(NL, xb.size(0), H, device=device)
            p  = model(xb, cb, h0, c0).squeeze(-1).cpu().numpy()
            preds.extend(p);  actuals.extend(yb.cpu().numpy())

    preds   = np.array(preds)
    actuals = np.array(actuals)

    # Desnormalizar Close (columna 0)
    def inv(arr):
        mn, mx = seq_sc.data_min_[0], seq_sc.data_max_[0]
        return arr * (mx - mn) + mn

    p_real = inv(preds);  a_real = inv(actuals)
    mae    = mean_absolute_error(a_real, p_real)
    rmse   = np.sqrt(((p_real - a_real)**2).mean())
    r2     = r2_score(a_real, p_real)
    hr     = np.mean(np.sign(np.diff(a_real)) == np.sign(np.diff(p_real))) * 100

    log.info(f"  Métricas val → MAE={mae:.5f}  RMSE={rmse:.5f}  "
             f"R²={r2*100:.2f}%  Hit-rate={hr:.1f}%")


def _write_status(state: str, val_loss: float, msg: str):
    path = os.path.join(CFG["MT5_FILES"], CFG["STATUS_NAME"])
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"STATE={state}\n")
        f.write(f"VAL_LOSS={val_loss:.8f}\n")
        f.write(f"MSG={msg}\n")
        f.write(f"TS={datetime.now().isoformat()}\n")


# ════════════════════════════════════════════════════════════════════
#   VALIDACIÓN STANDALONE (--test)
# ════════════════════════════════════════════════════════════════════

def test_onnx():
    path = os.path.join(CFG["MT5_FILES"], CFG["MODEL_NAME"])
    if not os.path.exists(path):
        log.error(f"No existe el modelo en {path}")
        return
    m = onnx.load(path)
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(path)
    L, NI, NC, H, NL = (CFG["SEQ_LEN"], CFG["INPUT_FEATS"],
                         CFG["COND_FEATS"], CFG["HIDDEN_DIM"], CFG["NUM_LAYERS"])
    tx  = np.random.randn(1, L, NI).astype(np.float32)
    tc  = np.random.randn(1, NC).astype(np.float32)
    th0 = np.zeros((NL,1,H), dtype=np.float32)
    tc0 = np.zeros((NL,1,H), dtype=np.float32)
    out = sess.run(None, {"input_x":tx,"input_cond":tc,"h0":th0,"c0":tc0})
    log.info(f"Test ONNX OK → salida: {out[0]}")
    log.info(f"Entradas del modelo: {[i.name for i in sess.get_inputs()]}")
    log.info(f"Salidas del modelo:  {[o.name for o in sess.get_outputs()]}")


# ════════════════════════════════════════════════════════════════════
#   SCHEDULER AUTOMÁTICO
# ════════════════════════════════════════════════════════════════════

def run_scheduler():
    if not SCHEDULE_OK:
        log.warning("'schedule' no instalado. Instálalo: pip install schedule")
        log.info("Ejecutando entrenamiento único y saliendo.")
        train()
        return

    h = CFG["RETRAIN_HOURS"]
    log.info(f"Scheduler activo → reentrenando cada {h} hora(s)")
    train()  # Primer entrenamiento inmediato
    schedule.every(h).hours.do(train)
    while True:
        schedule.run_pending()
        time.sleep(60)


# ════════════════════════════════════════════════════════════════════
#   PUNTO DE ENTRADA
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DL Trader Trainer")
    parser.add_argument("--cutoff", type=str, default=None,
                        help="Entrenar solo con datos hasta YYYY-MM-DD (para backtest)")
    parser.add_argument("--once",   action="store_true",
                        help="Entrenar una vez y salir")
    parser.add_argument("--test",   action="store_true",
                        help="Verificar modelo ONNX existente")
    args = parser.parse_args()

    if args.test:
        test_onnx()
    elif args.cutoff:
        try:
            datetime.strptime(args.cutoff, "%Y-%m-%d")
        except ValueError:
            print(f"Error: fecha incorrecta '{args.cutoff}'. Usa YYYY-MM-DD")
            sys.exit(1)
        train(cutoff=args.cutoff)
        log.info("")
        log.info("  Modelo listo. Configura el Strategy Tester de MT5:")
        log.info(f"    Fecha desde: {args.cutoff}")
        log.info(f"    Fecha hasta: hoy")
        log.info(f"    Archivos en: Common\\Files\\")
    elif args.once:
        train()
    else:
        run_scheduler()
