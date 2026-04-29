#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════╗
║  DL Trader - Backtest Trainer v1.0                                   ║
║                                                                      ║
║  Genera modelos ONNX entrenados hasta una fecha de corte,            ║
║  listos para usar en el Strategy Tester de MT5.                      ║
║                                                                      ║
║  MODOS:                                                              ║
║                                                                      ║
║  1. Cutoff simple (un modelo, un backtest):                          ║
║       python dl_trader_backtest_trainer.py --cutoff 2024-01-01      ║
║       → Entrena con datos hasta 2024-01-01                           ║
║       → Guarda modelo+scalers listos para el tester de MT5           ║
║                                                                      ║
║  2. Walk-forward (múltiples ventanas, análisis de robustez):         ║
║       python dl_trader_backtest_trainer.py --walk-forward            ║
║         --wf-start 2022-01-01  --wf-end 2025-01-01                  ║
║         --train-months 12  --test-months 3                           ║
║       → Entrena/valida en ventanas deslizantes                       ║
║       → Genera reporte CSV con métricas por ventana                  ║
║                                                                      ║
║  3. Test de archivos existentes:                                     ║
║       python dl_trader_backtest_trainer.py --test                    ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os, sys, argparse, logging, json, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
import onnx
import onnxruntime as ort
from datetime import datetime, date
from dateutil.relativedelta import relativedelta
from pathlib import Path

# ─── Dependencias opcionales ────────────────────────────────────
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

# ════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN  (igual que el trainer principal)
# ════════════════════════════════════════════════════════════════
CFG = {
    "SYMBOL"        : "EURUSD",
    "TIMEFRAME"     : "H1",
    "BARS"          : 20000,           # más datos para cubrir ventanas históricas

    "SEQ_LEN"       : 30,
    "INPUT_FEATS"   : 8,
    "COND_FEATS"    : 4,
    "HIDDEN_DIM"    : 128,
    "NUM_LAYERS"    : 2,
    "DROPOUT"       : 0.2,

    "BATCH_SIZE"    : 32,
    "EPOCHS"        : 120,
    "LR"            : 0.001,
    "WEIGHT_DECAY"  : 1e-5,
    "SPLIT_RATIO"   : 0.85,
    "EARLY_STOP"    : 20,

    # ── Paths ────────────────────────────────────────────────────
    # Common\Files de MT5 → el EA lo leerá desde aquí en el tester
    "MT5_FILES"     : r"C:\Users\Administrator\AppData\Roaming\MetaQuotes\Terminal\Common\Files",

    # Carpeta local donde se guardan los modelos de cada ventana WF
    "WF_OUTPUT_DIR" : "./wf_models",

    "MODEL_NAME"    : "dl_model_v1.onnx",
    "SCALER_NAME"   : "dl_scaler_v1.txt",
    "LOG_NAME"      : "dl_backtest_trainer.log",

    "YF_SYMBOL"     : "EURUSD=X",
}

os.makedirs(CFG["MT5_FILES"],    exist_ok=True)
os.makedirs(CFG["WF_OUTPUT_DIR"], exist_ok=True)

# ─── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(CFG["MT5_FILES"], CFG["LOG_NAME"]),
                            encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("BT_Trainer")


# ════════════════════════════════════════════════════════════════
#  DESCARGA DE DATOS (igual que trainer principal)
# ════════════════════════════════════════════════════════════════

_TF_YF = {"M15":"15m","M30":"30m","H1":"1h","H4":"4h","D1":"1d"}

def download_all_data() -> pd.DataFrame:
    """Descarga el máximo de datos históricos disponibles."""
    sym = CFG["SYMBOL"]
    tf  = CFG["TIMEFRAME"]
    bars = CFG["BARS"]

    if MT5_AVAILABLE:
        try:
            return _from_mt5(sym, tf, bars)
        except Exception as e:
            log.warning(f"MT5 falló ({e}) → usando yfinance")

    if YF_AVAILABLE:
        return _from_yfinance(sym, tf, bars)

    raise RuntimeError("No hay fuente de datos. Instala MetaTrader5 o yfinance.")

def _from_mt5(symbol, timeframe, bars) -> pd.DataFrame:
    if not mt5.initialize():
        raise RuntimeError(f"mt5.initialize() error: {mt5.last_error()}")
    try:
        tf_const = getattr(mt5, f"TIMEFRAME_{timeframe}", None)
        if tf_const is None:
            raise ValueError(f"Timeframe no soportado: {timeframe}")
        rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, bars)
        if rates is None:
            raise RuntimeError(f"copy_rates error: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df.set_index("time", inplace=True)
        df.rename(columns={"open":"Open","high":"High","low":"Low",
                            "close":"Close","tick_volume":"Volume"}, inplace=True)
        log.info(f"MT5: {len(df)} velas | {df.index[0]} → {df.index[-1]}")
        return df[["Open","High","Low","Close","Volume"]]
    finally:
        mt5.shutdown()

def _from_yfinance(symbol, timeframe, bars) -> pd.DataFrame:
    interval = _TF_YF.get(timeframe, "1h")
    mult     = {"15m":1/4,"30m":0.5,"1h":1,"4h":4,"1d":24}
    hours    = bars * mult.get(interval, 1)
    days     = max(int(hours / 6.5) + 60, 365 * 5)   # hasta 5 años
    start    = (datetime.now() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    df = yf.download(CFG["YF_SYMBOL"], start=start, interval=interval,
                     progress=False, auto_adjust=True)
    # yfinance puede devolver MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open","High","Low","Close","Volume"]].dropna().tail(bars)
    log.info(f"yfinance: {len(df)} velas | {df.index[0]} → {df.index[-1]}")
    return df


# ════════════════════════════════════════════════════════════════
#  FEATURES (idéntico al trainer principal)
# ════════════════════════════════════════════════════════════════

def _rsi(s, p=14):
    d = s.diff(); g = d.clip(lower=0).rolling(p).mean()
    l = (-d.clip(upper=0)).rolling(p).mean()
    return (100 - 100/(1+g/(l+1e-10)))/100

def _macd(s, f=12, sl=26, sg=9):
    m = s.ewm(span=f,adjust=False).mean() - s.ewm(span=sl,adjust=False).mean()
    return m, m.ewm(span=sg,adjust=False).mean()

def _atr(h, l, c, p=14):
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    return tr.rolling(p).mean()

def _bb(s, p=20, n=2):
    sma = s.rolling(p).mean(); std = s.rolling(p).std()
    up = sma+n*std; lo = sma-n*std
    return (s-lo)/(up-lo+1e-10), (up-lo)/(sma+1e-10)

def _stoch(h, l, c, k=14, d=3):
    lo_min = l.rolling(k).min(); hi_max = h.rolling(k).max()
    K = 100*(c-lo_min)/(hi_max-lo_min+1e-10)
    return K/100, K.rolling(d).mean()/100

def build_features(df: pd.DataFrame):
    df = df.copy()
    df["ret"]        = df["Close"].pct_change()
    df["rsi"]        = _rsi(df["Close"])
    df["macd"], df["macd_sig"] = _macd(df["Close"])
    df["atr"]        = _atr(df["High"], df["Low"], df["Close"])
    df["bb_pct"], df["bb_width"] = _bb(df["Close"])
    df["stoch_k"], _ = _stoch(df["High"], df["Low"], df["Close"])
    df["ema20"]      = df["Close"].ewm(span=20,adjust=False).mean()
    df["ema_dist"]   = (df["Close"]-df["ema20"])/(df["ema20"]+1e-10)
    df.dropna(inplace=True)

    seq_cols  = ["Close","ret","rsi","macd","macd_sig","atr","bb_pct","stoch_k"]
    cond_cols = ["atr","bb_width","rsi","ema_dist"]
    return df[seq_cols], df[cond_cols], df.index


# ════════════════════════════════════════════════════════════════
#  DATASET
# ════════════════════════════════════════════════════════════════

class TradingDataset(Dataset):
    def __init__(self, seq, cond, L):
        self.seq  = torch.tensor(seq,  dtype=torch.float32)
        self.cond = torch.tensor(cond, dtype=torch.float32)
        self.L    = L
    def __len__(self):  return len(self.seq) - self.L
    def __getitem__(self, i):
        return self.seq[i:i+self.L], self.seq[i+self.L,0], self.cond[i+self.L]


# ════════════════════════════════════════════════════════════════
#  MODELO
# ════════════════════════════════════════════════════════════════

class ConditionalLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, cond_dim, dropout=0.2):
        super().__init__()
        self.lstm    = nn.LSTM(input_dim, hidden_dim, num_layers,
                               batch_first=True,
                               dropout=dropout if num_layers>1 else 0)
        self.cond_fc = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm    = nn.LayerNorm(hidden_dim*2)
        self.head    = nn.Linear(hidden_dim*2, 1)
        self.hd      = hidden_dim
        self.nl      = num_layers

    def forward(self, x, cond, h0, c0):
        out, _ = self.lstm(x, (h0, c0))
        comb   = torch.cat([out[:,-1,:], self.cond_fc(cond)], dim=1)
        return self.head(self.norm(comb))


# ════════════════════════════════════════════════════════════════
#  ENTRENAMIENTO CON DATOS HASTA FECHA DE CORTE
# ════════════════════════════════════════════════════════════════

def train_until(
    seq_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    cutoff_date: date,
    out_model_path: str,
    out_scaler_path: str,
    label: str = ""
) -> dict:
    """
    Entrena el modelo SOLO con datos anteriores a cutoff_date.
    Devuelve dict con métricas del conjunto de validación in-sample.
    """
    tag = f"[{label}] " if label else ""

    # ── Filtrar hasta el cutoff ───────────────────────────────────
    mask = idx < pd.Timestamp(cutoff_date)
    seq_train  = seq_df[mask].values
    cond_train = cond_df[mask].values
    n = len(seq_train)

    log.info(f"{tag}Datos hasta {cutoff_date}: {n} filas "
             f"({idx[mask][0].date()} → {idx[mask][-1].date()})")

    if n < CFG["SEQ_LEN"] + 200:
        log.error(f"{tag}Datos insuficientes para este corte ({n} filas).")
        return {}

    L  = CFG["SEQ_LEN"]
    H  = CFG["HIDDEN_DIM"]
    NL = CFG["NUM_LAYERS"]

    # ── Normalización ─────────────────────────────────────────────
    seq_sc  = MinMaxScaler()
    cond_sc = MinMaxScaler()
    seq_sc.fit(seq_train);   cond_sc.fit(cond_train)
    seq_scaled  = seq_sc.transform(seq_train)
    cond_scaled = cond_sc.transform(cond_train)

    # ── Datasets ──────────────────────────────────────────────────
    split = int(n * CFG["SPLIT_RATIO"])
    tr_ds = TradingDataset(seq_scaled[:split],  cond_scaled[:split],  L)
    va_ds = TradingDataset(seq_scaled[split:],  cond_scaled[split:],  L)
    tr_dl = DataLoader(tr_ds, CFG["BATCH_SIZE"], shuffle=True,  drop_last=True,  num_workers=0)
    va_dl = DataLoader(va_ds, CFG["BATCH_SIZE"], shuffle=False, drop_last=False, num_workers=0)
    log.info(f"{tag}Train: {len(tr_ds)}  |  Val: {len(va_ds)}")

    # ── Modelo ────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = ConditionalLSTM(CFG["INPUT_FEATS"], H, NL, CFG["COND_FEATS"],
                              CFG["DROPOUT"]).to(device)
    optim  = torch.optim.AdamW(model.parameters(), CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"])
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(optim, CFG["EPOCHS"])
    crit   = nn.MSELoss()

    best_val   = float("inf")
    best_state = None
    patience   = 0

    for epoch in range(1, CFG["EPOCHS"]+1):
        model.train()
        for xb, yb, cb in tr_dl:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            h0 = torch.zeros(NL, xb.size(0), H, device=device)
            c0 = torch.zeros(NL, xb.size(0), H, device=device)
            optim.zero_grad()
            loss = crit(model(xb,cb,h0,c0).squeeze(-1), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        sched.step()

        if epoch % 5 == 0 or epoch == CFG["EPOCHS"]:
            model.eval(); vl = 0.0
            with torch.no_grad():
                for xb, yb, cb in va_dl:
                    xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
                    h0 = torch.zeros(NL, xb.size(0), H, device=device)
                    c0 = torch.zeros(NL, xb.size(0), H, device=device)
                    vl += crit(model(xb,cb,h0,c0).squeeze(-1), yb).item()
            vl /= max(len(va_dl),1)
            if epoch % 20 == 0:
                log.info(f"{tag}Epoch {epoch:>4}/{CFG['EPOCHS']} | Val: {vl:.6f}")

            if vl < best_val:
                best_val   = vl
                best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
                patience   = 0
            else:
                patience += 5
                if patience >= CFG["EARLY_STOP"]:
                    log.info(f"{tag}Early stop en epoch {epoch}")
                    break

    if best_state: model.load_state_dict(best_state)
    model.eval()

    # ── Métricas en validación ────────────────────────────────────
    metrics = _calc_metrics(model, va_dl, seq_sc, device, H, NL)
    log.info(f"{tag}Val → MAE={metrics['mae']:.5f}  RMSE={metrics['rmse']:.5f}  "
             f"R²={metrics['r2']*100:.2f}%  HitRate={metrics['hitrate']:.1f}%")

    # ── Exportar ONNX ─────────────────────────────────────────────
    tmp = out_model_path + ".tmp"
    dx  = torch.zeros(1, L, CFG["INPUT_FEATS"])
    dc  = torch.zeros(1, CFG["COND_FEATS"])
    dh  = torch.zeros(NL, 1, H)
    torch.onnx.export(
        model.cpu(), (dx, dc, dh, dh), tmp,
        export_params=True, opset_version=12,
        do_constant_folding=True,
        input_names=["input_x","input_cond","h0","c0"],
        output_names=["output"],
        dynamic_axes={"input_x":{0:"b"},"input_cond":{0:"b"},
                      "h0":{1:"b"},"c0":{1:"b"},"output":{0:"b"}}
    )
    onnx.checker.check_model(onnx.load(tmp))
    os.replace(tmp, out_model_path)
    log.info(f"{tag}ONNX → {out_model_path}")

    # ── Guardar scalers ───────────────────────────────────────────
    _save_scalers(seq_sc, cond_sc, out_scaler_path, cutoff_date)
    log.info(f"{tag}Scalers → {out_scaler_path}")

    metrics["cutoff"]       = str(cutoff_date)
    metrics["train_rows"]   = n
    metrics["best_val_mse"] = best_val
    return metrics


def _calc_metrics(model, va_dl, seq_sc, device, H, NL):
    preds, acts = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb, cb in va_dl:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            h0 = torch.zeros(NL, xb.size(0), H, device=device)
            c0 = torch.zeros(NL, xb.size(0), H, device=device)
            preds.extend(model(xb,cb,h0,c0).squeeze(-1).cpu().numpy())
            acts.extend(yb.cpu().numpy())
    p, a = np.array(preds), np.array(acts)
    mn, mx = seq_sc.data_min_[0], seq_sc.data_max_[0]
    inv = lambda x: x*(mx-mn)+mn
    pr, ar = inv(p), inv(a)
    hr = np.mean(np.sign(np.diff(ar)) == np.sign(np.diff(pr)))*100 if len(ar)>1 else 0
    return {"mae": mean_absolute_error(ar,pr),
            "rmse": np.sqrt(((pr-ar)**2).mean()),
            "r2":  r2_score(ar,pr),
            "hitrate": hr}


def _save_scalers(seq_sc, cond_sc, path, cutoff):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"# DL Trader Scaler – cutoff: {cutoff}\n")
        f.write(f"# Generado: {datetime.now()}\n")
        f.write("# Orden seq: Close,Return,RSI,MACD,MACDSig,ATR,BB_pct,StochK\n")
        f.write("# Orden cond: ATR,BB_width,RSI,EMA_dist\n")
        f.write("SEQ_MIN\t"  + "\t".join(f"{v:.10f}" for v in seq_sc.data_min_) + "\n")
        f.write("SEQ_MAX\t"  + "\t".join(f"{v:.10f}" for v in seq_sc.data_max_) + "\n")
        f.write("COND_MIN\t" + "\t".join(f"{v:.10f}" for v in cond_sc.data_min_) + "\n")
        f.write("COND_MAX\t" + "\t".join(f"{v:.10f}" for v in cond_sc.data_max_) + "\n")
    os.replace(tmp, path)


# ════════════════════════════════════════════════════════════════
#  MODO 1: CUTOFF SIMPLE
# ════════════════════════════════════════════════════════════════

def run_cutoff(cutoff_date: date):
    """
    Entrena un único modelo hasta cutoff_date y lo despliega en
    Common\\Files listo para el Strategy Tester de MT5.
    """
    log.info("=" * 65)
    log.info(f"  MODO CUTOFF  –  entrenando hasta {cutoff_date}")
    log.info("=" * 65)

    df = download_all_data()
    seq_df, cond_df, idx = build_features(df)

    model_path  = os.path.join(CFG["MT5_FILES"], CFG["MODEL_NAME"])
    scaler_path = os.path.join(CFG["MT5_FILES"], CFG["SCALER_NAME"])

    metrics = train_until(seq_df, cond_df, idx, cutoff_date,
                          model_path, scaler_path, label=str(cutoff_date))

    if metrics:
        log.info("")
        log.info("  ¡Modelo listo en Common\\Files!")
        log.info("  Ahora abre MT5 → Strategy Tester y configura:")
        log.info(f"    Fecha de inicio: {cutoff_date}")
        log.info(f"    Fecha de fin:    {date.today()}")
        log.info("")
        # Guardar resumen
        summary_path = os.path.join(CFG["MT5_FILES"], "backtest_summary.json")
        with open(summary_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        log.info(f"  Resumen guardado → {summary_path}")
    return metrics


# ════════════════════════════════════════════════════════════════
#  MODO 2: WALK-FORWARD
# ════════════════════════════════════════════════════════════════

def run_walk_forward(
    wf_start: date,
    wf_end: date,
    train_months: int,
    test_months: int
):
    """
    Análisis walk-forward:
    ┌──────────────────┬───────────┐
    │  Train (in-sample)│ Test (OOS)│  → ventana 1
    │         Train     │    OOS    │  → ventana 2
    │              Train│     OOS   │  → ventana 3
    └──────────────────┴───────────┘

    Para cada ventana:
      - Entrena modelo con datos hasta cutoff
      - Calcula métricas en el período OOS con el modelo Python
        (NO el Strategy Tester, eso es tu trabajo en MT5)
      - Guarda el modelo de la ventana más reciente en Common\\Files
    """
    log.info("=" * 65)
    log.info(f"  MODO WALK-FORWARD")
    log.info(f"  WF período: {wf_start} → {wf_end}")
    log.info(f"  Ventana train: {train_months} meses | OOS: {test_months} meses")
    log.info("=" * 65)

    # ── Descargar todos los datos una vez ─────────────────────────
    df = download_all_data()
    seq_df, cond_df, idx = build_features(df)

    # ── Verificar rango disponible ────────────────────────────────
    data_start = idx[0].date()
    data_end   = idx[-1].date()
    min_required = wf_start - relativedelta(months=train_months)
    if data_start > min_required:
        log.error(f"Datos insuficientes: datos desde {data_start}, "
                  f"necesitamos datos desde {min_required}")
        return []

    # ── Generar ventanas ─────────────────────────────────────────
    windows = []
    cursor  = wf_start
    while cursor + relativedelta(months=test_months) <= wf_end:
        train_end = cursor
        test_end  = min(cursor + relativedelta(months=test_months), wf_end)
        windows.append({
            "train_end" : train_end,
            "test_start": train_end,
            "test_end"  : test_end,
        })
        cursor = cursor + relativedelta(months=test_months)

    log.info(f"  {len(windows)} ventanas generadas")
    for i, w in enumerate(windows):
        log.info(f"    [{i+1}] Train hasta {w['train_end']} | "
                 f"OOS {w['test_start']} → {w['test_end']}")

    # ── Entrenar y evaluar cada ventana ───────────────────────────
    results = []
    wf_dir  = Path(CFG["WF_OUTPUT_DIR"])

    for i, w in enumerate(windows):
        label        = f"WF-{i+1:02d}"
        cutoff       = w["train_end"]
        test_start   = w["test_start"]
        test_end     = w["test_end"]

        log.info("")
        log.info(f"  ── Ventana {label}: train hasta {cutoff} | OOS {test_start}→{test_end}")

        # Paths de esta ventana
        model_path  = str(wf_dir / f"dl_model_{label}_{cutoff}.onnx")
        scaler_path = str(wf_dir / f"dl_scaler_{label}_{cutoff}.txt")

        # Entrenar
        m = train_until(seq_df, cond_df, idx, cutoff,
                        model_path, scaler_path, label=label)
        if not m:
            continue

        # ── Evaluar en OOS con Python (sin MT5) ──────────────────
        oos_metrics = _eval_oos_python(
            seq_df, cond_df, idx,
            train_cutoff=cutoff,
            test_start=test_start,
            test_end=test_end,
            model_path=model_path,
            scaler_path=scaler_path
        )

        row = {
            "ventana"       : label,
            "train_end"     : str(cutoff),
            "test_start"    : str(test_start),
            "test_end"      : str(test_end),
            "train_rows"    : m.get("train_rows", 0),
            "val_mse"       : m.get("best_val_mse", np.nan),
            "val_mae"       : m.get("mae", np.nan),
            "val_rmse"      : m.get("rmse", np.nan),
            "val_r2"        : m.get("r2", np.nan),
            "val_hitrate"   : m.get("hitrate", np.nan),
            **{f"oos_{k}": v for k,v in oos_metrics.items()},
            "model_path"    : model_path,
            "scaler_path"   : scaler_path,
        }
        results.append(row)

        log.info(f"  {label} OOS → "
                 f"MAE={oos_metrics.get('mae',0):.5f}  "
                 f"RMSE={oos_metrics.get('rmse',0):.5f}  "
                 f"HitRate={oos_metrics.get('hitrate',0):.1f}%")

    # ── Guardar reporte CSV ───────────────────────────────────────
    if results:
        df_res = pd.DataFrame(results)
        report_path = str(wf_dir / "wf_report.csv")
        df_res.to_csv(report_path, index=False, float_format="%.6f")
        log.info("")
        log.info(f"  Reporte walk-forward → {report_path}")
        _print_wf_summary(df_res)

        # Copiar el último modelo a Common\Files para el Strategy Tester
        last = results[-1]
        dst_model  = os.path.join(CFG["MT5_FILES"], CFG["MODEL_NAME"])
        dst_scaler = os.path.join(CFG["MT5_FILES"], CFG["SCALER_NAME"])
        shutil.copy2(last["model_path"],  dst_model)
        shutil.copy2(last["scaler_path"], dst_scaler)
        log.info(f"  Último modelo (ventana {last['ventana']}) copiado a Common\\Files")
        log.info(f"  Usa la Strategy Tester desde {last['test_start']} hasta {wf_end}")

    return results


def _eval_oos_python(seq_df, cond_df, idx, train_cutoff, test_start, test_end,
                     model_path, scaler_path):
    """
    Evalúa el modelo ONNX en el período OOS directamente con Python.
    Es una aproximación: el backtest real en MT5 incluye slippage, spread, etc.
    """
    try:
        # ── Cargar scalers ────────────────────────────────────────
        seq_min = []; seq_max = []; cond_min = []; cond_max = []
        with open(scaler_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"): continue
                parts = line.strip().split("\t")
                if len(parts) < 2: continue
                key = parts[0]; vals = [float(v) for v in parts[1:]]
                if key=="SEQ_MIN":   seq_min  = vals
                elif key=="SEQ_MAX": seq_max  = vals
                elif key=="COND_MIN":cond_min = vals
                elif key=="COND_MAX":cond_max = vals

        def sc_seq(feat, raw):
            mn, mx = seq_min[feat], seq_max[feat]
            return (raw-mn)/(mx-mn+1e-15)
        def sc_cond(feat, raw):
            mn, mx = cond_min[feat], cond_max[feat]
            return (raw-mn)/(mx-mn+1e-15)
        def inv_close(val):
            return val*(seq_max[0]-seq_min[0])+seq_min[0]

        # ── OOS data ─────────────────────────────────────────────
        oos_mask = (idx >= pd.Timestamp(test_start)) & (idx < pd.Timestamp(test_end))
        seq_oos  = seq_df[oos_mask].values
        cond_oos = cond_df[oos_mask].values

        if len(seq_oos) < CFG["SEQ_LEN"] + 5:
            return {"oos_rows": 0}

        # Necesitamos SEQ_LEN barras de historia (del período train)
        train_mask   = idx < pd.Timestamp(train_cutoff)
        seq_train_raw= seq_df[train_mask].values
        cond_train_raw= cond_df[train_mask].values

        # Escalar
        seq_train_sc = np.array([[sc_seq(j, seq_train_raw[i,j])
                                   for j in range(CFG["INPUT_FEATS"])]
                                  for i in range(len(seq_train_raw))])
        seq_oos_sc   = np.array([[sc_seq(j, seq_oos[i,j])
                                   for j in range(CFG["INPUT_FEATS"])]
                                  for i in range(len(seq_oos))])
        cond_oos_sc  = np.array([[sc_cond(j, cond_oos[i,j])
                                   for j in range(CFG["COND_FEATS"])]
                                  for i in range(len(cond_oos))])

        # Secuencia completa = últimas N barras de train + oos
        full_seq  = np.vstack([seq_train_sc[-CFG["SEQ_LEN"]:], seq_oos_sc])
        L = CFG["SEQ_LEN"]

        # ── Cargar ONNX ───────────────────────────────────────────
        sess = ort.InferenceSession(model_path)
        NL, H = CFG["NUM_LAYERS"], CFG["HIDDEN_DIM"]
        h0 = np.zeros((NL,1,H), dtype=np.float32)
        c0 = np.zeros((NL,1,H), dtype=np.float32)

        preds = []; actuals = []
        for k in range(len(seq_oos_sc)):
            x_in = full_seq[k: k+L].astype(np.float32)[np.newaxis]
            c_in = cond_oos_sc[k].astype(np.float32)[np.newaxis]
            out  = sess.run(None, {"input_x":x_in,"input_cond":c_in,"h0":h0,"c0":c0})
            preds.append(inv_close(out[0][0,0]))
            actuals.append(inv_close(seq_oos_sc[k, 0]))

        p, a = np.array(preds), np.array(actuals)
        hr   = np.mean(np.sign(np.diff(a)) == np.sign(np.diff(p)))*100 if len(a)>1 else 0
        return {
            "oos_rows" : len(a),
            "mae"      : mean_absolute_error(a, p),
            "rmse"     : np.sqrt(((p-a)**2).mean()),
            "r2"       : r2_score(a, p),
            "hitrate"  : hr
        }
    except Exception as e:
        log.warning(f"OOS eval error: {e}")
        return {"oos_rows": 0}


def _print_wf_summary(df: pd.DataFrame):
    log.info("")
    log.info("  ┌─────────────────────────────────────────────────────────────┐")
    log.info("  │  RESUMEN WALK-FORWARD                                       │")
    log.info("  ├──────────┬──────────┬──────────┬──────────┬────────────────┤")
    log.info("  │ Ventana  │ Val MAE  │ OOS MAE  │ OOS RMSE │ OOS HitRate    │")
    log.info("  ├──────────┼──────────┼──────────┼──────────┼────────────────┤")
    for _, r in df.iterrows():
        log.info(f"  │ {r['ventana']:<8} │ {r.get('val_mae',0):8.5f} │"
                 f" {r.get('oos_mae',0):8.5f} │ {r.get('oos_rmse',0):8.5f} │"
                 f" {r.get('oos_hitrate',0):>10.1f}%     │")
    log.info("  ├──────────┼──────────┼──────────┼──────────┼────────────────┤")
    log.info(f"  │ MEDIA    │ {df['val_mae'].mean():8.5f} │"
             f" {df.get('oos_mae',pd.Series([0])).mean():8.5f} │"
             f" {df.get('oos_rmse',pd.Series([0])).mean():8.5f} │"
             f" {df.get('oos_hitrate',pd.Series([0])).mean():>10.1f}%     │")
    log.info("  └──────────┴──────────┴──────────┴──────────┴────────────────┘")
    log.info("")


# ════════════════════════════════════════════════════════════════
#  MODO 3: TEST ONNX EXISTENTE
# ════════════════════════════════════════════════════════════════

def run_test():
    path = os.path.join(CFG["MT5_FILES"], CFG["MODEL_NAME"])
    if not os.path.exists(path):
        log.error(f"No existe: {path}")
        return
    m = onnx.load(path)
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(path)
    L, NI, NC, H, NL = (CFG["SEQ_LEN"], CFG["INPUT_FEATS"],
                         CFG["COND_FEATS"], CFG["HIDDEN_DIM"], CFG["NUM_LAYERS"])
    tx  = np.random.randn(1,L,NI).astype(np.float32)
    tc  = np.random.randn(1,NC).astype(np.float32)
    th0 = np.zeros((NL,1,H), dtype=np.float32)
    out = sess.run(None, {"input_x":tx,"input_cond":tc,"h0":th0,"c0":th0})
    log.info(f"Test OK → salida: {out[0]} | Modelo: {path}")
    log.info(f"Inputs: {[i.name for i in sess.get_inputs()]}")


# ════════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA
# ════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="DL Trader Backtest Trainer")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cutoff", type=str, metavar="YYYY-MM-DD",
                      help="Entrenar hasta esta fecha (modo simple)")
    mode.add_argument("--walk-forward", action="store_true",
                      help="Análisis walk-forward completo")
    mode.add_argument("--test", action="store_true",
                      help="Verificar modelo ONNX existente")

    # Walk-forward options
    p.add_argument("--wf-start",      type=str, default="2022-01-01")
    p.add_argument("--wf-end",        type=str, default=str(date.today()))
    p.add_argument("--train-months",  type=int, default=12,
                   help="Meses de entrenamiento por ventana")
    p.add_argument("--test-months",   type=int, default=3,
                   help="Meses OOS por ventana")

    # Overrides de CFG
    p.add_argument("--symbol",     type=str, help="Override CFG['SYMBOL']")
    p.add_argument("--timeframe",  type=str, help="Override CFG['TIMEFRAME']")
    p.add_argument("--epochs",     type=int, help="Override CFG['EPOCHS']")
    p.add_argument("--out-dir",    type=str, help="Override CFG['MT5_FILES']")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Aplicar overrides
    if args.symbol:    CFG["SYMBOL"]    = args.symbol
    if args.timeframe: CFG["TIMEFRAME"] = args.timeframe
    if args.epochs:    CFG["EPOCHS"]    = args.epochs
    if args.out_dir:   CFG["MT5_FILES"] = args.out_dir; os.makedirs(args.out_dir, exist_ok=True)

    try:
        from dateutil.relativedelta import relativedelta
    except ImportError:
        log.error("Instala python-dateutil:  pip install python-dateutil")
        sys.exit(1)

    if args.test:
        run_test()

    elif args.cutoff:
        cutoff = datetime.strptime(args.cutoff, "%Y-%m-%d").date()
        run_cutoff(cutoff)

    elif args.walk_forward:
        wf_start = datetime.strptime(args.wf_start, "%Y-%m-%d").date()
        wf_end   = datetime.strptime(args.wf_end,   "%Y-%m-%d").date()
        run_walk_forward(wf_start, wf_end, args.train_months, args.test_months)
