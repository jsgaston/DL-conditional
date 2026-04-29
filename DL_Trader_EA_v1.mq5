//+------------------------------------------------------------------+
//|  DL_Trader_EA_v1.mq5                                            |
//|  Deep Learning Trader – Conditional LSTM + 8+4 features         |
//|                                                                  |
//|  Features de secuencia (INPUT_FEATS = 8):                       |
//|    [0] Close normalizado                                         |
//|    [1] Return (pct_change)                                       |
//|    [2] RSI(14) / 100                                             |
//|    [3] MACD línea                                                |
//|    [4] MACD señal                                                |
//|    [5] ATR(14)                                                   |
//|    [6] BB %B (posición en Bollinger)                             |
//|    [7] Stoch K / 100                                             |
//|                                                                  |
//|  Features de condición (COND_FEATS = 4):                        |
//|    [0] ATR(14)                                                   |
//|    [1] BB width relativa                                         |
//|    [2] RSI(14) / 100                                             |
//|    [3] Distancia EMA20                                           |
//+------------------------------------------------------------------+
#property copyright "DL Trader v1"
#property link      ""
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

CTrade trade;

//────────────────────────────────────────────────────────────────────
//  Constantes de arquitectura (deben coincidir con Python)
//────────────────────────────────────────────────────────────────────
#define BATCH_SIZE   1
#define SEQ_LEN      30
#define INPUT_FEATS  8
#define COND_FEATS   4
#define HIDDEN_DIM   128
#define NUM_LAYERS   2

//────────────────────────────────────────────────────────────────────
//  Parámetros del EA
//────────────────────────────────────────────────────────────────────
input group "── Modelo ──"
input string  ModelFile       = "dl_model_v1.onnx";  // Fichero ONNX (Common\Files)
input string  ScalerFile      = "dl_scaler_v1.txt";  // Fichero scalers
input string  StatusFile      = "dl_status_v1.txt";  // Fichero de estado del trainer

input group "── Gestión de riesgo ──"
input double  RiskPercent     = 1.0;    // % de riesgo por operación (0 = lote fijo)
input double  FixedLot        = 0.01;   // Lote fijo (si RiskPercent = 0)
input int     SL_ATR_Mult     = 2;      // SL = N × ATR
input int     TP_ATR_Mult     = 4;      // TP = N × ATR
input int     MaxPositions    = 1;      // Posiciones simultáneas máximas
input int     MagicNumber     = 20250101;

input group "── Señal ──"
input double  PredThreshold   = 0.002;  // Delta mínima (escala normalizada) para operar
input bool    ClosePrevOnRev  = true;   // Cerrar posición contraria antes de abrir

input group "── Trailing stop ──"
input bool    UseTrailing     = true;   // Activar trailing stop
input int     Trail_ATR_Mult  = 1;      // Trail = N × ATR
input int     Trail_Step_Pts  = 10;     // Paso mínimo del trailing (puntos)

input group "── Filtros ──"
input bool    SessionFilter   = false;  // Filtrar por horario
input int     SessionStartH   = 8;      // Hora inicio (hora servidor)
input int     SessionEndH     = 20;     // Hora fin (hora servidor)
input int     RSI_OB          = 70;     // RSI sobrecompra (evitar BUY encima)
input int     RSI_OS          = 30;     // RSI sobreventa (evitar SELL debajo)

input group "── Debug ──"
input bool    PrintPrediction = true;   // Imprimir predicción en cada vela

//────────────────────────────────────────────────────────────────────
//  Buffers ONNX (arrays globales)
//────────────────────────────────────────────────────────────────────
float inp_x   [BATCH_SIZE][SEQ_LEN][INPUT_FEATS];
float inp_cond[BATCH_SIZE][COND_FEATS];
float inp_h0  [NUM_LAYERS][BATCH_SIZE][HIDDEN_DIM];
float inp_c0  [NUM_LAYERS][BATCH_SIZE][HIDDEN_DIM];

//────────────────────────────────────────────────────────────────────
//  Scalers (cargados desde archivo)
//────────────────────────────────────────────────────────────────────
double g_seq_min [INPUT_FEATS];
double g_seq_max [INPUT_FEATS];
double g_cond_min[COND_FEATS];
double g_cond_max[COND_FEATS];
bool   g_scaler_ok = false;

//────────────────────────────────────────────────────────────────────
//  Handles de indicadores
//────────────────────────────────────────────────────────────────────
int h_rsi, h_macd, h_atr, h_bands, h_stoch, h_ema;

//────────────────────────────────────────────────────────────────────
//  Handle ONNX
//────────────────────────────────────────────────────────────────────
long g_onnx = INVALID_HANDLE;

//────────────────────────────────────────────────────────────────────
//  Temporización
//────────────────────────────────────────────────────────────────────
datetime g_next_bar = 0;
datetime g_next_day = 0;

//────────────────────────────────────────────────────────────────────
//  Tracking de predicción previa
//────────────────────────────────────────────────────────────────────
float g_prev_pred = 0.0f;
bool  g_first_pred = true;

//+------------------------------------------------------------------+
//| Inicialización                                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(10);
   trade.SetTypeFilling(ORDER_FILLING_FOK);

   //── Crear handles de indicadores ─────────────────────────────────
   h_rsi   = iRSI      (_Symbol, PERIOD_CURRENT, 14, PRICE_CLOSE);
   h_macd  = iMACD     (_Symbol, PERIOD_CURRENT, 12, 26, 9, PRICE_CLOSE);
   h_atr   = iATR      (_Symbol, PERIOD_CURRENT, 14);
   h_bands = iBands    (_Symbol, PERIOD_CURRENT, 20, 0, 2.0, PRICE_CLOSE);
   h_stoch = iStochastic(_Symbol, PERIOD_CURRENT, 14, 3, 3, MODE_SMA, STO_LOWHIGH);
   h_ema   = iMA       (_Symbol, PERIOD_CURRENT, 20, 0, MODE_EMA, PRICE_CLOSE);

   if(h_rsi==INVALID_HANDLE || h_macd==INVALID_HANDLE ||
      h_atr==INVALID_HANDLE || h_bands==INVALID_HANDLE ||
      h_stoch==INVALID_HANDLE || h_ema==INVALID_HANDLE)
   {
      Print("[INIT] Error al crear indicadores: ", GetLastError());
      return INIT_FAILED;
   }

   //── Cargar modelo ONNX ────────────────────────────────────────────
   if(!LoadOnnxModel())
      return INIT_FAILED;

   //── Cargar scalers ────────────────────────────────────────────────
   if(!LoadScalers())
      Print("[INIT] Advertencia: scalers no cargados. El EA esperará.");

   Print("[INIT] DL_Trader_EA_v1 iniciado correctamente en ", _Symbol,
         " | ", EnumToString(ENUM_TIMEFRAMES(_Period)));
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Liberación de recursos                                           |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_onnx != INVALID_HANDLE) { OnnxRelease(g_onnx); g_onnx = INVALID_HANDLE; }
   if(h_rsi   != INVALID_HANDLE) IndicatorRelease(h_rsi);
   if(h_macd  != INVALID_HANDLE) IndicatorRelease(h_macd);
   if(h_atr   != INVALID_HANDLE) IndicatorRelease(h_atr);
   if(h_bands != INVALID_HANDLE) IndicatorRelease(h_bands);
   if(h_stoch != INVALID_HANDLE) IndicatorRelease(h_stoch);
   if(h_ema   != INVALID_HANDLE) IndicatorRelease(h_ema);
}

//+------------------------------------------------------------------+
//| OnTick – lógica principal                                        |
//+------------------------------------------------------------------+
void OnTick()
{
   //── Actualizar scalers y modelo una vez al día ───────────────────
   if(TimeCurrent() >= g_next_day)
   {
      LoadScalers();
      // Intentar recargar modelo si el trainer lo actualizó
      CheckAndReloadModel();
      g_next_day = TimeCurrent()
                   - TimeCurrent() % PeriodSeconds(PERIOD_D1)
                   + PeriodSeconds(PERIOD_D1);
   }

   //── Trailing stop en cada tick ───────────────────────────────────
   if(UseTrailing) ManageTrailingStop();

   //── Solo actuar en nueva vela ────────────────────────────────────
   if(TimeCurrent() < g_next_bar) return;
   g_next_bar = TimeCurrent()
                - TimeCurrent() % PeriodSeconds()
                + PeriodSeconds();

   //── Guardianes básicos ───────────────────────────────────────────
   if(!g_scaler_ok)
   {
      if(!LoadScalers())
      {
         Comment("DL Trader: esperando scalers del trainer...");
         return;
      }
   }

   if(iBars(_Symbol, PERIOD_CURRENT) < SEQ_LEN + 60)
   {
      Comment("DL Trader: precalentando indicadores...");
      return;
   }

   //── Filtro de sesión ─────────────────────────────────────────────
   if(SessionFilter)
   {
      MqlDateTime dt; TimeCurrent(dt);
      if(dt.hour < SessionStartH || dt.hour >= SessionEndH) return;
   }

   //── RSI actual para filtro de sobrecompra/sobreventa ─────────────
   double rsi_buf[1];
   if(CopyBuffer(h_rsi, 0, 0, 1, rsi_buf) < 1) return;
   double rsi_now = rsi_buf[0];

   //── ATR actual ───────────────────────────────────────────────────
   double atr_buf[1];
   if(CopyBuffer(h_atr, 0, 0, 1, atr_buf) < 1) return;
   double atr = atr_buf[0];
   if(atr <= 0) return;

   //── Predicción ONNX ──────────────────────────────────────────────
   float prediction;
   if(!RunOnnx(prediction)) return;

   //── Calcular delta respecto al Close actual normalizado ──────────
   double close0 = iClose(_Symbol, PERIOD_CURRENT, 0);
   float sc_close = ScaleSeq(0, (float)close0);
   float delta    = prediction - sc_close;

   if(PrintPrediction)
      Print("[PRED] Close_sc=", DoubleToString(sc_close,6),
            "  Pred=", DoubleToString(prediction,6),
            "  Delta=", DoubleToString(delta,6),
            "  RSI=", DoubleToString(rsi_now,1));

   //── Lógica de trading ────────────────────────────────────────────
   int pos_buy  = CountPositions(POSITION_TYPE_BUY);
   int pos_sell = CountPositions(POSITION_TYPE_SELL);

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double lot = CalcLot(atr);

   // Señal LONG
   if(delta > PredThreshold && rsi_now < RSI_OB)
   {
      if(ClosePrevOnRev && pos_sell > 0)  CloseAllPositions(POSITION_TYPE_SELL);
      if(pos_buy < MaxPositions)
      {
         double sl = NormalizeDouble(bid - SL_ATR_Mult * atr, _Digits);
         double tp = NormalizeDouble(ask + TP_ATR_Mult * atr, _Digits);
         if(trade.Buy(lot, _Symbol, ask, sl, tp, "DL_BUY"))
            Print("[TRADE] BUY lot=", lot, " SL=", sl, " TP=", tp);
      }
   }
   // Señal SHORT
   else if(delta < -PredThreshold && rsi_now > RSI_OS)
   {
      if(ClosePrevOnRev && pos_buy > 0)   CloseAllPositions(POSITION_TYPE_BUY);
      if(pos_sell < MaxPositions)
      {
         double sl = NormalizeDouble(ask + SL_ATR_Mult * atr, _Digits);
         double tp = NormalizeDouble(bid - TP_ATR_Mult * atr, _Digits);
         if(trade.Sell(lot, _Symbol, bid, sl, tp, "DL_SELL"))
            Print("[TRADE] SELL lot=", lot, " SL=", sl, " TP=", tp);
      }
   }

   Comment("DL Trader | Delta=", DoubleToString(delta,5),
           " | RSI=", DoubleToString(rsi_now,1),
           " | ATR=", DoubleToString(atr,_Digits),
           " | Pos=", IntegerToString(pos_buy+pos_sell));
}

//+------------------------------------------------------------------+
//| Cargar modelo ONNX desde Common\Files                            |
//+------------------------------------------------------------------+
bool LoadOnnxModel()
{
   if(g_onnx != INVALID_HANDLE)
   {
      OnnxRelease(g_onnx);
      g_onnx = INVALID_HANDLE;
   }

   //── Leer el archivo binario ───────────────────────────────────────
   int fh = FileOpen(ModelFile, FILE_READ|FILE_BIN|FILE_COMMON);
   if(fh == INVALID_HANDLE)
   {
      Print("[ONNX] No se puede abrir '", ModelFile, "'. Error: ", GetLastError());
      return false;
   }

   uint   fsize = (uint)FileSize(fh);
   uchar  buf[];
   ArrayResize(buf, fsize);
   FileReadArray(fh, buf, 0, fsize);
   FileClose(fh);

   g_onnx = OnnxCreateFromBuffer(buf, ONNX_DEFAULT);
   if(g_onnx == INVALID_HANDLE)
   {
      Print("[ONNX] OnnxCreateFromBuffer error: ", GetLastError());
      return false;
   }

   //── Definir shapes de entrada/salida ─────────────────────────────
   long shX[]   = {BATCH_SIZE, SEQ_LEN, INPUT_FEATS};
   long shC[]   = {BATCH_SIZE, COND_FEATS};
   long shH[]   = {NUM_LAYERS, BATCH_SIZE, HIDDEN_DIM};
   long shOut[] = {BATCH_SIZE, 1};

   if(!OnnxSetInputShape (g_onnx, 0, shX)  ) { Print("[ONNX] shape input_x error");    OnnxRelease(g_onnx); return false; }
   if(!OnnxSetInputShape (g_onnx, 1, shC)  ) { Print("[ONNX] shape input_cond error"); OnnxRelease(g_onnx); return false; }
   if(!OnnxSetInputShape (g_onnx, 2, shH)  ) { Print("[ONNX] shape h0 error");         OnnxRelease(g_onnx); return false; }
   if(!OnnxSetInputShape (g_onnx, 3, shH)  ) { Print("[ONNX] shape c0 error");         OnnxRelease(g_onnx); return false; }
   if(!OnnxSetOutputShape(g_onnx, 0, shOut)) { Print("[ONNX] shape output error");      OnnxRelease(g_onnx); return false; }

   Print("[ONNX] Modelo cargado desde Common\\Files\\", ModelFile);
   return true;
}

//+------------------------------------------------------------------+
//| Verificar si el trainer actualizó el modelo y recargarlo        |
//+------------------------------------------------------------------+
void CheckAndReloadModel()
{
   int fh = FileOpen(StatusFile, FILE_READ|FILE_TXT|FILE_ANSI|FILE_COMMON);
   if(fh == INVALID_HANDLE) return;

   string line = "";
   string state = "";
   while(!FileIsEnding(fh))
   {
      line = FileReadString(fh);
      if(StringFind(line, "STATE=") == 0)
         state = StringSubstr(line, 6);
   }
   FileClose(fh);

   if(state == "READY")
   {
      Print("[MODEL] Trainer reporta READY → recargando modelo...");
      LoadOnnxModel();
   }
}

//+------------------------------------------------------------------+
//| Cargar parámetros de normalización desde archivo de texto        |
//+------------------------------------------------------------------+
bool LoadScalers()
{
   int fh = FileOpen(ScalerFile, FILE_READ|FILE_TXT|FILE_ANSI|FILE_COMMON);
   if(fh == INVALID_HANDLE)
   {
      Print("[SCALER] No se puede abrir '", ScalerFile, "'. Error: ", GetLastError());
      g_scaler_ok = false;
      return false;
   }

   bool ok_seq = false, ok_cond = false;

   while(!FileIsEnding(fh))
   {
      string line = FileReadString(fh);
      if(StringGetCharacter(line, 0) == '#') continue;  // comentario

      string parts[];
      int n = StringSplit(line, '\t', parts);
      if(n < 2) continue;

      string key = parts[0];

      if(key == "SEQ_MIN" && n >= INPUT_FEATS + 1)
      {
         for(int i = 0; i < INPUT_FEATS; i++)
            g_seq_min[i] = StringToDouble(parts[i+1]);
         ok_seq = true;
      }
      else if(key == "SEQ_MAX" && n >= INPUT_FEATS + 1)
      {
         for(int i = 0; i < INPUT_FEATS; i++)
            g_seq_max[i] = StringToDouble(parts[i+1]);
      }
      else if(key == "COND_MIN" && n >= COND_FEATS + 1)
      {
         for(int i = 0; i < COND_FEATS; i++)
            g_cond_min[i] = StringToDouble(parts[i+1]);
         ok_cond = true;
      }
      else if(key == "COND_MAX" && n >= COND_FEATS + 1)
      {
         for(int i = 0; i < COND_FEATS; i++)
            g_cond_max[i] = StringToDouble(parts[i+1]);
      }
   }
   FileClose(fh);

   g_scaler_ok = (ok_seq && ok_cond);
   if(g_scaler_ok)
      Print("[SCALER] Scalers cargados correctamente.");
   else
      Print("[SCALER] Error: archivo incompleto.");

   return g_scaler_ok;
}

//+------------------------------------------------------------------+
//| Normalizar un valor de la secuencia [0..INPUT_FEATS-1]          |
//+------------------------------------------------------------------+
float ScaleSeq(int feat, float raw)
{
   double mn = g_seq_min[feat];
   double mx = g_seq_max[feat];
   if(mx - mn < 1e-15) return 0.5f;
   return (float)((raw - mn) / (mx - mn));
}

float ScaleCond(int feat, float raw)
{
   double mn = g_cond_min[feat];
   double mx = g_cond_max[feat];
   if(mx - mn < 1e-15) return 0.5f;
   return (float)((raw - mn) / (mx - mn));
}

//+------------------------------------------------------------------+
//| Construir las matrices de input y ejecutar el modelo ONNX        |
//+------------------------------------------------------------------+
bool RunOnnx(float &prediction)
{
   if(g_onnx == INVALID_HANDLE) return false;

   //── Copiar buffers de indicadores ────────────────────────────────
   // Necesitamos SEQ_LEN + 1 barras para calcular el return en barra 0
   double buf_close[], buf_rsi[], buf_macd[], buf_macd_sig[];
   double buf_atr[], buf_bb_upper[], buf_bb_mid[], buf_bb_lower[];
   double buf_stoch[], buf_ema[];

   int need = SEQ_LEN + 1;
   if(CopyClose   (_Symbol, PERIOD_CURRENT, 0, need, buf_close)    < need) return false;
   if(CopyBuffer  (h_rsi,   0, 0, SEQ_LEN, buf_rsi)               < SEQ_LEN) return false;
   if(CopyBuffer  (h_macd,  0, 0, SEQ_LEN, buf_macd)              < SEQ_LEN) return false;
   if(CopyBuffer  (h_macd,  1, 0, SEQ_LEN, buf_macd_sig)          < SEQ_LEN) return false;
   if(CopyBuffer  (h_atr,   0, 0, SEQ_LEN, buf_atr)               < SEQ_LEN) return false;
   if(CopyBuffer  (h_bands, 1, 0, SEQ_LEN, buf_bb_upper)          < SEQ_LEN) return false;
   if(CopyBuffer  (h_bands, 0, 0, SEQ_LEN, buf_bb_mid)            < SEQ_LEN) return false;
   if(CopyBuffer  (h_bands, 2, 0, SEQ_LEN, buf_bb_lower)          < SEQ_LEN) return false;
   if(CopyBuffer  (h_stoch, 0, 0, SEQ_LEN, buf_stoch)             < SEQ_LEN) return false;
   if(CopyBuffer  (h_ema,   0, 0, SEQ_LEN, buf_ema)               < SEQ_LEN) return false;

   //── Rellenar input_x (BATCH=1, SEQ_LEN, INPUT_FEATS) ────────────
   // MT5 devuelve los datos en orden inverso: [0]=bar actual, [1]=anterior...
   // Necesitamos orden cronológico para el LSTM: [0]=más antiguo
   for(int i = 0; i < SEQ_LEN; i++)
   {
      int mt5_i = SEQ_LEN - 1 - i;   // índice MT5 (más antiguo primero para LSTM)

      // [0] Close normalizado
      float close_raw = (float)buf_close[mt5_i];
      inp_x[0][i][0]  = ScaleSeq(0, close_raw);

      // [1] Return (pct_change respecto a la barra anterior)
      float prev_c    = (mt5_i < SEQ_LEN) ? (float)buf_close[mt5_i + 1] : close_raw;
      float ret       = (prev_c > 1e-10f) ? (close_raw - prev_c) / prev_c : 0.0f;
      inp_x[0][i][1]  = ScaleSeq(1, ret);

      // [2] RSI / 100
      inp_x[0][i][2]  = ScaleSeq(2, (float)(buf_rsi[mt5_i] / 100.0));

      // [3] MACD línea
      inp_x[0][i][3]  = ScaleSeq(3, (float)buf_macd[mt5_i]);

      // [4] MACD señal
      inp_x[0][i][4]  = ScaleSeq(4, (float)buf_macd_sig[mt5_i]);

      // [5] ATR
      inp_x[0][i][5]  = ScaleSeq(5, (float)buf_atr[mt5_i]);

      // [6] BB %B = (Close - BBLower) / (BBUpper - BBLower)
      double bb_range = buf_bb_upper[mt5_i] - buf_bb_lower[mt5_i];
      float bb_pct    = (bb_range > 1e-15)
                        ? (float)((buf_close[mt5_i] - buf_bb_lower[mt5_i]) / bb_range)
                        : 0.5f;
      inp_x[0][i][6]  = ScaleSeq(6, bb_pct);

      // [7] Stoch K / 100
      inp_x[0][i][7]  = ScaleSeq(7, (float)(buf_stoch[mt5_i] / 100.0));
   }

   //── Rellenar input_cond (barra actual = índice 0 en MT5) ─────────
   // [0] ATR actual
   inp_cond[0][0] = ScaleCond(0, (float)buf_atr[0]);

   // [1] BB width relativa = (BBUpper - BBLower) / BBMid
   double bb_w = (buf_bb_mid[0] > 1e-15)
                 ? (buf_bb_upper[0] - buf_bb_lower[0]) / buf_bb_mid[0]
                 : 0.0;
   inp_cond[0][1] = ScaleCond(1, (float)bb_w);

   // [2] RSI / 100
   inp_cond[0][2] = ScaleCond(2, (float)(buf_rsi[0] / 100.0));

   // [3] EMA distance = (Close - EMA20) / EMA20
   float ema_dist = (buf_ema[0] > 1e-10)
                    ? (float)((buf_close[0] - buf_ema[0]) / buf_ema[0])
                    : 0.0f;
   inp_cond[0][3] = ScaleCond(3, ema_dist);

   //── Estados ocultos h0, c0 a cero ────────────────────────────────
   ArrayInitialize(inp_h0, 0.0f);
   ArrayInitialize(inp_c0, 0.0f);

   //── Ejecutar modelo ───────────────────────────────────────────────
   float output[1];
   if(!OnnxRun(g_onnx, ONNX_NO_CONVERSION,
               inp_x, inp_cond, inp_h0, inp_c0, output))
   {
      Print("[ONNX] OnnxRun error: ", GetLastError());
      return false;
   }

   prediction = output[0];
   return true;
}

//+------------------------------------------------------------------+
//| Calcular lote según riesgo o lote fijo                           |
//+------------------------------------------------------------------+
double CalcLot(double atr)
{
   if(RiskPercent <= 0.0 || atr <= 0.0)
      return NormalizeLot(FixedLot);

   double equity   = AccountInfoDouble(ACCOUNT_EQUITY);
   double risk_amt = equity * RiskPercent / 100.0;
   double sl_pts   = SL_ATR_Mult * atr / _Point;
   double tick_val = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tick_size= SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   if(tick_val <= 0 || tick_size <= 0 || sl_pts <= 0) return NormalizeLot(FixedLot);

   double lot = risk_amt / (sl_pts * tick_val / tick_size);
   return NormalizeLot(lot);
}

double NormalizeLot(double lot)
{
   double min_lot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double max_lot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double step_lot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(step_lot <= 0) step_lot = 0.01;
   lot = MathFloor(lot / step_lot) * step_lot;
   return MathMax(min_lot, MathMin(max_lot, lot));
}

//+------------------------------------------------------------------+
//| Contar posiciones propias por tipo                               |
//+------------------------------------------------------------------+
int CountPositions(ENUM_POSITION_TYPE type = (ENUM_POSITION_TYPE)-1)
{
   int cnt = 0;
   for(int i = 0; i < PositionsTotal(); i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket)) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol)     continue;
      if(type == (ENUM_POSITION_TYPE)-1 ||
         (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE) == type)
         cnt++;
   }
   return cnt;
}

//+------------------------------------------------------------------+
//| Cerrar todas las posiciones de un tipo                           |
//+------------------------------------------------------------------+
void CloseAllPositions(ENUM_POSITION_TYPE type)
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket)) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol)     continue;
      if((ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE) != type) continue;
      trade.PositionClose(ticket);
   }
}

//+------------------------------------------------------------------+
//| Trailing stop basado en ATR                                      |
//+------------------------------------------------------------------+
void ManageTrailingStop()
{
   double atr_buf[1];
   if(CopyBuffer(h_atr, 0, 0, 1, atr_buf) < 1) return;
   double atr = atr_buf[0];
   if(atr <= 0) return;

   double trail_dist = Trail_ATR_Mult * atr;
   double step_dist  = Trail_Step_Pts * _Point;

   for(int i = 0; i < PositionsTotal(); i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket))  continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol)     continue;

      ENUM_POSITION_TYPE type = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
      double cur_sl  = PositionGetDouble(POSITION_SL);
      double cur_tp  = PositionGetDouble(POSITION_TP);
      double bid     = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double ask     = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

      double new_sl = 0;
      if(type == POSITION_TYPE_BUY)
      {
         new_sl = NormalizeDouble(bid - trail_dist, _Digits);
         if(new_sl > cur_sl + step_dist || cur_sl == 0)
            trade.PositionModify(ticket, new_sl, cur_tp);
      }
      else if(type == POSITION_TYPE_SELL)
      {
         new_sl = NormalizeDouble(ask + trail_dist, _Digits);
         if(new_sl < cur_sl - step_dist || cur_sl == 0)
            trade.PositionModify(ticket, new_sl, cur_tp);
      }
   }
}
//+------------------------------------------------------------------+
