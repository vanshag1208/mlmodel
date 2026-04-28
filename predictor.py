"""
Capital Insights - ML Predictor
"""

import json
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
import requests
import shutil
import re
import io
import sys
from pathlib import Path

XGB_DIR        = Path("ml_models/xgboost")
LSTM_CACHE_DIR = Path("ml_models/lstm_cache")
LSTM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

DRIVE_FOLDER_ID = "15WnWLvP8NqeIabD-dL4FNm62Krhh-HSc"
_drive_index: dict = {}

def _build_drive_index():
    global _drive_index
    if _drive_index:
        return
    
    index_path = Path("ml_models/drive_index.json")
    
    if index_path.exists():
        # Pre-built index load karo
        with open(index_path) as f:
            _drive_index.update(json.load(f))
        print(f"[Drive Index] {len(_drive_index)} files loaded from cache")
    else:
        print("[Drive Index] Run build_drive_index.py first!")


def _download_file(filename: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    if not _drive_index:
        _build_drive_index()
    file_id = _drive_index.get(filename)
    if not file_id:
        return False
    try:
        import gdown
        gdown.download(id=file_id, output=str(dest), quiet=True)
        return dest.exists() and dest.stat().st_size > 0
    except Exception as e:
        print(f"[Download] {filename} failed: {e}")
        return False


def _ensure_lstm_files(symbol_safe: str) -> tuple:
    critical = [f"{symbol_safe}_model.keras", f"{symbol_safe}_scaler.pkl", f"{symbol_safe}_meta.json"]
    optional = [f"{symbol_safe}_last_seq.npy"]
    for fname in critical:
        if not _download_file(fname, LSTM_CACHE_DIR / fname):
            return False, "Model not available for this stock (training pending)"
    for fname in optional:
        _download_file(fname, LSTM_CACHE_DIR / fname)
    return True, ""


_nifty_cache = None

def get_nifty_returns(start_date='2020-12-01'):
    global _nifty_cache
    if _nifty_cache is not None:
        return _nifty_cache
    try:
        df = yf.Ticker('^NSEI').history(start=start_date, auto_adjust=True)
        if df.empty:
            return None
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        _nifty_cache = df['Close'].pct_change().rename('nifty_return')
        return _nifty_cache
    except:
        return None


def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + gain / (loss + 1e-9)))

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast    = series.ewm(span=fast, adjust=False).mean()
    ema_slow    = series.ewm(span=slow, adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line

def engineer_features(df, nifty_returns=None):
    c = df['Close']; h = df['High']; l = df['Low']; v = df['Volume']
    df['pct_change']     = c.pct_change()
    df['pct_change_2d']  = c.pct_change(2)
    df['pct_change_5d']  = c.pct_change(5)
    df['pct_change_10d'] = c.pct_change(10)
    df['hl_ratio']       = h / (l + 1e-9)
    df['oc_ratio']       = df['Open'] / (c + 1e-9)
    for w in [5, 10, 20, 50]:
        df[f'ma{w}']      = c.rolling(w).mean()
        df[f'ma{w}_dist'] = (c - df[f'ma{w}']) / (df[f'ma{w}'] + 1e-9)
    for w in [9, 21]:
        df[f'ema{w}']      = c.ewm(span=w, adjust=False).mean()
        df[f'ema{w}_dist'] = (c - df[f'ema{w}']) / (df[f'ema{w}'] + 1e-9)
    df['ma5_gt_ma20']   = (df['ma5']  > df['ma20']).astype(int)
    df['ma20_gt_ma50']  = (df['ma20'] > df['ma50']).astype(int)
    df['ema9_gt_ema21'] = (df['ema9'] > df['ema21']).astype(int)
    df['rsi14']          = compute_rsi(c, 14)
    df['rsi7']           = compute_rsi(c, 7)
    df['rsi21']          = compute_rsi(c, 21)
    df['rsi_overbought'] = (df['rsi14'] > 70).astype(int)
    df['rsi_oversold']   = (df['rsi14'] < 30).astype(int)
    df['macd'], df['macd_signal'], df['macd_hist'] = compute_macd(c)
    df['macd_gt_signal'] = (df['macd'] > df['macd_signal']).astype(int)
    for w in [10, 20]:
        roll_m             = c.rolling(w).mean()
        roll_s             = c.rolling(w).std()
        df[f'bb{w}_upper'] = roll_m + 2*roll_s
        df[f'bb{w}_lower'] = roll_m - 2*roll_s
        df[f'bb{w}_width'] = (df[f'bb{w}_upper'] - df[f'bb{w}_lower']) / (roll_m + 1e-9)
        df[f'bb{w}_pos']   = (c - df[f'bb{w}_lower']) / (df[f'bb{w}_upper'] - df[f'bb{w}_lower'] + 1e-9)
    df['volatility_5']    = c.rolling(5).std()  / (c.rolling(5).mean()  + 1e-9)
    df['volatility_20']   = c.rolling(20).std() / (c.rolling(20).mean() + 1e-9)
    df['atr']             = (h - l).rolling(14).mean() / (c + 1e-9)
    df['volume_ma10']     = v.rolling(10).mean()
    df['volume_ratio']    = v / (df['volume_ma10'] + 1e-9)
    df['volume_change']   = v.pct_change()
    df['price_vol_trend'] = df['pct_change'] * df['volume_ratio']
    for w in [5, 10, 20]:
        df[f'momentum{w}'] = c - c.shift(w)
        df[f'roc{w}']      = (c - c.shift(w)) / (c.shift(w) + 1e-9) * 100
    low_min  = l.rolling(14).min()
    high_max = h.rolling(14).max()
    df['stoch_k'] = (c - low_min) / (high_max - low_min + 1e-9) * 100
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()
    df['day_of_week'] = df.index.dayofweek
    df['month']       = df.index.month
    if nifty_returns is not None:
        nifty_aligned         = nifty_returns.reindex(df.index).fillna(0)
        df['rel_strength']    = df['pct_change'] - nifty_aligned
        df['outperform_5d']   = df['pct_change_5d'] - nifty_aligned.rolling(5).sum()
        df['outperform_10d']  = df['pct_change_10d'] - nifty_aligned.rolling(10).sum()
        df['market_momentum'] = nifty_aligned.rolling(5).mean()
        df['market_trend']    = (nifty_aligned.rolling(20).mean() > 0).astype(int)
        df['beta_proxy']      = df['pct_change'].rolling(20).corr(nifty_aligned)
    return df


def xgb_predict(yf_symbol: str) -> dict:
    try:
        model  = xgb.XGBClassifier()
        model.load_model(XGB_DIR / "global_model.json")
        scaler = joblib.load(XGB_DIR / "global_scaler.pkl")
        feats  = joblib.load(XGB_DIR / "global_features.pkl")
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(start='2020-12-01', auto_adjust=True)
        if df.empty or len(df) < 60:
            return {"error": "Insufficient data"}
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df[['Open','High','Low','Close','Volume']].dropna()
        nifty = get_nifty_returns()
        df    = engineer_features(df, nifty)
        exclude      = ['Open','High','Low','Close','Volume']
        feature_cols = [c for c in df.columns if c not in exclude]
        df = df[feature_cols].replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) < 1:
            return {"error": "Feature engineering failed"}
        df_feat = df.reindex(columns=feats, fill_value=0)
        X_last  = scaler.transform(df_feat.iloc[[-1]])
        pred    = model.predict(X_last)[0]
        proba   = model.predict_proba(X_last)[0]
        direction  = "UP" if pred == 1 else "DOWN"
        confidence = float(proba[pred]) * 100
        imp        = pd.Series(model.feature_importances_, index=feats)
        top_feats  = imp.nlargest(5).to_dict()
        return {"direction": direction, "confidence": round(confidence,1),
                "up_probability": round(float(proba[1])*100,1),
                "down_probability": round(float(proba[0])*100,1),
                "top_features": top_feats, "error": None}
    except Exception as e:
        return {"error": str(e)}


def lstm_predict(yf_symbol: str) -> dict:
    try:
        from tensorflow.keras.models import load_model
        symbol_safe = yf_symbol.replace('.','_').replace('^','').replace('=','')
        ok, err = _ensure_lstm_files(symbol_safe)
        if not ok:
            return {"error": err}
        model_path  = LSTM_CACHE_DIR / f"{symbol_safe}_model.keras"
        meta_path   = LSTM_CACHE_DIR / f"{symbol_safe}_meta.json"
        scaler_path = LSTM_CACHE_DIR / f"{symbol_safe}_scaler.pkl"
        seq_path    = LSTM_CACHE_DIR / f"{symbol_safe}_last_seq.npy"
        with open(meta_path) as f:
            meta = json.load(f)
        SEQ_LENGTH   = meta.get('seq_length', 60)
        FEATURE_COLS = meta.get('feature_cols', ['Close'])
        scalers      = joblib.load(scaler_path)
        if seq_path.exists() and seq_path.stat().st_size > 0:
            last_seq = np.load(str(seq_path))
            if last_seq.ndim == 1:
                last_seq = last_seq.reshape(1, SEQ_LENGTH, len(FEATURE_COLS))
            elif last_seq.ndim == 2:
                last_seq = last_seq.reshape(1, last_seq.shape[0], last_seq.shape[1])
        else:
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(start='2022-01-01', auto_adjust=True)
            df.index = pd.to_datetime(df.index)
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df[['Close']].dropna()
            if len(df) < SEQ_LENGTH:
                return {"error": "Not enough market data"}
            sc       = scalers if not isinstance(scalers, dict) else scalers['Close']
            scaled   = sc.transform(df[['Close']].values[-SEQ_LENGTH:])
            last_seq = scaled.reshape(1, SEQ_LENGTH, 1)
        model       = load_model(str(model_path))
        pred_scaled = float(model.predict(last_seq, verbose=0)[0][0])
        sc_close    = scalers if not isinstance(scalers, dict) else scalers.get('Close', list(scalers.values())[0])
        pred_price  = float(sc_close.inverse_transform([[pred_scaled]])[0][0])
        ticker      = yf.Ticker(yf_symbol)
        hist        = ticker.history(period="5d", auto_adjust=True)
        curr_price  = float(hist['Close'].iloc[-1]) if not hist.empty else None
        if curr_price is None:
            return {"error": "Could not fetch current price"}
        change_pct = ((pred_price - curr_price) / curr_price) * 100
        mape       = meta.get('metrics', {}).get('mape', None)
        return {"current_price": round(curr_price,2), "predicted_price": round(pred_price,2),
                "change_pct": round(change_pct,2), "mape": round(mape,2) if mape else None, "error": None}
    except Exception as e:
        return {"error": str(e)}


def get_combined_signal(lstm_result: dict, xgb_result: dict) -> dict:
    if xgb_result.get("error"):
        return {"signal": "UNKNOWN", "color": "gray", "reason": "XGBoost error"}
    direction  = xgb_result["direction"]
    confidence = xgb_result["confidence"]
    lstm_up = None
    if not lstm_result.get("error"):
        lstm_up = lstm_result["change_pct"] > 0
    if lstm_up is not None:
        both_agree = (lstm_up and direction == "UP") or (not lstm_up and direction == "DOWN")
    else:
        both_agree = None
    if direction == "UP" and confidence >= 60 and (both_agree is None or both_agree):
        return {"signal": "STRONG BUY",  "color": "#00C853", "emoji": "🟢"}
    elif direction == "UP" and (both_agree is None or both_agree):
        return {"signal": "BUY",         "color": "#69F0AE", "emoji": "🟢"}
    elif direction == "DOWN" and confidence >= 60 and (both_agree is None or both_agree):
        return {"signal": "STRONG SELL", "color": "#D50000", "emoji": "🔴"}
    elif direction == "DOWN" and (both_agree is None or both_agree):
        return {"signal": "SELL",        "color": "#FF5252", "emoji": "🔴"}
    else:
        return {"signal": "NEUTRAL",     "color": "#FFD600", "emoji": "🟡"}