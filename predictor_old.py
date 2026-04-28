"""
Capital Insights - ML Predictor
Handles XGBoost direction prediction + LSTM price prediction (when available)
"""
import json
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
from pathlib import Path
from datetime import datetime
import requests, tempfile, shutil

DRIVE_FOLDER_ID = "15WnWLvP8NqeIabD-dL4FNm62Krhh-HSc"
LSTM_CACHE_DIR  = Path("ml_models/lstm_cache")
LSTM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _get_drive_file_id(filename: str) -> str | None:
    """Drive folder mein filename se file_id dhundho (public folder)."""
    try:
        # gdown ka internal listing use karta hai
        import gdown.download_folder as _gdf
        url = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}"
        gdrive_res = requests.get(
            f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        # File ID extract karo HTML se (gdown style)
        import re
        pattern = rf'"(1[A-Za-z0-9_-]{{32,}})"[^{{}}]*?"{re.escape(filename)}"'
        match   = re.search(pattern, gdrive_res.text)
        if match:
            return match.group(1)
        # Reverse order bhi try karo
        pattern2 = rf'"{re.escape(filename)}"[^{{}}]*?"(1[A-Za-z0-9_-]{{32,}})"'
        match2   = re.search(pattern2, gdrive_res.text)
        return match2.group(1) if match2 else None
    except:
        return None

def _download_lstm_file(filename: str, dest: Path) -> bool:
    """Single file Drive se download karo."""
    if dest.exists():
        return True
    try:
        import gdown
        file_id = _get_drive_file_id(filename)
        if not file_id:
            return False
        gdown.download(id=file_id, output=str(dest), quiet=True)
        return dest.exists()
    except:
        return False

# ── Paths ─────────────────────────────────────────────────────────────────────
XGB_DIR  = Path("ml_models/xgboost")
LSTM_DIR = Path("ml_models/lstm")

# ── Nifty cache ───────────────────────────────────────────────────────────────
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


# ── Feature Engineering (same as training) ────────────────────────────────────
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
    """Compute all features - must match training exactly."""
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

    df['volatility_5']   = c.rolling(5).std()  / (c.rolling(5).mean()  + 1e-9)
    df['volatility_20']  = c.rolling(20).std() / (c.rolling(20).mean() + 1e-9)
    df['atr']            = (h - l).rolling(14).mean() / (c + 1e-9)

    df['volume_ma10']    = v.rolling(10).mean()
    df['volume_ratio']   = v / (df['volume_ma10'] + 1e-9)
    df['volume_change']  = v.pct_change()
    df['price_vol_trend']= df['pct_change'] * df['volume_ratio']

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
        nifty_aligned          = nifty_returns.reindex(df.index).fillna(0)
        df['rel_strength']    = df['pct_change'] - nifty_aligned
        df['outperform_5d']   = df['pct_change_5d'] - nifty_aligned.rolling(5).sum()
        df['outperform_10d']  = df['pct_change_10d'] - nifty_aligned.rolling(10).sum()
        df['market_momentum'] = nifty_aligned.rolling(5).mean()
        df['market_trend']    = (nifty_aligned.rolling(20).mean() > 0).astype(int)
        df['beta_proxy']      = df['pct_change'].rolling(20).corr(nifty_aligned)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# XGBoost Predictor
# ══════════════════════════════════════════════════════════════════════════════

def xgb_predict(yf_symbol: str) -> dict:
    """
    XGBoost global model se direction predict karo.
    Returns: {direction, confidence, signal_strength, top_features, error}
    """
    try:
        model  = xgb.XGBClassifier()
        model.load_model(XGB_DIR / "global_model.json")
        scaler = joblib.load(XGB_DIR / "global_scaler.pkl")
        feats  = joblib.load(XGB_DIR / "global_features.pkl")

        # Fetch data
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

        # Use only features model was trained on
        df_feat = df.reindex(columns=feats, fill_value=0)
        X_last  = scaler.transform(df_feat.iloc[[-1]])

        pred    = model.predict(X_last)[0]
        proba   = model.predict_proba(X_last)[0]

        direction  = "UP" if pred == 1 else "DOWN"
        confidence = float(proba[pred]) * 100

        # Top 5 features
        imp       = pd.Series(model.feature_importances_, index=feats)
        top_feats = imp.nlargest(5).to_dict()

        return {
            "direction"       : direction,
            "confidence"      : round(confidence, 1),
            "up_probability"  : round(float(proba[1]) * 100, 1),
            "down_probability": round(float(proba[0]) * 100, 1),
            "top_features"    : top_feats,
            "error"           : None
        }

    except Exception as e:
        return {"error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# LSTM Predictor (add karo jab models ready hon)
# ══════════════════════════════════════════════════════════════════════════════

def lstm_predict(yf_symbol: str) -> dict:
    """
    LSTM per-stock model — Drive se on-demand download karke predict karo.
    """
    try:
        from tensorflow.keras.models import load_model

        # Symbol safe naam banao (Drive pe isi naam se saved hai)
        symbol_safe = yf_symbol.replace('.', '_').replace('^', '').replace('=', '')

        # 4 files chahiye
        files_needed = {
            "model"    : f"{symbol_safe}_model.keras",
            "scaler"   : f"{symbol_safe}_scaler.pkl",
            "meta"     : f"{symbol_safe}_meta.json",
            "last_seq" : f"{symbol_safe}_last_seq.npy",
        }

        # Download karo jo nahi hain
        for key, fname in files_needed.items():
            dest = LSTM_CACHE_DIR / fname
            if not dest.exists():
                ok = _download_lstm_file(fname, dest)
                if not ok and key in ("model", "scaler", "meta"):
                    return {"error": f"Model not available for {yf_symbol} — training pending"}

        model_path  = LSTM_CACHE_DIR / files_needed["model"]
        meta_path   = LSTM_CACHE_DIR / files_needed["meta"]
        scaler_path = LSTM_CACHE_DIR / files_needed["scaler"]
        seq_path    = LSTM_CACHE_DIR / files_needed["last_seq"]

        # Meta load karo
        with open(meta_path) as f:
            meta = json.load(f)

        SEQ_LENGTH   = meta.get('seq_length', 60)
        FEATURE_COLS = meta.get('feature_cols', ['Close'])

        # Scaler load karo
        scalers = joblib.load(scaler_path)

        # Last sequence — Drive se saved hai toh seedha use karo
        if seq_path.exists():
            last_seq = np.load(str(seq_path))
            if last_seq.ndim == 2:
                last_seq = last_seq.reshape(1, last_seq.shape[0], last_seq.shape[1])
            elif last_seq.ndim == 3:
                pass  # already correct shape
        else:
            # Fallback — yfinance se fresh data fetch karo
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(start='2022-01-01', auto_adjust=True)
            df.index = pd.to_datetime(df.index)
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df[['Close']].dropna()
            if len(df) < SEQ_LENGTH:
                return {"error": "Not enough market data"}
            sc = scalers if not isinstance(scalers, dict) else scalers['Close']
            scaled = sc.transform(df[['Close']].values[-SEQ_LENGTH:])
            last_seq = scaled.reshape(1, SEQ_LENGTH, 1)

        # Model load & predict
        model       = load_model(str(model_path))
        pred_scaled = float(model.predict(last_seq, verbose=0)[0][0])

        # Inverse transform
        sc_close = scalers if not isinstance(scalers, dict) else scalers.get('Close', scalers)
        pred_price = float(sc_close.inverse_transform([[pred_scaled]])[0][0])

        # Current price — yfinance se
        ticker     = yf.Ticker(yf_symbol)
        hist       = ticker.history(period="5d", auto_adjust=True)
        curr_price = float(hist['Close'].iloc[-1]) if not hist.empty else None

        if curr_price is None:
            return {"error": "Could not fetch current price"}

        change_pct = ((pred_price - curr_price) / curr_price) * 100
        mape       = meta.get('metrics', {}).get('mape', None)

        return {
            "current_price"  : round(curr_price, 2),
            "predicted_price": round(pred_price, 2),
            "change_pct"     : round(change_pct, 2),
            "mape"           : round(mape, 2) if mape else None,
            "error"          : None
        }

    except Exception as e:
        return {"error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# Combined Signal
# ══════════════════════════════════════════════════════════════════════════════

def get_combined_signal(lstm_result: dict, xgb_result: dict) -> dict:
    """LSTM + XGBoost dono ka combined signal."""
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
