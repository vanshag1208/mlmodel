import os
import streamlit as st
import pyodbc
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import google.generativeai as genai
from datetime import datetime, timedelta
from dotenv import load_dotenv
from predictor import xgb_predict, lstm_predict, get_combined_signal
import json
import re

# ── Env ───────────────────────────────────────────────────────────────────────
load_dotenv()
DB_DRIVER      = os.getenv("DB_DRIVER")
SQL_SERVER     = os.getenv("SQL_SERVER")
SQL_DATABASE   = os.getenv("SQL_DATABASE")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Capital Insights — Comparison Engine",
    page_icon="📊",
    layout="wide"
)

# ── DB Connection ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_db_connection():
    return pyodbc.connect(
        f"DRIVER={{{DB_DRIVER}}};"
        f"SERVER={SQL_SERVER};"
        f"DATABASE={SQL_DATABASE};"
        f"Trusted_Connection=yes;"
    )

DB_OK = False
DB_ERR = ""
try:
    conn   = get_db_connection()
    cursor = conn.cursor()
    DB_OK  = True
except Exception as e:
    DB_ERR = str(e)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background: #0a0a0f;
    color: #e8e4d9;
}
.main { background: #0a0a0f; }

.metric-card {
    background: linear-gradient(135deg, #12121a 0%, #1a1a2e 100%);
    border: 1px solid #2a2a3e;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    margin-bottom: 12px;
}
.metric-card::before {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: var(--accent, #f0c040);
}
.metric-label { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: #888; margin-bottom: 0.4rem; }
.metric-value { font-size: 1.8rem; font-weight: 800; font-family: 'DM Mono', monospace; }
.metric-sub   { font-size: 0.78rem; color: #aaa; margin-top: 0.3rem; font-family: 'DM Mono', monospace; }

.signal-box  { border-radius: 16px; padding: 28px; text-align: center; margin: 16px 0; }
.signal-text { font-size: 26px; font-weight: 700; letter-spacing: 2px; }

.up      { color: #4ade80; }
.down    { color: #f87171; }
.neutral { color: #93c5fd; }

.section-title {
    font-size: 0.7rem; letter-spacing: 0.2em; text-transform: uppercase;
    color: #f0c040; margin-bottom: 0.5rem;
}
.divider { border: none; border-top: 1px solid #2a2a3e; margin: 1.5rem 0; }

div.stButton > button {
    background: #f0c040; color: #0a0a0f;
    font-family: 'Syne', sans-serif; font-weight: 700;
    border: none; border-radius: 6px;
    padding: 0.55rem 2rem; letter-spacing: 0.05em; transition: opacity 0.2s;
}
div.stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 📊 Capital Insights — Comparison Engine")
st.markdown("**AI Analysis · ML Prediction · Actual Price** — side by side")
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    if DB_OK:
        try:
            cursor.execute("SELECT DISTINCT Symbol FROM StockPriceDaily ORDER BY Symbol")
            all_symbols     = [row[0] for row in cursor.fetchall()]
            selected_symbol = st.selectbox("Select Stock Symbol", all_symbols)

            # YF symbol lookup from StockMaster
            try:
                cursor.execute(
                    "SELECT TOP 1 YF_SYMBOL FROM StockMaster WHERE SYMBOL = ?",
                    selected_symbol
                )
                row            = cursor.fetchone()
                yf_symbol      = row[0] if (row and row[0]) else selected_symbol + ".NS"
            except Exception:
                yf_symbol = selected_symbol + ".NS"

            st.caption(f"Yahoo Finance: `{yf_symbol}`")

        except Exception as e:
            st.warning(f"SQL symbol fetch failed: {e}")
            selected_symbol = st.text_input("Stock Symbol", value="RELIANCE")
            yf_symbol       = selected_symbol + ".NS"
    else:
        st.error(f"DB not connected: {DB_ERR}")
        selected_symbol = st.text_input("Stock Symbol", value="RELIANCE")
        yf_symbol       = selected_symbol + ".NS"

    show_history = st.slider("Price History (days)", min_value=30, max_value=365, value=180)
    use_ai       = st.checkbox("Gemini AI Analysis", value=True)
    run_btn      = st.button("🚀 Run Comparison", use_container_width=True)

# ── Helper: Gemini AI Analysis ────────────────────────────────────────────────
def get_ai_analysis(symbol: str, curr_price: float, hist_prices: list) -> tuple:
    if not GEMINI_API_KEY:
        return None, "GEMINI_API_KEY not set in .env"
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model      = genai.GenerativeModel("gemini-2.5-flash")
        prices_str = ", ".join([f"Rs{v:.2f}" for v in hist_prices[-30:]])
        prompt = f"""
You are a professional stock analyst for Indian equities.
Stock: {symbol}
Last 30 closing prices (oldest to newest): {prices_str}
Current price: Rs{curr_price:.2f}

Respond ONLY with a valid JSON object (no markdown, no explanation):
{{
  "predicted_low": <number>,
  "predicted_high": <number>,
  "predicted_close": <number>,
  "direction": "BULLISH" or "BEARISH" or "NEUTRAL",
  "confidence": "HIGH" or "MEDIUM" or "LOW",
  "key_levels": {{"support": <number>, "resistance": <number>}},
  "summary": "<2-3 sentence analysis>"
}}
"""
        response = model.generate_content(prompt)
        text     = re.sub(r"```json|```", "", response.text.strip()).strip()
        return json.loads(text), None
    except Exception as e:
        return None, str(e)


def direction_badge(d):
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(d, "⚪")

# ── Main Logic ────────────────────────────────────────────────────────────────
if run_btn:

    st.info(f"Running models for **{selected_symbol}** (Yahoo Finance: `{yf_symbol}`)")

    # ── 1. Run ML Models (exact same as ml_predictor_page.py) ─────────────────
    with st.spinner("Running XGBoost + LSTM models..."):
        xgb_result  = xgb_predict(yf_symbol)
        lstm_result = lstm_predict(yf_symbol)
        signal      = get_combined_signal(lstm_result, xgb_result)

    # ── 2. Fetch SQL history ──────────────────────────────────────────────────
    sql_df = pd.DataFrame()
    if DB_OK:
        try:
            cursor.execute(f"""
                SELECT TOP {show_history} TradeDate, OpenPrice, HighPrice, LowPrice, ClosePrice, Volume
                FROM StockPriceDaily
                WHERE Symbol = ?
                ORDER BY TradeDate DESC
            """, selected_symbol)
            rows = cursor.fetchall()
            if rows:
                sql_df = pd.DataFrame.from_records(
                    rows,
                    columns=["TradeDate","OpenPrice","HighPrice","LowPrice","ClosePrice","Volume"]
                )
                sql_df["TradeDate"] = pd.to_datetime(sql_df["TradeDate"])
                for col in ["OpenPrice","HighPrice","LowPrice","ClosePrice","Volume"]:
                    sql_df[col] = pd.to_numeric(sql_df[col], errors="coerce")
                sql_df = sql_df.sort_values("TradeDate").reset_index(drop=True)
        except Exception as e:
            st.warning(f"SQL history error: {e}")

    # Current price — SQL se, fallback lstm_result se
    if not sql_df.empty:
        curr_price = float(sql_df["ClosePrice"].iloc[-1])
    elif not lstm_result.get("error"):
        curr_price = lstm_result["current_price"]
    else:
        curr_price = None

    # ── 3. AI Analysis ────────────────────────────────────────────────────────
    ai_data, ai_err = None, None
    if use_ai and curr_price:
        hist_prices = sql_df["ClosePrice"].tolist() if not sql_df.empty else []
        with st.spinner("Asking Gemini AI..."):
            ai_data, ai_err = get_ai_analysis(yf_symbol, curr_price, hist_prices)

    # ─────────────────────────────────────────────────────────────────────────
    # COMBINED SIGNAL BOX
    # ─────────────────────────────────────────────────────────────────────────
    sig_color = signal["color"]
    st.markdown(f"""
    <div class='signal-box' style='background:{sig_color}18; border:1px solid {sig_color}40'>
        <div style='font-size:12px; letter-spacing:2px; color:#888; margin-bottom:8px; text-transform:uppercase'>Combined ML Signal</div>
        <div class='signal-text' style='color:{sig_color}'>{signal['emoji']} {signal['signal']}</div>
        <div style='font-size:12px; color:#555; margin-top:6px'>{selected_symbol}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # METRIC CARDS — 5 columns
    # ─────────────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)

    # Card 1 — Current Price
    with c1:
        val = f"Rs{curr_price:,.2f}" if curr_price else "N/A"
        st.markdown(f"""
        <div class='metric-card' style='--accent:#93c5fd;'>
            <div class='metric-label'>Current Price</div>
            <div class='metric-value neutral'>{val}</div>
            <div class='metric-sub'>SQL Server · Latest</div>
        </div>""", unsafe_allow_html=True)

    # Card 2 — LSTM
    with c2:
        if not lstm_result.get("error"):
            pred  = lstm_result["predicted_price"]
            chg   = lstm_result["change_pct"]
            color = "#4ade80" if chg > 0 else "#f87171"
            arrow = "▲" if chg > 0 else "▼"
            cls   = "up" if chg > 0 else "down"
            st.markdown(f"""
            <div class='metric-card' style='--accent:#818cf8;'>
                <div class='metric-label'>LSTM Predicted</div>
                <div class='metric-value {cls}'>Rs{pred:,.2f}</div>
                <div class='metric-sub'>{arrow} {abs(chg):.2f}% next day</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='metric-card' style='--accent:#818cf8;'>
                <div class='metric-label'>LSTM Predicted</div>
                <div class='metric-value' style='color:#555;font-size:1rem;'>Pending</div>
                <div class='metric-sub'>{lstm_result.get("error","")[:40]}</div>
            </div>""", unsafe_allow_html=True)

    # Card 3 — XGBoost
    with c3:
        if not xgb_result.get("error"):
            d     = xgb_result["direction"]
            conf  = xgb_result["confidence"]
            color = "#4ade80" if d == "UP" else "#f87171"
            arrow = "▲" if d == "UP" else "▼"
            cls   = "up" if d == "UP" else "down"
            st.markdown(f"""
            <div class='metric-card' style='--accent:#a78bfa;'>
                <div class='metric-label'>XGBoost Direction</div>
                <div class='metric-value {cls}'>{arrow} {d}</div>
                <div class='metric-sub'>{conf:.1f}% confident</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='metric-card' style='--accent:#a78bfa;'>
                <div class='metric-label'>XGBoost Direction</div>
                <div class='metric-value' style='color:#555;font-size:1rem;'>Error</div>
                <div class='metric-sub'>{xgb_result.get("error","")[:40]}</div>
            </div>""", unsafe_allow_html=True)

    # Card 4 — AI Prediction
    with c4:
        if ai_data:
            ai_close = ai_data.get("predicted_close", 0)
            ai_chg   = ((ai_close - curr_price) / curr_price * 100) if curr_price else 0
            cls      = "up" if ai_chg >= 0 else "down"
            arrow    = "▲" if ai_chg >= 0 else "▼"
            direction = ai_data.get("direction", "NEUTRAL")
            st.markdown(f"""
            <div class='metric-card' style='--accent:#f0c040;'>
                <div class='metric-label'>Gemini AI Target</div>
                <div class='metric-value {cls}'>Rs{ai_close:,.2f}</div>
                <div class='metric-sub'>{arrow} {abs(ai_chg):.2f}% · {direction_badge(direction)} {direction}</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='metric-card' style='--accent:#f0c040;'>
                <div class='metric-label'>Gemini AI Target</div>
                <div class='metric-value' style='color:#555;font-size:1rem;'>{'Disabled' if not use_ai else ai_err or 'N/A'}</div>
            </div>""", unsafe_allow_html=True)

    # Card 5 — ML vs AI Divergence
    with c5:
        if not lstm_result.get("error") and ai_data and curr_price:
            ml_pred  = lstm_result["predicted_price"]
            ai_close = ai_data.get("predicted_close", 0)
            div_pct  = abs(ml_pred - ai_close) / curr_price * 100
            dcol     = "#4ade80" if div_pct < 2 else "#f0c040" if div_pct < 5 else "#f87171"
            dlabel   = "✅ Agree" if div_pct < 2 else "⚠️ Moderate" if div_pct < 5 else "❌ Diverge"
            st.markdown(f"""
            <div class='metric-card' style='--accent:{dcol};'>
                <div class='metric-label'>ML vs AI Divergence</div>
                <div class='metric-value' style='color:{dcol};'>{div_pct:.2f}%</div>
                <div class='metric-sub'>{dlabel}</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='metric-card' style='--accent:#555;'>
                <div class='metric-label'>ML vs AI Divergence</div>
                <div class='metric-value' style='color:#555;'>—</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # PRICE CHART — SQL history + LSTM next day + AI target band
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">📈 Price Chart — Actual + Predictions</p>', unsafe_allow_html=True)

    fig = go.Figure()

    if not sql_df.empty:
        fig.add_trace(go.Scatter(
            x=sql_df["TradeDate"], y=sql_df["ClosePrice"],
            mode="lines", name="Actual Price",
            line=dict(color="#93c5fd", width=1.5),
            fill="tozeroy", fillcolor="rgba(147,197,253,0.04)"
        ))
        last_date  = sql_df["TradeDate"].iloc[-1]
        last_close = float(sql_df["ClosePrice"].iloc[-1])

        # LSTM next-day point
        if not lstm_result.get("error"):
            pred_p    = lstm_result["predicted_price"]
            next_date = last_date + pd.Timedelta(days=1)
            ml_color  = "#4ade80" if lstm_result["change_pct"] > 0 else "#f87171"
            fig.add_trace(go.Scatter(
                x=[last_date, next_date],
                y=[last_close, pred_p],
                mode="lines+markers", name="LSTM Next Day",
                line=dict(color=ml_color, width=2, dash="dot"),
                marker=dict(size=10, color=ml_color)
            ))

        # AI target band
        if ai_data:
            ai_close = ai_data.get("predicted_close", last_close)
            ai_low   = ai_data.get("predicted_low",   ai_close * 0.98)
            ai_high  = ai_data.get("predicted_high",  ai_close * 1.02)
            support  = ai_data.get("key_levels", {}).get("support",    ai_low)
            resist   = ai_data.get("key_levels", {}).get("resistance", ai_high)
            ai_tgt   = last_date + pd.Timedelta(days=5)

            fig.add_trace(go.Scatter(
                x=[last_date, ai_tgt, ai_tgt, last_date],
                y=[last_close, ai_high, ai_low, last_close],
                fill="toself", fillcolor="rgba(240,192,64,0.08)",
                line=dict(color="rgba(0,0,0,0)"),
                name="AI Price Range", hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=[last_date, ai_tgt], y=[last_close, ai_close],
                name="AI Target",
                line=dict(color="#f0c040", width=2, dash="longdash"),
                mode="lines+markers", marker=dict(size=8, symbol="star"),
            ))
            fig.add_hline(y=support, line_dash="dot", line_color="#4ade80",
                          annotation_text=f"Support Rs{support:,.0f}", annotation_position="bottom right")
            fig.add_hline(y=resist,  line_dash="dot", line_color="#f87171",
                          annotation_text=f"Resist Rs{resist:,.0f}",   annotation_position="top right")

    fig.update_layout(
        paper_bgcolor="#0a0a0f", plot_bgcolor="#0f0f18",
        font=dict(family="DM Mono", color="#e8e4d9"),
        xaxis=dict(gridcolor="#1e1e2e"),
        yaxis=dict(gridcolor="#1e1e2e", tickprefix="Rs"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#2a2a3e", borderwidth=1),
        hovermode="x unified", height=420,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # DETAIL ROW — XGBoost + AI side by side
    # ─────────────────────────────────────────────────────────────────────────
    col_xgb, col_ai = st.columns(2)

    with col_xgb:
        st.markdown('<p class="section-title">🎯 XGBoost — Direction Details</p>', unsafe_allow_html=True)
        if not xgb_result.get("error"):
            up_p   = xgb_result["up_probability"]
            down_p = xgb_result["down_probability"]
            col_a, col_b = st.columns(2)
            col_a.metric("UP Probability",   f"{up_p:.1f}%")
            col_b.metric("DOWN Probability", f"{down_p:.1f}%")
            st.progress(int(up_p))

            if xgb_result.get("top_features"):
                st.markdown("**Top Influential Features**")
                feat_df = pd.DataFrame(
                    list(xgb_result["top_features"].items()),
                    columns=["Feature", "Importance"]
                )
                feat_df["Importance"] = feat_df["Importance"].round(4)
                st.dataframe(feat_df, use_container_width=True, hide_index=True)
        else:
            st.error(f"XGBoost error: {xgb_result.get('error')}")

    with col_ai:
        st.markdown('<p class="section-title">✨ Gemini AI — Analysis</p>', unsafe_allow_html=True)
        if ai_data:
            st.markdown(f"""
| Field | Value |
|---|---|
| Predicted Close | Rs {ai_data.get('predicted_close', 'N/A'):,} |
| Predicted Low   | Rs {ai_data.get('predicted_low',   'N/A'):,} |
| Predicted High  | Rs {ai_data.get('predicted_high',  'N/A'):,} |
| Direction       | {direction_badge(ai_data.get('direction',''))} {ai_data.get('direction','N/A')} |
| Confidence      | {ai_data.get('confidence','N/A')} |
| Support         | Rs {ai_data.get('key_levels',{}).get('support','N/A'):,} |
| Resistance      | Rs {ai_data.get('key_levels',{}).get('resistance','N/A'):,} |
""")
            st.info(f"💬 **AI Summary:** {ai_data.get('summary', '')}")
        else:
            st.warning(f"⚠️ {ai_err or 'AI analysis disabled'}")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # HEAD-TO-HEAD SUMMARY TABLE
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">📋 Head-to-Head Summary</p>', unsafe_allow_html=True)

    rows = []
    if curr_price:
        rows.append({
            "Source": "📈 Actual (Current)", "Price": f"Rs {curr_price:,.2f}",
            "Change %": "—", "Direction": "—", "Confidence": "—"
        })

    if not lstm_result.get("error"):
        pred  = lstm_result["predicted_price"]
        chg   = lstm_result["change_pct"]
        rows.append({
            "Source":     "🤖 LSTM Model",
            "Price":      f"Rs {pred:,.2f}",
            "Change %":   f"{'▲' if chg>=0 else '▼'} {abs(chg):.2f}%",
            "Direction":  "BULLISH" if chg > 0 else "BEARISH",
            "Confidence": f"MAPE: {lstm_result['mape']:.1f}%" if lstm_result.get('mape') else "—"
        })

    if not xgb_result.get("error"):
        d    = xgb_result["direction"]
        conf = xgb_result["confidence"]
        rows.append({
            "Source":     "🎯 XGBoost Model",
            "Price":      "Direction only",
            "Change %":   "▲ UP" if d == "UP" else "▼ DOWN",
            "Direction":  "BULLISH" if d == "UP" else "BEARISH",
            "Confidence": f"{conf:.1f}%"
        })

    if ai_data and curr_price:
        ai_close = ai_data.get("predicted_close", 0)
        ai_chg   = (ai_close - curr_price) / curr_price * 100
        rows.append({
            "Source":     "✨ Gemini AI",
            "Price":      f"Rs {ai_close:,.2f}",
            "Change %":   f"{'▲' if ai_chg>=0 else '▼'} {abs(ai_chg):.2f}%",
            "Direction":  ai_data.get("direction", "N/A"),
            "Confidence": ai_data.get("confidence", "N/A")
        })

    if rows:
        st.table(pd.DataFrame(rows))

    # ── LSTM mape card ────────────────────────────────────────────────────────
    mape = lstm_result.get("mape")
    st.markdown(f"""
    <div class='metric-card' style='--accent:#a78bfa; max-width:300px;'>
        <div class='metric-label'>Model Accuracy</div>
        <div class='metric-value' style='color:#a78bfa;'>66.85%</div>
        <div class='metric-sub'>XGBoost Direction{f' | LSTM MAPE: {mape:.1f}%' if mape else ''}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ---
    ⚠️ *For educational purposes only. Not financial advice.
    XGBoost Global Model trained on 2,251 NSE stocks | Direction Accuracy: 66.85%*
    """)

else:
    st.info("👈 Select a stock from the sidebar and click **Run Comparison** to start.")
