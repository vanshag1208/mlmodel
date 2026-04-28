import os
import streamlit as st
import pyodbc
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from dotenv import load_dotenv
from predictor import xgb_predict, lstm_predict, get_combined_signal


# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Capital Insights - ML Predictor",
    page_icon="🤖",
    layout="wide"
)

# ── Env ───────────────────────────────────────────────────────────────────────
load_dotenv()
DB_DRIVER    = os.getenv("DB_DRIVER")
SQL_SERVER   = os.getenv("SQL_SERVER")
SQL_DATABASE = os.getenv("SQL_DATABASE")

# ── DB Connection ─────────────────────────────────────────────────────────────
conn = pyodbc.connect(
    f"DRIVER={{{DB_DRIVER}}};"
    f"SERVER={SQL_SERVER};"
    f"DATABASE={SQL_DATABASE};"
    f"Trusted_Connection=yes;"
)
cursor = conn.cursor()

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1A1A2E;
    border: 1px solid #2A2A45;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin-bottom: 12px;
}
.metric-label { font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.metric-value { font-size: 28px; font-weight: 700; }
.metric-sub   { font-size: 12px; color: #666; margin-top: 4px; }
.signal-box   { border-radius: 16px; padding: 28px; text-align: center; margin: 16px 0; }
.signal-text  { font-size: 26px; font-weight: 700; letter-spacing: 2px; }
.section-title { font-size: 12px; text-transform: uppercase; letter-spacing: 2px;
                 color: #555; margin: 28px 0 12px 0; padding-bottom: 6px;
                 border-bottom: 1px solid #1E1E35; }
</style>
""", unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🤖 Capital Insights - ML Predictor")
st.caption("LSTM Price Forecasting + XGBoost Direction Classification")

# ── Filters ───────────────────────────────────────────────────────────────────
st.header("Select Stock")

cursor.execute("SELECT DISTINCT Symbol FROM StockPriceDaily ORDER BY Symbol")
symbols = [row[0] for row in cursor.fetchall()]

symbol     = st.selectbox("Select Stock Symbol", symbols)
predict_btn= st.button("Run ML Prediction", key="predict_btn", type="primary")

# ── Main Logic ────────────────────────────────────────────────────────────────
if predict_btn and symbol:

    # YF symbol banana - SQL mein sirf NSE symbol hai
    # Try karo YF_SYMBOL column se, warna .NS append karo
    try:
        cursor.execute(
            "SELECT TOP 1 YF_SYMBOL FROM StockMaster WHERE SYMBOL = ?", symbol
        )
        row = cursor.fetchone()
        yf_symbol = row[0] if row and row[0] else symbol + ".NS"
    except:
        yf_symbol = symbol + ".NS"

    st.info(f"Running models for **{symbol}** (Yahoo Finance: `{yf_symbol}`)")

    with st.spinner("Running XGBoost + LSTM models..."):
        xgb_result  = xgb_predict(yf_symbol)
        lstm_result = lstm_predict(yf_symbol)
        signal      = get_combined_signal(lstm_result, xgb_result)

    if xgb_result.get("error") and lstm_result.get("error"):
        st.error(f"Both models failed. XGBoost: {xgb_result.get('error')}")
    else:

        # ── Combined Signal ───────────────────────────────────────────────────
        sig_color = signal['color']
        st.markdown(f"""
        <div class='signal-box' style='background:{sig_color}18; border:1px solid {sig_color}40'>
            <div style='font-size:12px; letter-spacing:2px; color:#888; margin-bottom:8px; text-transform:uppercase'>Combined ML Signal</div>
            <div class='signal-text' style='color:{sig_color}'>{signal['emoji']} {signal['signal']}</div>
            <div style='font-size:12px; color:#555; margin-top:6px'>{symbol}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Key Metrics ───────────────────────────────────────────────────────
        st.subheader("Key Metrics")
        c1, c2, c3, c4 = st.columns(4)

        # Current price - SQL se lo
        cursor.execute("""
            SELECT TOP 1 ClosePrice FROM StockPriceDaily
            WHERE Symbol = ? ORDER BY TradeDate DESC
        """, symbol)
        row = cursor.fetchone()
        curr_price = float(row[0]) if row else None

        with c1:
            val = f"₹{curr_price:,.2f}" if curr_price else "N/A"
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Current Price</div>
                <div class='metric-value' style='color:#E8E8F0'>{val}</div>
                <div class='metric-sub'>SQL Server - Latest</div>
            </div>""", unsafe_allow_html=True)

        with c2:
            if not lstm_result.get('error'):
                pred  = lstm_result['predicted_price']
                chg   = lstm_result['change_pct']
                color = '#00C853' if chg > 0 else '#FF5252'
                arrow = '↑' if chg > 0 else '↓'
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>LSTM Predicted</div>
                    <div class='metric-value' style='color:{color}'>₹{pred:,.2f}</div>
                    <div class='metric-sub' style='color:{color}'>{arrow} {abs(chg):.2f}%</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>LSTM Predicted</div>
                    <div class='metric-value' style='color:#555; font-size:16px'>Training...</div>
                    <div class='metric-sub'>Models not yet ready</div>
                </div>""", unsafe_allow_html=True)

        with c3:
            if not xgb_result.get('error'):
                d     = xgb_result['direction']
                conf  = xgb_result['confidence']
                color = '#00C853' if d == 'UP' else '#FF5252'
                arrow = '↑' if d == 'UP' else '↓'
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>XGBoost Direction</div>
                    <div class='metric-value' style='color:{color}'>{arrow} {d}</div>
                    <div class='metric-sub'>{conf:.1f}% confident</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.error(f"XGBoost: {xgb_result.get('error')}")

        with c4:
            mape = lstm_result.get('mape')
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Model Accuracy</div>
                <div class='metric-value' style='color:#A78BFA'>66.85%</div>
                <div class='metric-sub'>XGBoost Direction{f' | LSTM MAPE: {mape:.1f}%' if mape else ''}</div>
            </div>""", unsafe_allow_html=True)

        # ── Price Chart from SQL ───────────────────────────────────────────────
        st.markdown("<div class='section-title'>Price History (SQL Server)</div>",
                    unsafe_allow_html=True)

        cursor.execute("""
            SELECT TOP 365 TradeDate, OpenPrice, HighPrice, LowPrice, ClosePrice, Volume
            FROM StockPriceDaily
            WHERE Symbol = ?
            ORDER BY TradeDate DESC
        """, symbol)
        rows = cursor.fetchall()

        if rows:
            cols_sql = ['TradeDate','OpenPrice','HighPrice','LowPrice','ClosePrice','Volume']
            df = pd.DataFrame.from_records(rows, columns=cols_sql)
            df['TradeDate'] = pd.to_datetime(df['TradeDate'])
            df = df.sort_values('TradeDate')
            for col in ['OpenPrice','HighPrice','LowPrice','ClosePrice','Volume']:
                df[col] = pd.to_numeric(df[col])

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['TradeDate'], y=df['ClosePrice'],
                mode='lines', name='Close Price',
                line=dict(color='#6C8EFF', width=1.5),
                fill='tozeroy', fillcolor='rgba(108,142,255,0.05)'
            ))

            # LSTM predicted point
            if not lstm_result.get('error'):
                next_date = df['TradeDate'].iloc[-1] + pd.Timedelta(days=1)
                pred_p    = lstm_result['predicted_price']
                color_m   = '#00C853' if lstm_result['change_pct'] > 0 else '#FF5252'
                fig.add_trace(go.Scatter(
                    x=[df['TradeDate'].iloc[-1], next_date],
                    y=[df['ClosePrice'].iloc[-1], pred_p],
                    mode='lines+markers', name='LSTM Next Day',
                    line=dict(color=color_m, width=2, dash='dot'),
                    marker=dict(size=10, color=color_m)
                ))

            fig.update_layout(
                template='plotly_dark', height=400,
                hovermode='x unified',
                margin=dict(l=0, r=0, t=10, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── XGBoost Probability ───────────────────────────────────────────────
        if not xgb_result.get('error'):
            st.subheader("Direction Probability")
            up_p   = xgb_result['up_probability']
            down_p = xgb_result['down_probability']

            col_a, col_b = st.columns(2)
            col_a.metric("UP Probability",   f"{up_p:.1f}%")
            col_b.metric("DOWN Probability", f"{down_p:.1f}%")
            st.progress(int(up_p))

        # ── Top Features ─────────────────────────────────────────────────────
        if not xgb_result.get('error') and xgb_result.get('top_features'):
            st.subheader("Top Influential Features (XGBoost)")
            feat_df = pd.DataFrame(
                list(xgb_result['top_features'].items()),
                columns=['Feature', 'Importance']
            )
            feat_df['Importance'] = feat_df['Importance'].round(4)
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        # ── Investment Signals ────────────────────────────────────────────────
        st.subheader("Investment Signals")
        col1, col2, col3 = st.columns(3)
        col1.metric("ML Signal",    signal['signal'])
        col2.metric("XGBoost Conf", f"{xgb_result.get('confidence', 0):.1f}%" if not xgb_result.get('error') else "N/A")
        col3.metric("Direction",    xgb_result.get('direction', 'N/A') if not xgb_result.get('error') else "N/A")

        # ── Disclaimer ────────────────────────────────────────────────────────
        st.markdown("""
        ---
        ⚠️ *For educational purposes only. Not financial advice.
        XGBoost Global Model trained on 2,251 NSE stocks | Direction Accuracy: 66.85%*
        """)
