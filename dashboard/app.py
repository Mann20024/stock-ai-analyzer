# dashboard/app.py
# Complete self-contained Streamlit app

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import ta
import time
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📈 Stock AI Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .signal-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5em;
        font-weight: bold;
        margin: 10px 0;
    }
    .strong-buy  { background: #1a5f3f; color: #00ff88; border: 2px solid #00ff88; }
    .buy         { background: #1b5e20; color: #4CAF50; border: 2px solid #4CAF50; }
    .hold        { background: #4a3800; color: #FFC107; border: 2px solid #FFC107; }
    .sell        { background: #5c1010; color: #F44336; border: 2px solid #F44336; }
    .strong-sell { background: #3e0000; color: #ff1744; border: 2px solid #ff1744; }
    
    .metric-box {
        background: #1e222d;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #7B8CDE;
        margin: 8px 0;
    }
    .disclaimer {
        background: #2a1f00;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #FF9800;
        color: #aaa;
        font-size: 0.82em;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300)  # Cache 5 minutes
def fetch_stock_data(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Fetch and clean stock data from Yahoo Finance"""
    
    for attempt in range(3):
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period)
            
            if df is not None and not df.empty:
                # Fix MultiIndex columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                # Lowercase columns
                df.columns = [c.lower().strip() for c in df.columns]
                
                # Remove timezone
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                
                # Keep only OHLCV
                df = df[['open', 'high', 'low', 'close', 'volume']].copy()
                df = df.dropna()
                
                return df
                
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
            else:
                st.error(f"Download failed after 3 attempts: {e}")
    
    return pd.DataFrame()


@st.cache_data(ttl=300)
def fetch_stock_info(symbol: str) -> dict:
    """Fetch stock fundamental info"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        return {
            "name":          info.get("longName", symbol),
            "sector":        info.get("sector", "N/A"),
            "market_cap":    info.get("marketCap", 0),
            "pe_ratio":      info.get("trailingPE", None),
            "week_52_high":  info.get("fiftyTwoWeekHigh", 0),
            "week_52_low":   info.get("fiftyTwoWeekLow", 0),
            "beta":          info.get("beta", None),
        }
    except:
        return {"name": symbol, "sector": "N/A"}


# ══════════════════════════════════════════════════════════════════════════════
# TECHNICAL ANALYSIS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all technical indicators"""
    
    if len(df) < 30:
        st.warning("Not enough data for indicators (need 30+ rows)")
        return df
    
    close  = df['close']
    high   = df['high']
    low    = df['low']
    volume = df['volume']
    
    try:
        # ── Moving Averages ────────────────────────────────────────────────
        df['sma_20']  = close.rolling(20).mean()
        df['sma_50']  = close.rolling(50).mean()
        df['sma_200'] = close.rolling(200).mean()
        df['ema_9']   = close.ewm(span=9,  adjust=False).mean()
        df['ema_21']  = close.ewm(span=21, adjust=False).mean()
        
        # ── RSI ────────────────────────────────────────────────────────────
        df['rsi'] = ta.momentum.RSIIndicator(close, window=14).rsi()
        
        # ── MACD ───────────────────────────────────────────────────────────
        macd = ta.trend.MACD(close)
        df['macd_line']      = macd.macd()
        df['macd_signal']    = macd.macd_signal()
        df['macd_histogram'] = macd.macd_diff()
        
        # ── Bollinger Bands ────────────────────────────────────────────────
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        df['bb_upper']   = bb.bollinger_hband()
        df['bb_middle']  = bb.bollinger_mavg()
        df['bb_lower']   = bb.bollinger_lband()
        df['bb_percent'] = bb.bollinger_pband()
        
        # ── ATR ────────────────────────────────────────────────────────────
        df['atr'] = ta.volatility.AverageTrueRange(
            high, low, close, window=14
        ).average_true_range()
        
        # ── ADX ────────────────────────────────────────────────────────────
        adx = ta.trend.ADXIndicator(high, low, close, window=14)
        df['adx']    = adx.adx()
        df['adx_di_pos'] = adx.adx_pos()
        df['adx_di_neg'] = adx.adx_neg()
        
        # ── Volume Indicators ──────────────────────────────────────────────
        df['obv']          = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        df['volume_sma20'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / df['volume_sma20']
        
        # ── Stochastic ─────────────────────────────────────────────────────
        stoch = ta.momentum.StochasticOscillator(high, low, close)
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # ── Returns ────────────────────────────────────────────────────────
        df['returns']     = close.pct_change()
        df['volatility']  = df['returns'].rolling(20).std() * np.sqrt(252) * 100
        
    except Exception as e:
        st.warning(f"Some indicators failed: {e}")
    
    return df


def detect_patterns(df: pd.DataFrame) -> dict:
    """Detect basic candlestick patterns"""
    
    if len(df) < 3:
        return {}
    
    patterns = {}
    o = df['open']
    h = df['high']
    l = df['low']
    c = df['close']
    
    body      = abs(c - o)
    total_range = h - l
    body_ratio  = body / total_range.replace(0, np.nan)
    upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l
    
    # Latest candle values
    last = -1
    
    # Doji
    if body_ratio.iloc[last] < 0.1:
        patterns['Doji'] = ('NEUTRAL', '↔️')
    
    # Hammer (bullish)
    if (body_ratio.iloc[last] < 0.35 and
        lower_shadow.iloc[last] >= 2 * body.iloc[last] and
        upper_shadow.iloc[last] <= body.iloc[last] * 0.5 and
        c.iloc[-5] > c.iloc[last]):
        patterns['Hammer'] = ('BULLISH', '🔨')
    
    # Shooting Star (bearish)
    if (body_ratio.iloc[last] < 0.35 and
        upper_shadow.iloc[last] >= 2 * body.iloc[last] and
        lower_shadow.iloc[last] <= body.iloc[last] * 0.5):
        patterns['Shooting Star'] = ('BEARISH', '⭐')
    
    # Bullish Engulfing
    if (c.iloc[-2] < o.iloc[-2] and        # Previous bearish
        c.iloc[last] > o.iloc[last] and    # Current bullish
        o.iloc[last] < c.iloc[-2] and      # Open below prev close
        c.iloc[last] > o.iloc[-2]):        # Close above prev open
        patterns['Bullish Engulfing'] = ('BULLISH', '🟢')
    
    # Bearish Engulfing
    if (c.iloc[-2] > o.iloc[-2] and
        c.iloc[last] < o.iloc[last] and
        o.iloc[last] > c.iloc[-2] and
        c.iloc[last] < o.iloc[-2]):
        patterns['Bearish Engulfing'] = ('BEARISH', '🔴')
    
    # Three White Soldiers
    if all(c.iloc[i] > o.iloc[i] for i in [-3, -2, -1]):
        if c.iloc[-1] > c.iloc[-2] > c.iloc[-3]:
            patterns['Three White Soldiers'] = ('BULLISH', '⬆️⬆️⬆️')
    
    # Three Black Crows
    if all(c.iloc[i] < o.iloc[i] for i in [-3, -2, -1]):
        if c.iloc[-1] < c.iloc[-2] < c.iloc[-3]:
            patterns['Three Black Crows'] = ('BEARISH', '⬇️⬇️⬇️')
    
    return patterns


def find_support_resistance(df: pd.DataFrame, window: int = 20) -> dict:
    """Find key support and resistance levels"""
    
    current_price = float(df['close'].iloc[-1])
    levels = []
    
    # Swing highs and lows
    for i in range(window, len(df) - window):
        high_window = df['high'].iloc[i - window:i + window + 1]
        low_window  = df['low'].iloc[i - window:i + window + 1]
        
        if df['high'].iloc[i] == high_window.max():
            levels.append(float(df['high'].iloc[i]))
        if df['low'].iloc[i] == low_window.min():
            levels.append(float(df['low'].iloc[i]))
    
    # Cluster nearby levels
    levels = sorted(set(levels))
    clustered = []
    
    for level in levels:
        if not clustered:
            clustered.append(level)
        elif abs(level - clustered[-1]) / clustered[-1] > 0.005:
            clustered.append(level)
    
    support    = sorted([l for l in clustered if l < current_price], reverse=True)[:4]
    resistance = sorted([l for l in clustered if l > current_price])[:4]
    
    return {
        'current_price': current_price,
        'support':       support,
        'resistance':    resistance,
    }


def generate_signal(df: pd.DataFrame, patterns: dict) -> dict:
    """
    Generate Buy/Sell/Hold signal from all indicators
    Score: 0 = Strong Sell, 50 = Neutral, 100 = Strong Buy
    """
    
    if df.empty or len(df) < 50:
        return {'signal': 'HOLD', 'score': 50, 'confidence': 0, 'reasons': []}
    
    row     = df.iloc[-1]
    score   = 50
    reasons = []
    
    close = float(row['close'])
    
    # ── 1. Moving Average Signals (25 points) ─────────────────────────────
    if 'sma_200' in row and not pd.isna(row['sma_200']):
        if close > row['sma_200']:
            score += 8
            reasons.append("✅ Price above 200 SMA (long-term bullish)")
        else:
            score -= 8
            reasons.append("⚠️ Price below 200 SMA (long-term bearish)")
    
    if 'sma_50' in row and not pd.isna(row['sma_50']):
        if close > row['sma_50']:
            score += 7
            reasons.append("✅ Price above 50 SMA")
        else:
            score -= 7
            reasons.append("⚠️ Price below 50 SMA")
    
    if 'sma_20' in row and not pd.isna(row['sma_20']):
        if close > row['sma_20']:
            score += 5
            reasons.append("✅ Price above 20 SMA")
        else:
            score -= 5
            reasons.append("⚠️ Price below 20 SMA")
    
    # Golden/Death Cross
    if all(x in df.columns for x in ['sma_50', 'sma_200']):
        if (df['sma_50'].iloc[-1] > df['sma_200'].iloc[-1] and
            df['sma_50'].iloc[-2] <= df['sma_200'].iloc[-2]):
            score += 10
            reasons.append("🌟 GOLDEN CROSS detected! (50 SMA crossed above 200 SMA)")
        
        elif (df['sma_50'].iloc[-1] < df['sma_200'].iloc[-1] and
              df['sma_50'].iloc[-2] >= df['sma_200'].iloc[-2]):
            score -= 10
            reasons.append("💀 DEATH CROSS detected! (50 SMA crossed below 200 SMA)")
    
    # ── 2. RSI Signals (20 points) ─────────────────────────────────────────
    if 'rsi' in row and not pd.isna(row['rsi']):
        rsi = float(row['rsi'])
        
        if rsi < 30:
            score += 15
            reasons.append(f"📉 RSI oversold ({rsi:.1f}) - Potential buy opportunity")
        elif rsi < 40:
            score += 8
            reasons.append(f"📊 RSI approaching oversold ({rsi:.1f})")
        elif rsi > 70:
            score -= 15
            reasons.append(f"📈 RSI overbought ({rsi:.1f}) - Potential pullback")
        elif rsi > 60:
            score -= 5
            reasons.append(f"📊 RSI elevated ({rsi:.1f})")
        else:
            reasons.append(f"📊 RSI neutral ({rsi:.1f})")
    
    # ── 3. MACD Signals (20 points) ────────────────────────────────────────
    if all(x in df.columns for x in ['macd_line', 'macd_signal']):
        prev = df.iloc[-2]
        curr = df.iloc[-1]
        
        # Bullish crossover
        if (curr['macd_line'] > curr['macd_signal'] and
            prev['macd_line'] <= prev['macd_signal']):
            score += 15
            reasons.append("🎯 MACD bullish crossover signal")
        
        # Bearish crossover
        elif (curr['macd_line'] < curr['macd_signal'] and
              prev['macd_line'] >= prev['macd_signal']):
            score -= 15
            reasons.append("🎯 MACD bearish crossover signal")
        
        # MACD above/below zero
        if curr['macd_line'] > 0:
            score += 5
            reasons.append("✅ MACD above zero (bullish momentum)")
        else:
            score -= 5
            reasons.append("⚠️ MACD below zero (bearish momentum)")
    
    # ── 4. Bollinger Band Signals (15 points) ──────────────────────────────
    if all(x in row.index for x in ['bb_upper', 'bb_lower']):
        if not pd.isna(row['bb_lower']) and close <= row['bb_lower']:
            score += 12
            reasons.append("📊 Price at lower Bollinger Band (oversold)")
        elif not pd.isna(row['bb_upper']) and close >= row['bb_upper']:
            score -= 12
            reasons.append("📊 Price at upper Bollinger Band (overbought)")
    
    # ── 5. Volume Confirmation (10 points) ─────────────────────────────────
    if 'volume_ratio' in row and not pd.isna(row['volume_ratio']):
        vol_ratio = float(row['volume_ratio'])
        ret = float(row.get('returns', 0)) if not pd.isna(row.get('returns', 0)) else 0
        
        if vol_ratio > 1.5 and ret > 0:
            score += 8
            reasons.append(f"📊 High volume ({vol_ratio:.1f}x avg) confirms upward move")
        elif vol_ratio > 1.5 and ret < 0:
            score -= 5
            reasons.append(f"⚠️ High volume ({vol_ratio:.1f}x avg) on down day (selling pressure)")
        elif vol_ratio < 0.7:
            reasons.append(f"ℹ️ Low volume ({vol_ratio:.1f}x avg) - weak conviction")
    
    # ── 6. ADX Trend Strength (10 points) ──────────────────────────────────
    if 'adx' in row and not pd.isna(row['adx']):
        adx = float(row['adx'])
        if adx > 25:
            di_pos = float(row.get('adx_di_pos', 0))
            di_neg = float(row.get('adx_di_neg', 0))
            if di_pos > di_neg:
                score += 8
                reasons.append(f"📈 Strong uptrend (ADX: {adx:.1f})")
            else:
                score -= 8
                reasons.append(f"📉 Strong downtrend (ADX: {adx:.1f})")
        else:
            reasons.append(f"↔️ Weak/No trend (ADX: {adx:.1f})")
    
    # ── 7. Pattern Signals ─────────────────────────────────────────────────
    for pattern_name, (direction, emoji) in patterns.items():
        if direction == 'BULLISH':
            score += 5
            reasons.append(f"{emoji} Bullish pattern: {pattern_name}")
        elif direction == 'BEARISH':
            score -= 5
            reasons.append(f"{emoji} Bearish pattern: {pattern_name}")
    
    # ── Clamp score and determine signal ───────────────────────────────────
    score = int(np.clip(score, 0, 100))
    
    if score >= 75:
        signal = 'STRONG BUY'
        css    = 'strong-buy'
        emoji  = '🚀'
    elif score >= 60:
        signal = 'BUY'
        css    = 'buy'
        emoji  = '✅'
    elif score >= 40:
        signal = 'HOLD'
        css    = 'hold'
        emoji  = '⏸️'
    elif score >= 25:
        signal = 'SELL'
        css    = 'sell'
        emoji  = '⚠️'
    else:
        signal = 'STRONG SELL'
        css    = 'strong-sell'
        emoji  = '🔴'
    
    # Confidence = how many indicators agree
    confidence = min(95, 40 + abs(score - 50))
    
    # Trade parameters
    current   = float(df['close'].iloc[-1])
    atr       = float(df['atr'].iloc[-1]) if 'atr' in df.columns and not pd.isna(df['atr'].iloc[-1]) else current * 0.02
    
    stop_loss = round(current - 2 * atr, 2)
    target_1  = round(current + 1.5 * (current - stop_loss), 2)
    target_2  = round(current + 3.0 * (current - stop_loss), 2)
    target_3  = round(current + 5.0 * (current - stop_loss), 2)
    rr_ratio  = round((target_2 - current) / (current - stop_loss), 2) if current > stop_loss else 0
    
    return {
        'signal':     signal,
        'css':        css,
        'emoji':      emoji,
        'score':      score,
        'confidence': confidence,
        'reasons':    reasons,
        'entry':      round(current, 2),
        'stop_loss':  stop_loss,
        'target_1':   target_1,
        'target_2':   target_2,
        'target_3':   target_3,
        'rr_ratio':   rr_ratio,
    }


def simple_forecast(df: pd.DataFrame, days: int = 30) -> dict:
    """Simple linear regression forecast"""
    
    from sklearn.linear_model import LinearRegression
    
    close  = df['close'].values
    X      = np.arange(len(close)).reshape(-1, 1)
    model  = LinearRegression()
    model.fit(X, close)
    
    future_X      = np.arange(len(close), len(close) + days).reshape(-1, 1)
    future_prices = model.predict(future_X)
    future_dates  = pd.date_range(
        start  = df.index[-1] + pd.Timedelta(days=1),
        periods= days,
        freq   = 'B'
    )
    
    current_price   = float(df['close'].iloc[-1])
    predicted_price = float(future_prices[-1])
    change_pct      = (predicted_price - current_price) / current_price * 100
    
    return {
        'dates':           future_dates,
        'prices':          future_prices,
        'upper':           future_prices * 1.04,
        'lower':           future_prices * 0.96,
        'current_price':   current_price,
        'predicted_price': predicted_price,
        'change_pct':      change_pct,
        'direction':       '📈 UP' if change_pct > 0 else '📉 DOWN',
    }


# ══════════════════════════════════════════════════════════════════════════════
# CHART BUILDING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def build_main_chart(df, symbol, sr_levels, forecast=None, show_bb=True, show_sma=True) -> go.Figure:
    """Build the main interactive stock chart"""
    
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.55, 0.17, 0.14, 0.14],
        subplot_titles=[
            f'{symbol} - Price Chart',
            'MACD',
            'RSI (14)',
            'Volume'
        ]
    )
    
    # ── Candlesticks ───────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['open'], high=df['high'],
        low=df['low'],   close=df['close'],
        name='Price',
        increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350',
    ), row=1, col=1)
    
    # ── Moving Averages ────────────────────────────────────────────────────
    if show_sma:
        ma_config = [
            ('sma_20',  '#FF9800', 'SMA 20'),
            ('sma_50',  '#2196F3', 'SMA 50'),
            ('sma_200', '#9C27B0', 'SMA 200'),
            ('ema_21',  '#00BCD4', 'EMA 21'),
        ]
        for col, color, name in ma_config:
            if col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df[col],
                    name=name,
                    line=dict(color=color, width=1.5),
                    opacity=0.85,
                ), row=1, col=1)
    
    # ── Bollinger Bands ────────────────────────────────────────────────────
    if show_bb and 'bb_upper' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['bb_upper'],
            name='BB Upper',
            line=dict(color='#1565C0', width=1),
            opacity=0.7,
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['bb_lower'],
            name='BB Lower',
            line=dict(color='#1565C0', width=1),
            fill='tonexty',
            fillcolor='rgba(21, 101, 192, 0.08)',
            opacity=0.7,
        ), row=1, col=1)
    
    # ── Support & Resistance ───────────────────────────────────────────────
    if sr_levels:
        for level in sr_levels.get('support', [])[:3]:
            fig.add_hline(
                y=level, line_dash='dash',
                line_color='#4CAF50', opacity=0.5,
                annotation_text=f'S ₹{level:.0f}',
                annotation_font_color='#4CAF50',
                row=1, col=1
            )
        for level in sr_levels.get('resistance', [])[:3]:
            fig.add_hline(
                y=level, line_dash='dash',
                line_color='#F44336', opacity=0.5,
                annotation_text=f'R ₹{level:.0f}',
                annotation_font_color='#F44336',
                row=1, col=1
            )
    
    # ── AI Forecast ────────────────────────────────────────────────────────
    if forecast:
        color = '#00ff88' if forecast['change_pct'] > 0 else '#ff4444'
        
        fig.add_trace(go.Scatter(
            x=list(forecast['dates']) + list(forecast['dates'][::-1]),
            y=list(forecast['upper']) + list(forecast['lower'][::-1]),
            fill='toself',
            fillcolor='rgba(123,140,222,0.12)',
            line=dict(color='rgba(0,0,0,0)'),
            name='Forecast Range',
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=forecast['dates'],
            y=forecast['prices'],
            name='AI Forecast',
            line=dict(color=color, width=2, dash='dash'),
        ), row=1, col=1)
    
    # ── MACD ──────────────────────────────────────────────────────────────
    if 'macd_line' in df.columns:
        hist_colors = [
            '#26a69a' if v >= 0 else '#ef5350'
            for v in df['macd_histogram'].fillna(0)
        ]
        fig.add_trace(go.Bar(
            x=df.index, y=df['macd_histogram'],
            name='Histogram', marker_color=hist_colors, opacity=0.7,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['macd_line'],
            name='MACD', line=dict(color='#2196F3', width=1.5),
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['macd_signal'],
            name='Signal', line=dict(color='#FF9800', width=1.5),
        ), row=2, col=1)
    
    # ── RSI ───────────────────────────────────────────────────────────────
    if 'rsi' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['rsi'],
            name='RSI', line=dict(color='#E91E63', width=1.5),
            fill='tozeroy', fillcolor='rgba(233,30,99,0.08)',
        ), row=3, col=1)
        fig.add_hline(y=70, line_dash='dash', line_color='red',   opacity=0.4, row=3, col=1)
        fig.add_hline(y=30, line_dash='dash', line_color='green', opacity=0.4, row=3, col=1)
        fig.add_hline(y=50, line_dash='dot',  line_color='gray',  opacity=0.3, row=3, col=1)
    
    # ── Volume ────────────────────────────────────────────────────────────
    vol_colors = [
        '#26a69a' if c >= o else '#ef5350'
        for c, o in zip(df['close'], df['open'])
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df['volume'],
        name='Volume', marker_color=vol_colors, opacity=0.7,
    ), row=4, col=1)
    
    if 'volume_sma20' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['volume_sma20'],
            name='Vol MA20', line=dict(color='#FF9800', width=1.5),
        ), row=4, col=1)
    
    # ── Layout ────────────────────────────────────────────────────────────
    fig.update_layout(
        height=850,
        template='plotly_dark',
        paper_bgcolor='#131722',
        plot_bgcolor='#131722',
        font=dict(color='#D9D9D9'),
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        legend=dict(
            orientation='h', y=1.02, x=0,
            bgcolor='rgba(19,23,34,0.8)',
        ),
        margin=dict(l=50, r=80, t=60, b=40),
    )
    
    for i in range(1, 5):
        fig.update_xaxes(gridcolor='#2a2e39', row=i, col=1)
        fig.update_yaxes(gridcolor='#2a2e39', row=i, col=1)
    
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    
    return fig


def build_score_gauge(score: int) -> go.Figure:
    """Build signal strength gauge"""
    
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = score,
        title = {'text': "Signal Strength", 'font': {'size': 14}},
        gauge = {
            'axis':  {'range': [0, 100]},
            'bar':   {'color': '#7B8CDE', 'thickness': 0.25},
            'steps': [
                {'range': [0, 25],  'color': '#b71c1c'},
                {'range': [25, 40], 'color': '#e53935'},
                {'range': [40, 60], 'color': '#F9A825'},
                {'range': [60, 75], 'color': '#388E3C'},
                {'range': [75, 100],'color': '#1B5E20'},
            ],
            'threshold': {
                'line':      {'color': 'white', 'width': 3},
                'thickness': 0.85,
                'value':     score,
            }
        }
    ))
    fig.update_layout(
        height=220,
        paper_bgcolor='#131722',
        font=dict(color='#D9D9D9'),
        margin=dict(l=20, r=20, t=50, b=10),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/stock-share.png", width=60)
        st.title("Stock AI Analyzer")
        st.caption("NSE / BSE Markets")
        st.divider()
        
        # ── Stock Input ────────────────────────────────────────────────────
        st.subheader("🔍 Select Stock")
        
        tab1, tab2 = st.tabs(["Type Symbol", "Pick from List"])
        
        with tab1:
            symbol = st.text_input(
                "Enter Symbol",
                value="RELIANCE.NS",
                placeholder="e.g. TCS.NS",
                help="NSE: add .NS | BSE: add .BO"
            ).upper().strip()
        
        with tab2:
            popular = {
                "Reliance":    "RELIANCE.NS",
                "TCS":         "TCS.NS",
                "HDFC Bank":   "HDFCBANK.NS",
                "Infosys":     "INFY.NS",
                "ICICI Bank":  "ICICIBANK.NS",
                "SBI":         "SBIN.NS",
                "Bajaj Finance":"BAJFINANCE.NS",
                "Wipro":       "WIPRO.NS",
                "Axis Bank":   "AXISBANK.NS",
                "ITC":         "ITC.NS",
            }
            selected = st.selectbox("Popular Stocks", list(popular.keys()))
            symbol   = popular[selected]
        
        st.divider()
        
        # ── Data Settings ──────────────────────────────────────────────────
        st.subheader("📅 Data Settings")
        period = st.select_slider(
            "Historical Period",
            options=["3mo", "6mo", "1y", "2y", "5y"],
            value="1y"
        )
        
        st.divider()
        
        # ── Chart Settings ─────────────────────────────────────────────────
        st.subheader("📊 Chart Options")
        show_sma  = st.checkbox("Moving Averages (SMA/EMA)", value=True)
        show_bb   = st.checkbox("Bollinger Bands", value=True)
        show_sr   = st.checkbox("Support & Resistance", value=True)
        show_fore = st.checkbox("AI Price Forecast", value=True)
        fore_days = st.slider("Forecast Days", 7, 60, 30, 7)
        
        st.divider()
        
        # ── Analyze Button ─────────────────────────────────────────────────
        analyze = st.button(
            "🚀 Analyze Now",
            type="primary",
            use_container_width=True
        )
        
        st.markdown("""
        <div class="disclaimer">
        ⚠️ <b>Disclaimer:</b> For educational use only.
        Not financial advice. Invest at your own risk.
        Always consult a SEBI-registered advisor.
        </div>
        """, unsafe_allow_html=True)
        
        return {
            'symbol':     symbol,
            'period':     period,
            'show_sma':   show_sma,
            'show_bb':    show_bb,
            'show_sr':    show_sr,
            'show_fore':  show_fore,
            'fore_days':  fore_days,
            'analyze':    analyze,
        }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    cfg = render_sidebar()
    
    # ── Landing Page ───────────────────────────────────────────────────────
    if not cfg['analyze']:
        st.title("📈 Stock AI Analyzer")
        st.subheader("AI-Powered Technical Analysis for Indian Markets")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("📊 **20+ Technical Indicators**\nRSI, MACD, Bollinger Bands, ADX, ATR and more")
        with col2:
            st.info("🕯️ **Pattern Recognition**\nHammer, Engulfing, Doji, 3 White Soldiers and more")
        with col3:
            st.info("🤖 **AI Forecast**\nPrice prediction with confidence intervals")
        
        st.markdown("---")
        st.markdown("""
        ### 🚀 How to Use:
        1. **Enter stock symbol** in sidebar (e.g. `RELIANCE.NS`)
        2. **Choose period** (1 year recommended)
        3. **Click Analyze Now** button
        4. View charts, signals, and recommendations
        
        ### 📌 Symbol Format:
        | Exchange | Format | Example |
        |----------|--------|---------|
        | NSE | SYMBOL.NS | RELIANCE.NS |
        | BSE | SYMBOL.BO | RELIANCE.BO |
        | Index | ^NSEI | ^NSEI (Nifty 50) |
        """)
        return
    
    # ── Run Analysis ───────────────────────────────────────────────────────
    symbol = cfg['symbol']
    if '.' not in symbol and '^' not in symbol:
        symbol += '.NS'
    
    st.title(f"📈 {symbol} — AI Analysis")
    
    progress = st.progress(0, text="Starting analysis...")
    
    # Step 1: Fetch Data
    progress.progress(10, text="📥 Fetching stock data...")
    df = fetch_stock_data(symbol, cfg['period'])
    
    if df is None or df.empty:
        st.error(f"""
        ❌ Could not fetch data for **{symbol}**
        
        **Try these fixes:**
        - Check symbol format: use `RELIANCE.NS` not `RELIANCE`
        - Check internet connection
        - Try a different symbol like `TCS.NS`
        """)
        progress.empty()
        return
    
    info = fetch_stock_info(symbol)
    
    # Step 2: Calculate Indicators
    progress.progress(35, text="📊 Calculating indicators...")
    df = calculate_indicators(df)
    
    # Step 3: Patterns
    progress.progress(55, text="🕯️ Detecting patterns...")
    patterns = detect_patterns(df)
    
    # Step 4: S&R Levels
    progress.progress(65, text="📏 Finding Support & Resistance...")
    sr_levels = find_support_resistance(df) if cfg['show_sr'] else {}
    
    # Step 5: Signal
    progress.progress(75, text="🎯 Generating signal...")
    signal_data = generate_signal(df, patterns)
    
    # Step 6: Forecast
    forecast = None
    if cfg['show_fore']:
        progress.progress(85, text="🤖 Running AI forecast...")
        forecast = simple_forecast(df, cfg['fore_days'])
    
    progress.progress(100, text="✅ Analysis complete!")
    time.sleep(0.5)
    progress.empty()
    
    # ══════════════════════════════════════════════════════════════════════
    # RENDER DASHBOARD
    # ══════════════════════════════════════════════════════════════════════
    
    # ── Stock Header ───────────────────────────────────────────────────────
    current  = float(df['close'].iloc[-1])
    prev     = float(df['close'].iloc[-2])
    chg      = current - prev
    chg_pct  = chg / prev * 100
    chg_color= "green" if chg >= 0 else "red"
    arrow    = "▲" if chg >= 0 else "▼"
    
    st.markdown(f"""
    ### {info.get('name', symbol)}
    ## ₹{current:,.2f} &nbsp; <span style='color:{chg_color}'>{arrow} ₹{abs(chg):.2f} ({chg_pct:+.2f}%)</span>
    """, unsafe_allow_html=True)
    
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sector",    info.get('sector', 'N/A'))
    c2.metric("52W High",  f"₹{info.get('week_52_high', 0):,.0f}")
    c3.metric("52W Low",   f"₹{info.get('week_52_low', 0):,.0f}")
    c4.metric("P/E Ratio", f"{info.get('pe_ratio', 'N/A')}")
    c5.metric("Beta",      f"{info.get('beta', 'N/A')}")
    
    st.divider()
    
    # ── Main Chart ─────────────────────────────────────────────────────────
    fig = build_main_chart(
        df, symbol, sr_levels, forecast,
        show_bb=cfg['show_bb'], show_sma=cfg['show_sma']
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # ── Recommendation + Details ───────────────────────────────────────────
    left, right = st.columns([3, 2])
    
    with left:
        # Signal Box
        st.subheader("🎯 Trading Signal")
        st.markdown(f"""
        <div class="signal-box {signal_data['css']}">
            {signal_data['emoji']} {signal_data['signal']}
            <br><small>Confidence: {signal_data['confidence']:.0f}%</small>
        </div>
        """, unsafe_allow_html=True)
        
        # Trade Parameters
        st.subheader("💰 Trade Parameters")
        
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(f"""
            <div class="metric-box">
            <b>📍 Current Price</b><br>₹{signal_data['entry']:,.2f}<br><br>
            <b>🛑 Stop Loss</b><br>
            <span style='color:#ef5350'>₹{signal_data['stop_loss']:,.2f}</span>
            <small>({abs(signal_data['entry'] - signal_data['stop_loss']) / signal_data['entry'] * 100:.1f}% risk)</small>
            </div>
            """, unsafe_allow_html=True)
        
        with p2:
            st.markdown(f"""
            <div class="metric-box">
            <b>🎯 Target 1</b><br>
            <span style='color:#26a69a'>₹{signal_data['target_1']:,.2f}</span><br><br>
            <b>🎯 Target 2</b><br>
            <span style='color:#26a69a'>₹{signal_data['target_2']:,.2f}</span><br><br>
            <b>🎯 Target 3</b><br>
            <span style='color:#26a69a'>₹{signal_data['target_3']:,.2f}</span>
            </div>
            """, unsafe_allow_html=True)
        
        st.info(f"⚖️ Risk : Reward = 1 : {signal_data['rr_ratio']:.1f}")
        
        # AI Forecast
        if forecast:
            color = '#26a69a' if forecast['change_pct'] > 0 else '#ef5350'
            st.subheader("🤖 AI Price Forecast")
            st.markdown(f"""
            <div class="metric-box">
            <b>Model:</b> Linear Regression (Trend-based)<br>
            <b>Horizon:</b> {cfg['fore_days']} trading days<br>
            <b>Current:</b> ₹{forecast['current_price']:,.2f}<br>
            <b>Predicted:</b>
            <span style='color:{color}'>
            ₹{forecast['predicted_price']:,.2f}
            ({forecast['change_pct']:+.1f}%)
            {forecast['direction']}
            </span>
            </div>
            """, unsafe_allow_html=True)
        
        # Analysis Reasons
        st.subheader("📋 Analysis Breakdown")
        for reason in signal_data['reasons']:
            st.write(reason)
    
    with right:
        # Gauge
        gauge_fig = build_score_gauge(signal_data['score'])
        st.plotly_chart(gauge_fig, use_container_width=True)
        
        # Key Indicator Values
        st.subheader("📊 Key Indicator Values")
        
        latest = df.iloc[-1]
        indicators_display = [
            ("RSI (14)",        "rsi",          "{:.1f}",  lambda v: "🔴 Overbought" if v > 70 else "🟢 Oversold" if v < 30 else "🟡 Neutral"),
            ("MACD",           "macd_line",     "{:.2f}",  lambda v: "🟢 Bullish" if v > 0 else "🔴 Bearish"),
            ("ADX",            "adx",           "{:.1f}",  lambda v: "💪 Strong" if v > 25 else "😴 Weak"),
            ("BB %",           "bb_percent",    "{:.2f}",  lambda v: "🔴 Upper" if v > 0.8 else "🟢 Lower" if v < 0.2 else "🟡 Mid"),
            ("ATR",            "atr",           "₹{:.2f}", lambda v: ""),
            ("Volume Ratio",   "volume_ratio",  "{:.1f}x", lambda v: "📈 High" if v > 1.5 else "📉 Low" if v < 0.7 else ""),
            ("Stoch %K",       "stoch_k",       "{:.1f}",  lambda v: "🔴 OB" if v > 80 else "🟢 OS" if v < 20 else ""),
            ("Volatility",     "volatility",    "{:.1f}%", lambda v: ""),
        ]
        
        for label, col, fmt, interp in indicators_display:
            if col in df.columns and not pd.isna(latest.get(col)):
                val       = float(latest[col])
                formatted = fmt.format(val)
                note      = interp(val)
                st.markdown(f"""
                <div style='display:flex; justify-content:space-between;
                            padding:6px 0; border-bottom:1px solid #2a2e39'>
                    <span style='color:#aaa'>{label}</span>
                    <span><b>{formatted}</b> <small style='color:#888'>{note}</small></span>
                </div>
                """, unsafe_allow_html=True)
        
        # Patterns
        st.subheader("🕯️ Patterns Detected")
        if patterns:
            for name, (direction, emoji) in patterns.items():
                color = '#26a69a' if direction == 'BULLISH' else '#ef5350' if direction == 'BEARISH' else '#FFC107'
                st.markdown(f"""
                <div style='padding:5px 0; color:{color}'>
                {emoji} <b>{name}</b> — {direction}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.write("No significant patterns in latest candle")
        
        # S&R Levels
        if sr_levels:
            st.subheader("📏 Support & Resistance")
            for i, lvl in enumerate(sr_levels.get('resistance', [])[:3], 1):
                dist = (lvl - current) / current * 100
                st.markdown(f"🔴 R{i}: ₹{lvl:,.2f} <small style='color:#888'>(+{dist:.1f}%)</small>", unsafe_allow_html=True)
            
            st.markdown(f"<div style='text-align:center; padding:4px; background:#1e222d; border-radius:5px'>📍 ₹{current:,.2f}</div>", unsafe_allow_html=True)
            
            for i, lvl in enumerate(sr_levels.get('support', [])[:3], 1):
                dist = (current - lvl) / current * 100
                st.markdown(f"🟢 S{i}: ₹{lvl:,.2f} <small style='color:#888'>(-{dist:.1f}%)</small>", unsafe_allow_html=True)
    
    st.divider()
    
    # ── Raw Data Table ─────────────────────────────────────────────────────
    with st.expander("📋 View Raw Data (Last 30 Days)"):
        cols_to_show = ['open', 'high', 'low', 'close', 'volume',
                        'rsi', 'macd_line', 'bb_upper', 'bb_lower', 'atr', 'adx']
        cols_available = [c for c in cols_to_show if c in df.columns]
        st.dataframe(df[cols_available].tail(30).round(2), use_container_width=True)
    
    # ── Disclaimer ─────────────────────────────────────────────────────────
    st.markdown("""
    <div class="disclaimer">
    ⚠️ <b>Important Disclaimer:</b>
    This tool is for <b>educational and informational purposes ONLY</b>.
    It does NOT constitute investment advice or financial recommendations.
    Stock markets are subject to market risks. Past performance does not guarantee future results.
    Please consult a SEBI-registered financial advisor before making any investment decisions.
    The developers are not responsible for any financial losses.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()