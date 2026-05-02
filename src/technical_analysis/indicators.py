# src/technical_analysis/indicators.py

import pandas as pd
import numpy as np
from typing import Tuple
import ta  # Technical Analysis library
import warnings
warnings.filterwarnings('ignore')


class TechnicalIndicators:
    """
    Comprehensive Technical Analysis Indicator Calculator
    Calculates all major indicators used by professional traders
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: DataFrame with OHLCV data (lowercase columns)
        """
        self.df = df.copy()
        self._validate_data()
    
    def _validate_data(self):
        """Validate input dataframe"""
        required = ['open', 'high', 'low', 'close', 'volume']
        missing = [col for col in required if col not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
    
    def calculate_all(self) -> pd.DataFrame:
        """
        Calculate all technical indicators and return enriched DataFrame
        """
        df = self.df.copy()
        
        print("📊 Calculating technical indicators...")
        
        # Moving Averages
        df = self._add_moving_averages(df)
        
        # Momentum Indicators
        df = self._add_rsi(df)
        df = self._add_macd(df)
        df = self._add_stochastic(df)
        
        # Volatility Indicators
        df = self._add_bollinger_bands(df)
        df = self._add_atr(df)
        
        # Volume Indicators
        df = self._add_volume_indicators(df)
        
        # Trend Indicators
        df = self._add_adx(df)
        df = self._add_ichimoku(df)
        
        # Support & Resistance
        df = self._add_pivot_points(df)
        
        print("✅ All indicators calculated successfully")
        return df
    
    # ── Moving Averages ────────────────────────────────────────────────────
    def _add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add SMA and EMA indicators"""
        close = df['close']
        
        # Simple Moving Averages
        for period in [10, 20, 50, 100, 200]:
            df[f'sma_{period}'] = close.rolling(window=period).mean()
        
        # Exponential Moving Averages
        for period in [9, 12, 21, 26, 55, 200]:
            df[f'ema_{period}'] = close.ewm(span=period, adjust=False).mean()
        
        # Weighted Moving Average (20-day)
        weights = np.arange(1, 21)
        df['wma_20'] = close.rolling(20).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True
        )
        
        # Hull Moving Average
        df['hma_20'] = self._hull_moving_average(close, 20)
        
        # Golden/Death Cross signals
        df['golden_cross'] = (
            (df['sma_50'] > df['sma_200']) & 
            (df['sma_50'].shift(1) <= df['sma_200'].shift(1))
        )
        df['death_cross'] = (
            (df['sma_50'] < df['sma_200']) & 
            (df['sma_50'].shift(1) >= df['sma_200'].shift(1))
        )
        
        # Price vs MA relationships (useful for ML)
        df['price_above_sma20'] = (close > df['sma_20']).astype(int)
        df['price_above_sma50'] = (close > df['sma_50']).astype(int)
        df['price_above_sma200'] = (close > df['sma_200']).astype(int)
        
        return df
    
    def _hull_moving_average(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Hull Moving Average"""
        half_period = period // 2
        sqrt_period = int(np.sqrt(period))
        
        wma_half = series.rolling(half_period).apply(
            lambda x: np.dot(x, np.arange(1, half_period+1)) / np.arange(1, half_period+1).sum(),
            raw=True
        )
        wma_full = series.rolling(period).apply(
            lambda x: np.dot(x, np.arange(1, period+1)) / np.arange(1, period+1).sum(),
            raw=True
        )
        
        hull_input = 2 * wma_half - wma_full
        return hull_input.rolling(sqrt_period).apply(
            lambda x: np.dot(x, np.arange(1, sqrt_period+1)) / np.arange(1, sqrt_period+1).sum(),
            raw=True
        )
    
    # ── RSI ────────────────────────────────────────────────────────────────
    def _add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add RSI and related indicators"""
        close = df['close']
        
        # Standard RSI (14-period)
        df['rsi_14'] = ta.momentum.RSIIndicator(close, window=14).rsi()
        
        # Additional RSI periods
        df['rsi_7'] = ta.momentum.RSIIndicator(close, window=7).rsi()
        df['rsi_21'] = ta.momentum.RSIIndicator(close, window=21).rsi()
        
        # RSI signals
        df['rsi_oversold'] = (df['rsi_14'] < 30).astype(int)
        df['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)
        df['rsi_neutral'] = (
            (df['rsi_14'] >= 30) & (df['rsi_14'] <= 70)
        ).astype(int)
        
        # RSI divergence (simplified)
        df['rsi_bullish_div'] = (
            (close < close.shift(5)) & (df['rsi_14'] > df['rsi_14'].shift(5))
        ).astype(int)
        df['rsi_bearish_div'] = (
            (close > close.shift(5)) & (df['rsi_14'] < df['rsi_14'].shift(5))
        ).astype(int)
        
        return df
    
    # ── MACD ───────────────────────────────────────────────────────────────
    def _add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add MACD indicator"""
        close = df['close']
        
        macd_indicator = ta.trend.MACD(
            close,
            window_fast=12,
            window_slow=26,
            window_sign=9
        )
        
        df['macd_line'] = macd_indicator.macd()
        df['macd_signal'] = macd_indicator.macd_signal()
        df['macd_histogram'] = macd_indicator.macd_diff()
        
        # MACD crossover signals
        df['macd_bullish_cross'] = (
            (df['macd_line'] > df['macd_signal']) & 
            (df['macd_line'].shift(1) <= df['macd_signal'].shift(1))
        ).astype(int)
        
        df['macd_bearish_cross'] = (
            (df['macd_line'] < df['macd_signal']) & 
            (df['macd_line'].shift(1) >= df['macd_signal'].shift(1))
        ).astype(int)
        
        # MACD above/below zero line
        df['macd_above_zero'] = (df['macd_line'] > 0).astype(int)
        
        # Histogram momentum
        df['macd_hist_increasing'] = (
            df['macd_histogram'] > df['macd_histogram'].shift(1)
        ).astype(int)
        
        return df
    
    # ── Bollinger Bands ────────────────────────────────────────────────────
    def _add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Bollinger Bands"""
        close = df['close']
        
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        
        df['bb_upper'] = bb.bollinger_hband()
        df['bb_middle'] = bb.bollinger_mavg()
        df['bb_lower'] = bb.bollinger_lband()
        df['bb_width'] = bb.bollinger_wband()
        df['bb_percent'] = bb.bollinger_pband()  # 0 = lower, 1 = upper
        
        # Bollinger Band signals
        df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(20).mean()).astype(int)
        df['price_at_upper_band'] = (close >= df['bb_upper']).astype(int)
        df['price_at_lower_band'] = (close <= df['bb_lower']).astype(int)
        df['price_in_middle'] = (
            (close > df['bb_lower']) & (close < df['bb_upper'])
        ).astype(int)
        
        return df
    
    # ── ATR (Average True Range) ───────────────────────────────────────────
    def _add_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ATR for volatility and stop-loss calculation"""
        atr = ta.volatility.AverageTrueRange(
            df['high'], df['low'], df['close'], window=14
        )
        
        df['atr_14'] = atr.average_true_range()
        df['atr_pct'] = df['atr_14'] / df['close'] * 100  # ATR as % of price
        
        # Volatility regime
        df['high_volatility'] = (
            df['atr_pct'] > df['atr_pct'].rolling(50).mean()
        ).astype(int)
        
        return df
    
    # ── Stochastic ─────────────────────────────────────────────────────────
    def _add_stochastic(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Stochastic Oscillator"""
        stoch = ta.momentum.StochasticOscillator(
            df['high'], df['low'], df['close'],
            window=14, smooth_window=3
        )
        
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # Stochastic signals
        df['stoch_oversold'] = (df['stoch_k'] < 20).astype(int)
        df['stoch_overbought'] = (df['stoch_k'] > 80).astype(int)
        df['stoch_bullish_cross'] = (
            (df['stoch_k'] > df['stoch_d']) & 
            (df['stoch_k'].shift(1) <= df['stoch_d'].shift(1)) &
            (df['stoch_k'] < 30)
        ).astype(int)
        
        return df
    
    # ── ADX (Average Directional Index) ────────────────────────────────────
    def _add_adx(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ADX for trend strength"""
        adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
        
        df['adx'] = adx.adx()
        df['adx_pos'] = adx.adx_pos()  # +DI
        df['adx_neg'] = adx.adx_neg()  # -DI
        
        # Trend strength interpretation
        df['strong_trend'] = (df['adx'] > 25).astype(int)
        df['very_strong_trend'] = (df['adx'] > 50).astype(int)
        df['trending_up'] = (
            (df['adx'] > 25) & (df['adx_pos'] > df['adx_neg'])
        ).astype(int)
        df['trending_down'] = (
            (df['adx'] > 25) & (df['adx_neg'] > df['adx_pos'])
        ).astype(int)
        
        return df
    
    # ── Ichimoku Cloud ─────────────────────────────────────────────────────
    def _add_ichimoku(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Ichimoku Cloud components"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        # Tenkan-sen (Conversion Line) - 9 period
        df['ich_tenkan'] = (
            high.rolling(9).max() + low.rolling(9).min()
        ) / 2
        
        # Kijun-sen (Base Line) - 26 period
        df['ich_kijun'] = (
            high.rolling(26).max() + low.rolling(26).min()
        ) / 2
        
        # Senkou Span A (Leading Span A) - plotted 26 periods ahead
        df['ich_span_a'] = (
            (df['ich_tenkan'] + df['ich_kijun']) / 2
        ).shift(26)
        
        # Senkou Span B (Leading Span B) - plotted 26 periods ahead
        df['ich_span_b'] = (
            (high.rolling(52).max() + low.rolling(52).min()) / 2
        ).shift(26)
        
        # Chikou Span (Lagging Span) - close shifted back 26
        df['ich_chikou'] = close.shift(-26)
        
        # Cloud signals
        df['above_cloud'] = (
            (close > df['ich_span_a']) & (close > df['ich_span_b'])
        ).astype(int)
        df['below_cloud'] = (
            (close < df['ich_span_a']) & (close < df['ich_span_b'])
        ).astype(int)
        df['bullish_cloud'] = (df['ich_span_a'] > df['ich_span_b']).astype(int)
        
        return df
    
    # ── Volume Indicators ──────────────────────────────────────────────────
    def _add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based indicators"""
        close = df['close']
        volume = df['volume']
        
        # On-Balance Volume
        df['obv'] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        
        # Volume SMA
        df['volume_sma_20'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / df['volume_sma_20']
        
        # VWAP (Volume Weighted Average Price)
        df['vwap'] = (
            (df['high'] + df['low'] + df['close']) / 3 * df['volume']
        ).cumsum() / df['volume'].cumsum()
        
        # Money Flow Index
        df['mfi'] = ta.volume.MFIIndicator(
            df['high'], df['low'], close, volume, window=14
        ).money_flow_index()
        
        # Chaikin Money Flow
        df['cmf'] = ta.volume.ChaikinMoneyFlowIndicator(
            df['high'], df['low'], close, volume, window=20
        ).chaikin_money_flow()
        
        # Volume signals
        df['high_volume'] = (df['volume_ratio'] > 1.5).astype(int)
        df['volume_price_confirm'] = (
            (df['volume_ratio'] > 1.2) & 
            (close > close.shift(1))
        ).astype(int)
        
        return df
    
    # ── Pivot Points ───────────────────────────────────────────────────────
    def _add_pivot_points(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add classic pivot points for S&R levels"""
        # Use previous day's data for pivot calculations
        prev_high = df['high'].shift(1)
        prev_low = df['low'].shift(1)
        prev_close = df['close'].shift(1)
        
        # Classic Pivot Point
        df['pivot'] = (prev_high + prev_low + prev_close) / 3
        
        # Resistance levels
        df['r1'] = 2 * df['pivot'] - prev_low
        df['r2'] = df['pivot'] + (prev_high - prev_low)
        df['r3'] = prev_high + 2 * (df['pivot'] - prev_low)
        
        # Support levels
        df['s1'] = 2 * df['pivot'] - prev_high
        df['s2'] = df['pivot'] - (prev_high - prev_low)
        df['s3'] = prev_low - 2 * (prev_high - df['pivot'])
        
        return df