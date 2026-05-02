# src/technical_analysis/patterns.py

import pandas as pd
import numpy as np
from typing import Dict


class CandlestickPatterns:
    """
    Recognizes major candlestick patterns used in Indian markets
    Returns pattern signals for integration with recommendation engine
    """
    
    # Pattern strength (bullish: +1, bearish: -1, neutral: 0)
    PATTERN_WEIGHTS = {
        'doji': 0,
        'hammer': 1,
        'hanging_man': -1,
        'shooting_star': -1,
        'inverted_hammer': 1,
        'bullish_engulfing': 2,
        'bearish_engulfing': -2,
        'morning_star': 2,
        'evening_star': -2,
        'bullish_harami': 1,
        'bearish_harami': -1,
        'three_white_soldiers': 2,
        'three_black_crows': -2,
        'piercing_line': 1,
        'dark_cloud_cover': -1,
    }
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._precompute_components()
    
    def _precompute_components(self):
        """Pre-compute candle components for pattern detection"""
        o, h, l, c = (
            self.df['open'], self.df['high'],
            self.df['low'], self.df['close']
        )
        
        self.body = c - o                                    # Body size (+ = bullish)
        self.body_size = abs(self.body)                      # Absolute body size
        self.upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
        self.lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l
        self.total_range = h - l
        
        # Candle type
        self.is_bullish = self.body > 0
        self.is_bearish = self.body < 0
        
        # Body ratio to total range
        self.body_ratio = self.body_size / self.total_range.replace(0, np.nan)
        
        # Previous candle references
        self.prev_body = self.body.shift(1)
        self.prev_close = self.df['close'].shift(1)
        self.prev_open = self.df['open'].shift(1)
    
    def detect_all_patterns(self) -> pd.DataFrame:
        """Detect all candlestick patterns and add to DataFrame"""
        df = self.df.copy()
        
        patterns = {
            'doji': self._detect_doji(),
            'hammer': self._detect_hammer(),
            'hanging_man': self._detect_hanging_man(),
            'shooting_star': self._detect_shooting_star(),
            'inverted_hammer': self._detect_inverted_hammer(),
            'bullish_engulfing': self._detect_bullish_engulfing(),
            'bearish_engulfing': self._detect_bearish_engulfing(),
            'morning_star': self._detect_morning_star(),
            'evening_star': self._detect_evening_star(),
            'bullish_harami': self._detect_bullish_harami(),
            'bearish_harami': self._detect_bearish_harami(),
            'three_white_soldiers': self._detect_three_white_soldiers(),
            'three_black_crows': self._detect_three_black_crows(),
        }
        
        for pattern_name, pattern_series in patterns.items():
            df[f'pat_{pattern_name}'] = pattern_series.astype(int)
        
        # Composite pattern score
        df['pattern_score'] = sum(
            df[f'pat_{name}'] * weight
            for name, weight in self.PATTERN_WEIGHTS.items()
            if f'pat_{name}' in df.columns
        )
        
        # Pattern direction
        df['pattern_bullish'] = (df['pattern_score'] > 0).astype(int)
        df['pattern_bearish'] = (df['pattern_score'] < 0).astype(int)
        
        return df
    
    def _detect_doji(self) -> pd.Series:
        """
        Doji: Open ≈ Close (body very small relative to range)
        Signals: Indecision / potential reversal
        """
        return (self.body_ratio < 0.1) & (self.total_range > 0)
    
    def _detect_hammer(self) -> pd.Series:
        """
        Hammer: Small body at top, long lower shadow, appears in downtrend
        Signals: Bullish reversal
        """
        small_body = self.body_ratio < 0.35
        long_lower = self.lower_shadow >= 2 * self.body_size
        small_upper = self.upper_shadow <= self.body_size * 0.5
        in_downtrend = self.df['close'].shift(1) < self.df['close'].shift(5)
        
        return small_body & long_lower & small_upper & in_downtrend
    
    def _detect_hanging_man(self) -> pd.Series:
        """
        Hanging Man: Same shape as hammer but in uptrend
        Signals: Bearish reversal
        """
        small_body = self.body_ratio < 0.35
        long_lower = self.lower_shadow >= 2 * self.body_size
        small_upper = self.upper_shadow <= self.body_size * 0.5
        in_uptrend = self.df['close'].shift(1) > self.df['close'].shift(5)
        
        return small_body & long_lower & small_upper & in_uptrend
    
    def _detect_shooting_star(self) -> pd.Series:
        """
        Shooting Star: Small body at bottom, long upper shadow, in uptrend
        Signals: Bearish reversal
        """
        small_body = self.body_ratio < 0.35
        long_upper = self.upper_shadow >= 2 * self.body_size
        small_lower = self.lower_shadow <= self.body_size * 0.5
        in_uptrend = self.df['close'].shift(1) > self.df['close'].shift(5)
        
        return small_body & long_upper & small_lower & in_uptrend
    
    def _detect_inverted_hammer(self) -> pd.Series:
        """
        Inverted Hammer: Same as shooting star but in downtrend
        Signals: Bullish reversal
        """
        small_body = self.body_ratio < 0.35
        long_upper = self.upper_shadow >= 2 * self.body_size
        small_lower = self.lower_shadow <= self.body_size * 0.5
        in_downtrend = self.df['close'].shift(1) < self.df['close'].shift(5)
        
        return small_body & long_upper & small_lower & in_downtrend
    
    def _detect_bullish_engulfing(self) -> pd.Series:
        """
        Bullish Engulfing: Bearish candle followed by larger bullish candle
        Signals: Strong bullish reversal
        """
        return (
            self.is_bearish.shift(1) &    # Previous bearish
            self.is_bullish &              # Current bullish
            (self.df['open'] < self.df['close'].shift(1)) &   # Open below prev close
            (self.df['close'] > self.df['open'].shift(1))     # Close above prev open
        )
    
    def _detect_bearish_engulfing(self) -> pd.Series:
        """
        Bearish Engulfing: Bullish candle followed by larger bearish candle
        Signals: Strong bearish reversal
        """
        return (
            self.is_bullish.shift(1) &     # Previous bullish
            self.is_bearish &              # Current bearish
            (self.df['open'] > self.df['close'].shift(1)) &   # Open above prev close
            (self.df['close'] < self.df['open'].shift(1))     # Close below prev open
        )
    
    def _detect_morning_star(self) -> pd.Series:
        """
        Morning Star: 3-candle bullish reversal pattern
        Signals: Strong bullish reversal
        """
        # Candle 1: Large bearish
        c1_bearish = self.is_bearish.shift(2) & (self.body_ratio.shift(2) > 0.5)
        
        # Candle 2: Small body (star) gapping down
        c2_small = self.body_ratio.shift(1) < 0.3
        c2_gap_down = self.df['high'].shift(1) < self.df['close'].shift(2)
        
        # Candle 3: Bullish, closes into candle 1 body
        c3_bullish = self.is_bullish
        c3_closes_up = self.df['close'] > (
            self.df['open'].shift(2) + self.df['close'].shift(2)
        ) / 2
        
        return c1_bearish & c2_small & c3_bullish & c3_closes_up
    
    def _detect_evening_star(self) -> pd.Series:
        """
        Evening Star: 3-candle bearish reversal pattern
        Signals: Strong bearish reversal
        """
        c1_bullish = self.is_bullish.shift(2) & (self.body_ratio.shift(2) > 0.5)
        c2_small = self.body_ratio.shift(1) < 0.3
        c3_bearish = self.is_bearish
        c3_closes_down = self.df['close'] < (
            self.df['open'].shift(2) + self.df['close'].shift(2)
        ) / 2
        
        return c1_bullish & c2_small & c3_bearish & c3_closes_down
    
    def _detect_bullish_harami(self) -> pd.Series:
        """Bullish Harami: Large bearish candle contains small bullish candle"""
        return (
            self.is_bearish.shift(1) &
            self.is_bullish &
            (self.df['open'] > self.df['close'].shift(1)) &
            (self.df['close'] < self.df['open'].shift(1)) &
            (self.body_size < self.body_size.shift(1))
        )
    
    def _detect_bearish_harami(self) -> pd.Series:
        """Bearish Harami: Large bullish candle contains small bearish candle"""
        return (
            self.is_bullish.shift(1) &
            self.is_bearish &
            (self.df['open'] < self.df['close'].shift(1)) &
            (self.df['close'] > self.df['open'].shift(1)) &
            (self.body_size < self.body_size.shift(1))
        )
    
    def _detect_three_white_soldiers(self) -> pd.Series:
        """Three White Soldiers: Three consecutive bullish candles"""
        return (
            self.is_bullish &
            self.is_bullish.shift(1) &
            self.is_bullish.shift(2) &
            (self.df['open'] > self.df['open'].shift(1)) &
            (self.df['open'].shift(1) > self.df['open'].shift(2)) &
            (self.body_ratio > 0.5) &
            (self.body_ratio.shift(1) > 0.5)
        )
    
    def _detect_three_black_crows(self) -> pd.Series:
        """Three Black Crows: Three consecutive bearish candles"""
        return (
            self.is_bearish &
            self.is_bearish.shift(1) &
            self.is_bearish.shift(2) &
            (self.df['open'] < self.df['open'].shift(1)) &
            (self.df['open'].shift(1) < self.df['open'].shift(2)) &
            (self.body_ratio > 0.5) &
            (self.body_ratio.shift(1) > 0.5)
        )
    
    def get_latest_patterns(self) -> Dict:
        """Get patterns detected in the most recent candle"""
        df = self.detect_all_patterns()
        latest = df.iloc[-1]
        
        detected = {}
        for col in df.columns:
            if col.startswith('pat_') and latest[col] == 1:
                pattern_name = col.replace('pat_', '')
                detected[pattern_name] = {
                    'detected': True,
                    'weight': self.PATTERN_WEIGHTS.get(pattern_name, 0),
                    'direction': 'BULLISH' if self.PATTERN_WEIGHTS.get(pattern_name, 0) > 0 
                                else 'BEARISH' if self.PATTERN_WEIGHTS.get(pattern_name, 0) < 0 
                                else 'NEUTRAL'
                }
        
        return {
            'patterns': detected,
            'pattern_score': float(latest.get('pattern_score', 0)),
            'overall_signal': (
                'BULLISH' if latest.get('pattern_score', 0) > 0 
                else 'BEARISH' if latest.get('pattern_score', 0) < 0 
                else 'NEUTRAL'
            )
        }


# ── Support & Resistance Calculator ───────────────────────────────────────────
class SupportResistance:
    """Identify key support and resistance levels using multiple methods"""
    
    def __init__(self, df: pd.DataFrame, window: int = 20):
        self.df = df.copy()
        self.window = window
    
    def find_levels(self, n_levels: int = 5) -> Dict:
        """Find key S&R levels using multiple methods"""
        levels = {}
        
        # Method 1: Swing Highs and Lows
        swing_levels = self._find_swing_levels()
        
        # Method 2: Volume Profile (Price levels with high volume)
        volume_levels = self._find_volume_nodes()
        
        # Method 3: Round Numbers (psychological levels)
        round_levels = self._find_round_numbers()
        
        # Combine and cluster nearby levels
        all_levels = swing_levels + volume_levels + round_levels
        clustered = self._cluster_levels(all_levels)
        
        current_price = self.df['close'].iloc[-1]
        
        # Separate into support and resistance
        support = sorted(
            [l for l in clustered if l < current_price], reverse=True
        )[:n_levels]
        
        resistance = sorted(
            [l for l in clustered if l > current_price]
        )[:n_levels]
        
        return {
            'current_price': current_price,
            'support': support,
            'resistance': resistance,
            'nearest_support': support[0] if support else None,
            'nearest_resistance': resistance[0] if resistance else None,
        }
    
    def _find_swing_levels(self) -> list:
        """Find swing highs and lows"""
        levels = []
        window = self.window
        
        for i in range(window, len(self.df) - window):
            high_slice = self.df['high'].iloc[i-window:i+window+1]
            low_slice = self.df['low'].iloc[i-window:i+window+1]
            
            # Swing high
            if self.df['high'].iloc[i] == high_slice.max():
                levels.append(float(self.df['high'].iloc[i]))
            
            # Swing low
            if self.df['low'].iloc[i] == low_slice.min():
                levels.append(float(self.df['low'].iloc[i]))
        
        return levels
    
    def _find_volume_nodes(self) -> list:
        """Find price levels with high volume (Volume Profile approximation)"""
        # Create price bins
        price_range = self.df['close'].max() - self.df['close'].min()
        n_bins = 50
        bin_size = price_range / n_bins
        
        volume_by_price = {}
        for _, row in self.df.iterrows():
            price_bin = round(row['close'] / bin_size) * bin_size
            volume_by_price[price_bin] = (
                volume_by_price.get(price_bin, 0) + row['volume']
            )
        
        # Get top volume levels
        sorted_levels = sorted(
            volume_by_price.items(), key=lambda x: x[1], reverse=True
        )
        return [level for level, _ in sorted_levels[:10]]
    
    def _find_round_numbers(self) -> list:
        """Find psychological round number levels near current price"""
        current = self.df['close'].iloc[-1]
        
        # Determine rounding interval based on price
        if current > 10000:
            interval = 500
        elif current > 1000:
            interval = 100
        elif current > 100:
            interval = 10
        else:
            interval = 5
        
        base = round(current / interval) * interval
        return [base + i * interval for i in range(-5, 6)]
    
    def _cluster_levels(self, levels: list, tolerance_pct: float = 0.5) -> list:
        """Cluster nearby price levels to avoid duplicates"""
        if not levels:
            return []
        
        levels = sorted(set(levels))
        clustered = [levels[0]]
        
        for level in levels[1:]:
            tolerance = clustered[-1] * tolerance_pct / 100
            if level - clustered[-1] > tolerance:
                clustered.append(level)
            else:
                # Merge: take average
                clustered[-1] = (clustered[-1] + level) / 2
        
        return clustered