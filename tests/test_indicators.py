# tests/test_indicators.py

import pytest
import pandas as pd
import numpy as np
import sys
sys.path.append('..')

from src.technical_analysis.indicators import TechnicalIndicators
from src.technical_analysis.patterns import CandlestickPatterns
from src.signal_engine.signal_generator import SignalGenerator


@pytest.fixture
def sample_df():
    """Create sample OHLCV dataframe for testing"""
    np.random.seed(42)
    dates = pd.date_range('2022-01-01', periods=300, freq='B')
    
    # Generate realistic price data
    close = 1000 * (1 + np.random.randn(300).cumsum() * 0.01)
    close = np.maximum(close, 100)  # Ensure positive
    
    return pd.DataFrame({
        'open': close * (1 + np.random.randn(300) * 0.005),
        'high': close * (1 + abs(np.random.randn(300)) * 0.01),
        'low': close * (1 - abs(np.random.randn(300)) * 0.01),
        'close': close,
        'volume': np.random.randint(100000, 1000000, 300),
    }, index=dates)


class TestTechnicalIndicators:
    
    def test_indicators_calculated(self, sample_df):
        """Test all indicators are calculated without errors"""
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        
        # Check key indicators exist
        assert 'sma_20' in df.columns
        assert 'ema_21' in df.columns
        assert 'rsi_14' in df.columns
        assert 'macd_line' in df.columns
        assert 'bb_upper' in df.columns
        assert 'atr_14' in df.columns
        assert 'adx' in df.columns
    
    def test_rsi_bounds(self, sample_df):
        """RSI should always be between 0 and 100"""
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        
        rsi = df['rsi_14'].dropna()
        assert (rsi >= 0).all(), "RSI should be >= 0"
        assert (rsi <= 100).all(), "RSI should be <= 100"
    
    def test_bb_relationship(self, sample_df):
        """Upper BB should always be >= Lower BB"""
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        
        valid_rows = df.dropna(subset=['bb_upper', 'bb_lower'])
        assert (valid_rows['bb_upper'] >= valid_rows['bb_lower']).all()
    
    def test_ma_periods(self, sample_df):
        """Longer period MAs should have more NaN values"""
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        
        nan_sma20 = df['sma_20'].isna().sum()
        nan_sma50 = df['sma_50'].isna().sum()
        nan_sma200 = df['sma_200'].isna().sum()
        
        assert nan_sma20 < nan_sma50 < nan_sma200


class TestCandlestickPatterns:
    
    def test_patterns_detected(self, sample_df):
        """Test pattern detection runs without errors"""
        ti = TechnicalIndicators(sample_df)
        df_indicators = ti.calculate_all()
        
        cp = CandlestickPatterns(df_indicators)
        df_patterns = cp.detect_all_patterns()
        
        # Check pattern columns exist
        pattern_cols = [col for col in df_patterns.columns if col.startswith('pat_')]
        assert len(pattern_cols) > 0
    
    def test_doji_detection(self):
        """Test Doji detection on known data"""
        # Create a perfect Doji candle
        dates = pd.date_range('2023-01-01', periods=5, freq='B')
        df = pd.DataFrame({
            'open': [100, 100, 100, 100, 100.0],
            'high': [105, 105, 105, 105, 105.0],
            'low': [95, 95, 95, 95, 95.0],
            'close': [105, 95, 100, 100, 100.01],  # Last one is Doji
            'volume': [1000000] * 5
        }, index=dates)
        
        cp = CandlestickPatterns(df)
        patterns = cp.detect_all_patterns()
        
        # The last candle (open≈close) should be detected as Doji
        assert patterns['pat_doji'].iloc[-1] == 1


class TestSignalGenerator:
    
    def test_signal_generation(self, sample_df):
        """Test signal generation pipeline"""
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        
        cp = CandlestickPatterns(df)
        df_patterns = cp.detect_all_patterns()
        pattern_result = cp.get_latest_patterns()
        
        sg = SignalGenerator(df_patterns)
        recommendation = sg.generate_signal(pattern_result=pattern_result)
        
        # Check recommendation structure
        assert recommendation.signal is not None
        assert 0 <= recommendation.confidence <= 100
        assert recommendation.risk_level is not None
        assert recommendation.entry_price > 0
        assert recommendation.stop_loss > 0
        assert len(recommendation.reasoning) > 0
    
    def test_stop_loss_below_entry_for_buy(self, sample_df):
        """For buy signals, stop loss should be below entry"""
        from src.signal_engine.signal_generator import Signal
        
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        sg = SignalGenerator(df)
        rec = sg.generate_signal()
        
        if rec.signal in [Signal.BUY, Signal.STRONG_BUY]:
            assert rec.stop_loss < rec.entry_price, \
                "Stop loss should be below entry for buy signals"
    
    def test_targets_above_entry_for_buy(self, sample_df):
        """For buy signals, targets should be above entry"""
        from src.signal_engine.signal_generator import Signal
        
        ti = TechnicalIndicators(sample_df)
        df = ti.calculate_all()
        sg = SignalGenerator(df)
        rec = sg.generate_signal()
        
        if rec.signal in [Signal.BUY, Signal.STRONG_BUY]:
            assert rec.target_1 > rec.entry_price
            assert rec.target_2 > rec.target_1
            assert rec.target_3 > rec.target_2


if __name__ == "__main__":
    pytest.main([__file__, '-v'])