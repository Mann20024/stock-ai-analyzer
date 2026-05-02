# config/settings.py

from dataclasses import dataclass
from typing import List

@dataclass
class StockConfig:
    """Central configuration for the entire system"""
    
    # ── Data Settings ──────────────────────────────────────────
    DEFAULT_PERIOD: str = "1y"          # 1 month to max
    DEFAULT_INTERVAL: str = "1d"        # 1m, 5m, 15m, 1h, 1d
    MAX_HISTORY_YEARS: int = 5
    
    # ── Technical Analysis Settings ────────────────────────────
    SMA_PERIODS: List[int] = (20, 50, 200)
    EMA_PERIODS: List[int] = (9, 21, 55)
    RSI_PERIOD: int = 14
    RSI_OVERBOUGHT: float = 70.0
    RSI_OVERSOLD: float = 30.0
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9
    BB_PERIOD: int = 20
    BB_STD: float = 2.0
    
    # ── ML Settings ────────────────────────────────────────────
    LSTM_LOOKBACK: int = 60         # Days to look back
    LSTM_FORECAST_DAYS: int = 30    # Days to forecast
    TRAIN_TEST_SPLIT: float = 0.8
    LSTM_EPOCHS: int = 50
    LSTM_BATCH_SIZE: int = 32
    
    # ── Risk Management ────────────────────────────────────────
    MAX_RISK_PERCENT: float = 2.0    # Max 2% risk per trade
    REWARD_RISK_RATIO: float = 3.0   # Minimum 3:1 RR ratio
    STOP_LOSS_ATR_MULT: float = 2.0  # ATR multiplier for SL
    
    # ── Signal Thresholds ──────────────────────────────────────
    STRONG_BUY_THRESHOLD: float = 0.75
    BUY_THRESHOLD: float = 0.60
    SELL_THRESHOLD: float = 0.40
    STRONG_SELL_THRESHOLD: float = 0.25
    
    # ── Popular NSE Stocks ─────────────────────────────────────
    NIFTY50_SYMBOLS: List[str] = (
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
        "HINDUNILVR.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
        "ITC.NS", "AXISBANK.NS", "SBIN.NS", "BAJFINANCE.NS",
        "WIPRO.NS", "HCLTECH.NS", "ASIANPAINT.NS", "MARUTI.NS",
        "TITAN.NS", "SUNPHARMA.NS", "ULTRACEMCO.NS", "NESTLEIND.NS"
    )

config = StockConfig()