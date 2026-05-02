# src/data_ingestion/yahoo_fetcher.py

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YahooFinanceFetcher:
    """
    Fetches stock data from Yahoo Finance for NSE/BSE stocks
    
    NSE stocks: append .NS  (e.g., RELIANCE.NS)
    BSE stocks: append .BO  (e.g., RELIANCE.BO)
    """
    
    def __init__(self):
        self.session_cache: Dict[str, pd.DataFrame] = {}
    
    def fetch_stock_data(
        self,
        symbol: str,
        period: str = "1y",
        interval: str = "1d",
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a stock
        
        Args:
            symbol: Stock ticker (e.g., 'RELIANCE.NS')
            period: Data period ('1d','5d','1mo','3mo','6mo','1y','2y','5y','max')
            interval: Data interval ('1m','2m','5m','15m','30m','60m','1h','1d','1wk','1mo')
            use_cache: Whether to use cached data
            
        Returns:
            DataFrame with OHLCV data and additional columns
        """
        cache_key = f"{symbol}_{period}_{interval}"
        
        if use_cache and cache_key in self.session_cache:
            logger.info(f"Returning cached data for {symbol}")
            return self.session_cache[cache_key]
        
        try:
            logger.info(f"Fetching data for {symbol}...")
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                raise ValueError(f"No data found for symbol: {symbol}")
            
            # Clean and standardize column names
            df = self._clean_dataframe(df, symbol)
            
            # Cache the result
            self.session_cache[cache_key] = df
            
            logger.info(f"✅ Fetched {len(df)} rows for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"❌ Error fetching {symbol}: {str(e)}")
            raise
    
    def fetch_multiple_stocks(
        self,
        symbols: list,
        period: str = "1y",
        interval: str = "1d"
    ) -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple stocks"""
        stock_data = {}
        
        for symbol in symbols:
            try:
                stock_data[symbol] = self.fetch_stock_data(
                    symbol, period, interval
                )
            except Exception as e:
                logger.warning(f"Skipping {symbol}: {e}")
                continue
        
        return stock_data
    
    def fetch_stock_info(self, symbol: str) -> Dict:
        """Fetch fundamental information about the stock"""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            return {
                "name": info.get("longName", symbol),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "market_cap": info.get("marketCap", 0),
                "pe_ratio": info.get("trailingPE", None),
                "pb_ratio": info.get("priceToBook", None),
                "dividend_yield": info.get("dividendYield", 0),
                "52_week_high": info.get("fiftyTwoWeekHigh", 0),
                "52_week_low": info.get("fiftyTwoWeekLow", 0),
                "avg_volume": info.get("averageVolume", 0),
                "beta": info.get("beta", None),
                "eps": info.get("trailingEps", None),
                "currency": info.get("currency", "INR"),
            }
        except Exception as e:
            logger.error(f"Error fetching info for {symbol}: {e}")
            return {}
    
    def _clean_dataframe(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Clean and standardize the dataframe"""
        # Standardize column names
        df.columns = [col.lower() for col in df.columns]
        
        # Ensure we have required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Remove timezone info for consistency
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        
        # Add symbol column
        df['symbol'] = symbol
        
        # Add basic derived columns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['price_range'] = df['high'] - df['low']
        df['body_size'] = abs(df['close'] - df['open'])
        
        # Remove NaN rows at the start
        df = df.dropna(subset=['close'])
        
        return df


# ── NSE Direct Fetcher ─────────────────────────────────────────────────────
class NSEFetcher:
    """
    Fetches data directly from NSE India website
    Uses free NSE API endpoints
    """
    
    BASE_URL = "https://www.nseindia.com"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
    }
    
    def __init__(self):
        import requests
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self._initialize_session()
    
    def _initialize_session(self):
        """Initialize NSE session with cookies"""
        try:
            self.session.get(self.BASE_URL, timeout=10)
        except Exception as e:
            logger.warning(f"NSE session init warning: {e}")
    
    def get_quote(self, symbol: str) -> Dict:
        """Get current quote for a symbol"""
        try:
            url = f"{self.BASE_URL}/api/quote-equity?symbol={symbol}"
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                price_info = data.get('priceInfo', {})
                
                return {
                    "symbol": symbol,
                    "last_price": price_info.get('lastPrice', 0),
                    "change": price_info.get('change', 0),
                    "pct_change": price_info.get('pChange', 0),
                    "open": price_info.get('open', 0),
                    "high": price_info.get('intraDayHighLow', {}).get('max', 0),
                    "low": price_info.get('intraDayHighLow', {}).get('min', 0),
                    "prev_close": price_info.get('previousClose', 0),
                    "volume": data.get('marketDeptOrderBook', {}).get('totalTradedVolume', 0),
                }
        except Exception as e:
            logger.error(f"Error fetching NSE quote for {symbol}: {e}")
            return {}
    
    def get_nifty50_stocks(self) -> pd.DataFrame:
        """Fetch current Nifty 50 constituents"""
        try:
            url = f"{self.BASE_URL}/api/equity-stockIndices?index=NIFTY%2050"
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                stocks = data.get('data', [])
                return pd.DataFrame(stocks)
        except Exception as e:
            logger.error(f"Error fetching Nifty 50 data: {e}")
            return pd.DataFrame()