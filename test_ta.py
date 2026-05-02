# test_ta.py

import yfinance as yf
import pandas as pd
import numpy as np
import ta
import time

# ── Step 1: Test Internet + yfinance ──────────────────────────────────────────
print("=" * 50)
print("STEP 1: Testing yfinance download...")
print("=" * 50)

def download_with_retry(symbol, period="6mo", max_retries=3):
    """Download stock data with retry logic"""
    
    for attempt in range(max_retries):
        try:
            print(f"  Attempt {attempt + 1}/{max_retries} for {symbol}...")
            
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period)
            
            if df is not None and not df.empty:
                print(f"  ✅ Success! Got {len(df)} rows")
                return df
            else:
                print(f"  ⚠️  Empty dataframe, retrying...")
                time.sleep(2)
                
        except Exception as e:
            print(f"  ❌ Attempt {attempt + 1} failed: {e}")
            time.sleep(3)
    
    return None


# Try multiple symbols (fallback chain)
symbols_to_try = [
    "RELIANCE.NS",
    "TCS.NS", 
    "INFY.NS",
    "AAPL",          # US stock as final fallback test
]

df = None
working_symbol = None

for symbol in symbols_to_try:
    print(f"\nTrying: {symbol}")
    df = download_with_retry(symbol, period="6mo")
    
    if df is not None and not df.empty:
        working_symbol = symbol
        break
    else:
        print(f"  ⏭️  Skipping {symbol}, trying next...")

# ── Step 2: Validate Data ─────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 2: Validating downloaded data...")
print("=" * 50)

if df is None or df.empty:
    print("❌ ALL downloads failed!")
    print("\n🔧 Possible fixes:")
    print("  1. Check internet connection")
    print("  2. Try: pip install yfinance --upgrade")
    print("  3. Try VPN if Yahoo Finance is blocked")
    print("  4. Check if markets are open/closed")
    
    # Create DUMMY data to test TA library works
    print("\n📊 Creating dummy data to test TA library...")
    
    dates = pd.date_range(end=pd.Timestamp.today(), periods=200, freq='B')
    np.random.seed(42)
    
    price = 2800.0
    prices = [price]
    for _ in range(199):
        change = np.random.randn() * 30
        price = max(price + change, 100)
        prices.append(price)
    
    prices = np.array(prices)
    
    df = pd.DataFrame({
        'Open':   prices * (1 + np.random.randn(200) * 0.005),
        'High':   prices * (1 + abs(np.random.randn(200)) * 0.01),
        'Low':    prices * (1 - abs(np.random.randn(200)) * 0.01),
        'Close':  prices,
        'Volume': np.random.randint(1000000, 5000000, 200).astype(float),
    }, index=dates)
    
    working_symbol = "DUMMY_DATA"
    print(f"  ✅ Created {len(df)} rows of dummy data")

else:
    print(f"✅ Using real data for: {working_symbol}")

# ── Step 3: Standardize Columns ───────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 3: Standardizing columns...")
print("=" * 50)

# Fix column names (yfinance sometimes returns MultiIndex)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Lowercase all columns
df.columns = [str(c).lower().strip() for c in df.columns]

# Remove timezone
if df.index.tz is not None:
    df.index = df.index.tz_localize(None)

# Drop NaN rows
df = df.dropna()

print(f"  Columns : {list(df.columns)}")
print(f"  Shape   : {df.shape}")
print(f"  Date Range: {df.index[0].date()} → {df.index[-1].date()}")
print(f"  Latest Close: {df['close'].iloc[-1]:.2f}")

# Validate minimum data
if len(df) < 50:
    print(f"❌ Not enough data: {len(df)} rows (need at least 50)")
    exit(1)

print(f"  ✅ Data looks good!")

# ── Step 4: Test All TA Indicators ────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 4: Testing Technical Indicators...")
print("=" * 50)

close  = df['close']
high   = df['high']
low    = df['low']
volume = df['volume']
open_  = df['open']

results = {}
errors  = {}

# Helper function
def safe_calculate(name, func):
    try:
        result = func()
        last_val = result.dropna().iloc[-1]
        results[name] = round(float(last_val), 4)
        print(f"  ✅ {name:<25} : {results[name]}")
    except Exception as e:
        errors[name] = str(e)
        print(f"  ❌ {name:<25} : FAILED → {e}")

# Moving Averages
print("\n  📊 Moving Averages:")
safe_calculate("SMA 20",   lambda: close.rolling(20).mean())
safe_calculate("SMA 50",   lambda: close.rolling(50).mean())
safe_calculate("EMA 21",   lambda: close.ewm(span=21, adjust=False).mean())

# Momentum
print("\n  📊 Momentum Indicators:")
safe_calculate("RSI 14",   lambda: ta.momentum.RSIIndicator(close, window=14).rsi())
safe_calculate("Stoch %K", lambda: ta.momentum.StochasticOscillator(high, low, close).stoch())
safe_calculate("Stoch %D", lambda: ta.momentum.StochasticOscillator(high, low, close).stoch_signal())

# MACD
print("\n  📊 MACD:")
safe_calculate("MACD Line",      lambda: ta.trend.MACD(close).macd())
safe_calculate("MACD Signal",    lambda: ta.trend.MACD(close).macd_signal())
safe_calculate("MACD Histogram", lambda: ta.trend.MACD(close).macd_diff())

# Volatility
print("\n  📊 Volatility:")
safe_calculate("BB Upper",   lambda: ta.volatility.BollingerBands(close).bollinger_hband())
safe_calculate("BB Middle",  lambda: ta.volatility.BollingerBands(close).bollinger_mavg())
safe_calculate("BB Lower",   lambda: ta.volatility.BollingerBands(close).bollinger_lband())
safe_calculate("BB Width",   lambda: ta.volatility.BollingerBands(close).bollinger_wband())
safe_calculate("ATR 14",     lambda: ta.volatility.AverageTrueRange(high, low, close).average_true_range())

# Trend
print("\n  📊 Trend Indicators:")
safe_calculate("ADX",        lambda: ta.trend.ADXIndicator(high, low, close).adx())
safe_calculate("+DI",        lambda: ta.trend.ADXIndicator(high, low, close).adx_pos())
safe_calculate("-DI",        lambda: ta.trend.ADXIndicator(high, low, close).adx_neg())

# Volume
print("\n  📊 Volume Indicators:")
safe_calculate("OBV",        lambda: ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume())
safe_calculate("MFI",        lambda: ta.volume.MFIIndicator(high, low, close, volume).money_flow_index())
safe_calculate("CMF",        lambda: ta.volume.ChaikinMoneyFlowIndicator(high, low, close, volume).chaikin_money_flow())

# ── Step 5: Summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 5: Summary")
print("=" * 50)

total    = len(results) + len(errors)
passed   = len(results)
failed   = len(errors)

print(f"\n  Symbol  : {working_symbol}")
print(f"  Passed  : {passed}/{total} indicators ✅")
print(f"  Failed  : {failed}/{total} indicators ❌")

if failed == 0:
    print("\n  🎉 ALL TESTS PASSED! Ready to build the project!")
else:
    print(f"\n  ⚠️  {failed} indicator(s) need attention:")
    for name, err in errors.items():
        print(f"     • {name}: {err}")

print("\n" + "=" * 50)

# ── Step 6: Show Sample Data ──────────────────────────────────────────────────
print("\nSample Data (last 5 rows):")
print(df[['open','high','low','close','volume']].tail().round(2).to_string())
print("=" * 50)