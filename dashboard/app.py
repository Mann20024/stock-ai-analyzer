# dashboard/app.py
# Complete Stock AI Analyzer - Full Updated Code
# ══════════════════════════════════════════════════════════════════════════════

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

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG (Must be first Streamlit command)
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="📈 Stock AI Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0e1117; }
    
    /* Signal boxes */
    .signal-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5em;
        font-weight: bold;
        margin: 10px 0;
        letter-spacing: 1px;
    }
    .strong-buy  { background: #0d3320; color: #00ff88; border: 2px solid #00ff88; }
    .buy         { background: #1b5e20; color: #4CAF50; border: 2px solid #4CAF50; }
    .hold        { background: #4a3800; color: #FFC107; border: 2px solid #FFC107; }
    .sell        { background: #5c1010; color: #F44336; border: 2px solid #F44336; }
    .strong-sell { background: #3e0000; color: #ff1744; border: 2px solid #ff1744; }

    /* Metric boxes */
    .metric-box {
        background: #1e222d;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #7B8CDE;
        margin: 8px 0;
        line-height: 1.8;
    }

    /* Info box */
    .info-box {
        background: #1e222d;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 6px 0;
        font-size: 0.9em;
    }

    /* Selected symbol display */
    .symbol-display {
        background: #1e222d;
        padding: 12px;
        border-radius: 10px;
        border: 1px solid #7B8CDE;
        text-align: center;
        margin: 8px 0;
    }

    /* Disclaimer */
    .disclaimer {
        background: #2a1f00;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #FF9800;
        color: #aaa;
        font-size: 0.78em;
        margin-top: 10px;
    }

    /* Indicator row */
    .indicator-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 0;
        border-bottom: 1px solid #2a2e39;
        font-size: 0.92em;
    }

    /* Hide streamlit default elements */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# COMPLETE STOCK LIST (NSE + BSE + INDICES)
# ══════════════════════════════════════════════════════════════════════════════

ALL_STOCKS = {
    # ── Nifty 50 ──────────────────────────────────────────────────────────
    "Reliance Industries":          "RELIANCE.NS",
    "Tata Consultancy Services":    "TCS.NS",
    "HDFC Bank":                    "HDFCBANK.NS",
    "Infosys":                      "INFY.NS",
    "ICICI Bank":                   "ICICIBANK.NS",
    "State Bank of India":          "SBIN.NS",
    "Bajaj Finance":                "BAJFINANCE.NS",
    "Wipro":                        "WIPRO.NS",
    "Axis Bank":                    "AXISBANK.NS",
    "ITC":                          "ITC.NS",
    "Kotak Mahindra Bank":          "KOTAKBANK.NS",
    "Bharti Airtel":                "BHARTIARTL.NS",
    "HCL Technologies":             "HCLTECH.NS",
    "Asian Paints":                 "ASIANPAINT.NS",
    "Maruti Suzuki":                "MARUTI.NS",
    "Titan Company":                "TITAN.NS",
    "Sun Pharmaceutical":           "SUNPHARMA.NS",
    "UltraTech Cement":             "ULTRACEMCO.NS",
    "Nestle India":                 "NESTLEIND.NS",
    "Hindustan Unilever":           "HINDUNILVR.NS",
    "Tata Motors":                  "TATAMOTORS.NS",
    "Tech Mahindra":                "TECHM.NS",
    "JSW Steel":                    "JSWSTEEL.NS",
    "Tata Steel":                   "TATASTEEL.NS",
    "Power Grid Corporation":       "POWERGRID.NS",
    "NTPC":                         "NTPC.NS",
    "IndusInd Bank":                "INDUSINDBK.NS",
    "Bajaj Finserv":                "BAJAJFINSV.NS",
    "Bajaj Auto":                   "BAJAJ-AUTO.NS",
    "Dr Reddys Laboratories":       "DRREDDY.NS",
    "Cipla":                        "CIPLA.NS",
    "Divis Laboratories":           "DIVISLAB.NS",
    "Eicher Motors":                "EICHERMOT.NS",
    "Hindalco Industries":          "HINDALCO.NS",
    "Hero MotoCorp":                "HEROMOTOCO.NS",
    "Britannia Industries":         "BRITANNIA.NS",
    "Shree Cement":                 "SHREECEM.NS",
    "Grasim Industries":            "GRASIM.NS",
    "Apollo Hospitals":             "APOLLOHOSP.NS",
    "Adani Ports":                  "ADANIPORTS.NS",
    "Coal India":                   "COALINDIA.NS",
    "Oil and Natural Gas Corp":     "ONGC.NS",
    "Tata Consumer Products":       "TATACONSUM.NS",
    "UPL":                          "UPL.NS",
    "SBI Life Insurance":           "SBILIFE.NS",
    "HDFC Life Insurance":          "HDFCLIFE.NS",
    "Mahindra and Mahindra":        "M&M.NS",
    "LTIMindtree":                  "LTIM.NS",

    # ── Nifty Next 50 ─────────────────────────────────────────────────────
    "Adani Enterprises":            "ADANIENT.NS",
    "Adani Green Energy":           "ADANIGREEN.NS",
    "Adani Total Gas":              "ATGL.NS",
    "Ambuja Cements":               "AMBUJACEMENT.NS",
    "Avenue Supermarts DMart":      "DMART.NS",
    "Bandhan Bank":                 "BANDHANBNK.NS",
    "Bank of Baroda":               "BANKBARODA.NS",
    "Berger Paints":                "BERGEPAINT.NS",
    "Biocon":                       "BIOCON.NS",
    "Bosch":                        "BOSCHLTD.NS",
    "Colgate Palmolive":            "COLPAL.NS",
    "Container Corporation":        "CONCOR.NS",
    "Dabur India":                  "DABUR.NS",
    "DLF":                          "DLF.NS",
    "Federal Bank":                 "FEDERALBNK.NS",
    "Godrej Consumer Products":     "GODREJCP.NS",
    "Godrej Properties":            "GODREJPROP.NS",
    "Gujarat Gas":                  "GUJGASLTD.NS",
    "Havells India":                "HAVELLS.NS",
    "HDFC Asset Management":        "HDFCAMC.NS",
    "Indian Oil Corporation":       "IOC.NS",
    "Info Edge Naukri":             "NAUKRI.NS",
    "Interglobe Aviation IndiGo":   "INDIGO.NS",
    "Jindal Steel and Power":       "JINDALSTEL.NS",
    "Jubilant FoodWorks":           "JUBLFOOD.NS",
    "LIC Housing Finance":          "LICHSGFIN.NS",
    "Lupin":                        "LUPIN.NS",
    "Marico":                       "MARICO.NS",
    "Muthoot Finance":              "MUTHOOTFIN.NS",
    "Page Industries":              "PAGEIND.NS",
    "Petronet LNG":                 "PETRONET.NS",
    "PI Industries":                "PIIND.NS",
    "Pidilite Industries":          "PIDILITIND.NS",
    "Punjab National Bank":         "PNB.NS",
    "Siemens":                      "SIEMENS.NS",
    "SRF":                          "SRF.NS",
    "Tata Communications":          "TATACOMM.NS",
    "Tata Power":                   "TATAPOWER.NS",
    "Torrent Pharmaceuticals":      "TORNTPHARM.NS",
    "Voltas":                       "VOLTAS.NS",
    "Zomato":                       "ZOMATO.NS",

    # ── Midcap Stocks ─────────────────────────────────────────────────────
    "Aarti Industries":             "AARTIIND.NS",
    "Astral":                       "ASTRAL.NS",
    "Balkrishna Industries":        "BALKRISIND.NS",
    "Bata India":                   "BATAINDIA.NS",
    "BSE Limited":                  "BSE.NS",
    "Canara Bank":                  "CANBK.NS",
    "Castrol India":                "CASTROLIND.NS",
    "Ceat":                         "CEATLTD.NS",
    "Coforge":                      "COFORGE.NS",
    "Crompton Greaves Consumer":    "CROMPTON.NS",
    "CG Power":                     "CGPOWER.NS",
    "Deepak Nitrite":               "DEEPAKNTR.NS",
    "Dixon Technologies":           "DIXON.NS",
    "Escorts Kubota":               "ESCORTS.NS",
    "Exide Industries":             "EXIDEIND.NS",
    "FSN E-Commerce Nykaa":         "NYKAA.NS",
    "GMR Airports":                 "GMRAIRPORT.NS",
    "Granules India":               "GRANULES.NS",
    "Gujarat Fluorochemicals":      "FLUOROCHEM.NS",
    "Hindustan Aeronautics HAL":    "HAL.NS",
    "Hindustan Petroleum":          "HINDPETRO.NS",
    "IDFC First Bank":              "IDFCFIRSTB.NS",
    "Indian Hotels Taj":            "INDHOTEL.NS",
    "Indraprastha Gas":             "IGL.NS",
    "Ipca Laboratories":            "IPCALAB.NS",
    "KEI Industries":               "KEI.NS",
    "Laurus Labs":                  "LAURUSLABS.NS",
    "Max Healthcare":               "MAXHEALTH.NS",
    "MRF":                          "MRF.NS",
    "Navin Fluorine":               "NAVINFLUOR.NS",
    "Oberoi Realty":                "OBEROIRLTY.NS",
    "Oil India":                    "OIL.NS",
    "Persistent Systems":           "PERSISTENT.NS",
    "Phoenix Mills":                "PHOENIXLTD.NS",
    "Polycab India":                "POLYCAB.NS",
    "Solar Industries":             "SOLARINDS.NS",
    "Sona BLW Precision":           "SONACOMS.NS",
    "Star Health Insurance":        "STARHEALTH.NS",
    "Supreme Industries":           "SUPREMEIND.NS",
    "Suzlon Energy":                "SUZLON.NS",
    "Tata Elxsi":                   "TATAELXSI.NS",
    "Thermax":                      "THERMAX.NS",
    "Tube Investments":             "TIINDIA.NS",
    "Union Bank of India":          "UNIONBANK.NS",
    "Varun Beverages":              "VBL.NS",
    "Vedant Fashions Manyavar":     "MANYAVAR.NS",
    "Zee Entertainment":            "ZEEL.NS",

    # ── IT Sector ─────────────────────────────────────────────────────────
    "Mphasis":                      "MPHASIS.NS",
    "Oracle Financial Services":    "OFSS.NS",
    "Hexaware Technologies":        "HEXAWARE.NS",
    "Zensar Technologies":          "ZENSARTECH.NS",
    "Mastek":                       "MASTEK.NS",
    "Sonata Software":              "SONATSOFTW.NS",
    "Tata Elxsi":                   "TATAELXSI.NS",
    "KPIT Technologies":            "KPITTECH.NS",
    "Cyient":                       "CYIENT.NS",
    "Birlasoft":                    "BSOFT.NS",

    # ── Banking & Finance ─────────────────────────────────────────────────
    "Yes Bank":                     "YESBANK.NS",
    "RBL Bank":                     "RBLBANK.NS",
    "Karnataka Bank":               "KTKBANK.NS",
    "South Indian Bank":            "SOUTHBANK.NS",
    "City Union Bank":              "CUB.NS",
    "Ujjivan Small Finance Bank":   "UJJIVANSFB.NS",
    "AU Small Finance Bank":        "AUBANK.NS",
    "Manappuram Finance":           "MANAPPURAM.NS",
    "Cholamandalam Finance":        "CHOLAFIN.NS",
    "Shriram Finance":              "SHRIRAMFIN.NS",
    "Bajaj Holdings":               "BAJAJHLDNG.NS",
    "SBI Cards":                    "SBICARD.NS",

    # ── Pharma & Healthcare ───────────────────────────────────────────────
    "Alkem Laboratories":           "ALKEM.NS",
    "Abbott India":                 "ABBOTINDIA.NS",
    "Pfizer India":                 "PFIZER.NS",
    "Sanofi India":                 "SANOFI.NS",
    "Natco Pharma":                 "NATCOPHARM.NS",
    "Glenmark Pharmaceuticals":     "GLENMARK.NS",
    "Torrent Power":                "TORNTPOWER.NS",
    "Strides Pharma":               "STAR.NS",
    "Solara Active Pharma":         "SOLARA.NS",

    # ── Auto & EV ─────────────────────────────────────────────────────────
    "Ashok Leyland":                "ASHOKLEY.NS",
    "TVS Motor Company":            "TVSMOTOR.NS",
    "Motherson Sumi Wiring":        "MSUMI.NS",
    "Exide Industries":             "EXIDEIND.NS",
    "Amara Raja Energy":            "AMARARAJA.NS",
    "Minda Industries":             "MINDAIND.NS",
    "Bharat Forge":                 "BHARATFORG.NS",
    "Samvardhana Motherson":        "MOTHERSON.NS",
    "Olectra Greentech":            "OLECTRA.NS",

    # ── FMCG & Consumer ───────────────────────────────────────────────────
    "Emami":                        "EMAMILTD.NS",
    "Jyothy Labs":                  "JYOTHYLAB.NS",
    "Tata Consumer":                "TATACONSUM.NS",
    "Varun Beverages":              "VBL.NS",
    "Bikaji Foods":                 "BIKAJI.NS",
    "Mrs Bectors Food":             "BECTORFOOD.NS",
    "Radico Khaitan":               "RADICO.NS",
    "United Spirits":               "UNITDSPR.NS",
    "United Breweries":             "UBL.NS",

    # ── Infrastructure & Power ────────────────────────────────────────────
    "IRB Infrastructure":           "IRB.NS",
    "KNR Constructions":            "KNRCON.NS",
    "Ahluwalia Contracts":          "AHLUCONT.NS",
    "PNC Infratech":                "PNCINFRA.NS",
    "Kalpataru Projects":           "KPIL.NS",
    "Engineers India":              "ENGINERSIN.NS",
    "Adani Power":                  "ADANIPOWER.NS",
    "Torrent Power":                "TORNTPOWER.NS",
    "CESC":                         "CESC.NS",
    "JSW Energy":                   "JSWENERGY.NS",
    "Renewable Energy Corp":        "RPOWER.NS",

    # ── Metals & Mining ───────────────────────────────────────────────────
    "National Aluminium":           "NATIONALUM.NS",
    "Vedanta":                      "VEDL.NS",
    "Hindustan Zinc":               "HINDZINC.NS",
    "NMDC":                         "NMDC.NS",
    "Welspun Corp":                 "WELCORP.NS",
    "APL Apollo Tubes":             "APLAPOLLO.NS",
    "Ratnamani Metals":             "RATNAMANI.NS",
    "SAIL":                         "SAIL.NS",

    # ── Real Estate ───────────────────────────────────────────────────────
    "Brigade Enterprises":          "BRIGADE.NS",
    "Sobha":                        "SOBHA.NS",
    "Prestige Estates":             "PRESTIGE.NS",
    "Mahindra Lifespaces":          "MAHLIFE.NS",
    "Kolte-Patil Developers":       "KOLTEPATIL.NS",
    "Sunteck Realty":               "SUNTECK.NS",

    # ── Indices ───────────────────────────────────────────────────────────
    "Nifty 50 Index":               "^NSEI",
    "Sensex BSE Index":             "^BSESN",
    "Nifty Bank Index":             "^NSEBANK",
    "Nifty IT Index":               "^CNXIT",
    "Nifty Pharma Index":           "^CNXPHARMA",
    "Nifty Midcap 100":             "^CNXMIDCAP",
    "Nifty Smallcap 100":           "^CNXSC",
    "Nifty Auto Index":             "^CNXAUTO",
    "Nifty FMCG Index":             "^CNXFMCG",
    "Nifty Metal Index":            "^CNXMETAL",
}

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def get_company_name(symbol: str) -> str:
    """Get company name from symbol"""
    reverse = {v: k for k, v in ALL_STOCKS.items()}
    return reverse.get(symbol, symbol)


def search_stocks(query: str) -> dict:
    """Search stocks by name or symbol"""
    if not query.strip():
        return ALL_STOCKS
    query_lower = query.lower().strip()
    return {
        name: sym
        for name, sym in ALL_STOCKS.items()
        if query_lower in name.lower() or query_lower in sym.lower()
    }


def format_number(num: float) -> str:
    """Format large numbers to readable format"""
    if num >= 1_00_00_00_000:      # 100 Crore+
        return f"₹{num/1_00_00_00_000:.2f}B"
    elif num >= 1_00_00_000:       # 1 Crore+
        return f"₹{num/1_00_00_000:.2f}Cr"
    elif num >= 1_00_000:          # 1 Lakh+
        return f"₹{num/1_00_000:.2f}L"
    else:
        return f"₹{num:,.2f}"


# ══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300)
def fetch_stock_data(symbol: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch OHLCV data from Yahoo Finance with retry logic
    Cache: 5 minutes (300 seconds)
    """
    for attempt in range(3):
        try:
            ticker = yf.Ticker(symbol)
            df     = ticker.history(period=period)

            if df is not None and not df.empty:
                # Fix MultiIndex columns
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                # Standardize column names
                df.columns = [c.lower().strip() for c in df.columns]

                # Remove timezone
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)

                # Keep only OHLCV columns
                keep_cols = ['open', 'high', 'low', 'close', 'volume']
                df = df[[c for c in keep_cols if c in df.columns]].copy()

                # Drop NaN rows
                df = df.dropna()

                if len(df) >= 30:
                    return df
                else:
                    st.warning(f"Only {len(df)} rows fetched. Need 30+.")

        except Exception as e:
            if attempt < 2:
                time.sleep(2)
            else:
                st.error(f"Download failed: {e}")

    return pd.DataFrame()


@st.cache_data(ttl=600)
def fetch_stock_info(symbol: str) -> dict:
    """
    Fetch fundamental stock information
    Cache: 10 minutes
    """
    try:
        ticker = yf.Ticker(symbol)
        info   = ticker.info
        return {
            "name":         info.get("longName", get_company_name(symbol)),
            "sector":       info.get("sector", "N/A"),
            "industry":     info.get("industry", "N/A"),
            "market_cap":   info.get("marketCap", 0),
            "pe_ratio":     info.get("trailingPE", None),
            "pb_ratio":     info.get("priceToBook", None),
            "week52_high":  info.get("fiftyTwoWeekHigh", 0),
            "week52_low":   info.get("fiftyTwoWeekLow", 0),
            "avg_volume":   info.get("averageVolume", 0),
            "beta":         info.get("beta", None),
            "eps":          info.get("trailingEps", None),
            "dividend":     info.get("dividendYield", 0),
        }
    except:
        return {
            "name":    get_company_name(symbol),
            "sector":  "N/A",
        }


# ══════════════════════════════════════════════════════════════════════════════
# TECHNICAL ANALYSIS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all technical indicators
    Requires minimum 30 rows of data
    """
    if df.empty or len(df) < 30:
        return df

    close  = df['close']
    high   = df['high']
    low    = df['low']
    volume = df['volume']
    open_  = df['open']

    try:
        # ── Moving Averages ────────────────────────────────────────────────
        df['sma_10']  = close.rolling(10).mean()
        df['sma_20']  = close.rolling(20).mean()
        df['sma_50']  = close.rolling(50).mean()
        df['sma_200'] = close.rolling(200).mean()
        df['ema_9']   = close.ewm(span=9,   adjust=False).mean()
        df['ema_21']  = close.ewm(span=21,  adjust=False).mean()
        df['ema_55']  = close.ewm(span=55,  adjust=False).mean()

        # ── RSI ────────────────────────────────────────────────────────────
        df['rsi'] = ta.momentum.RSIIndicator(
            close, window=14
        ).rsi()

        # ── MACD ───────────────────────────────────────────────────────────
        macd_obj         = ta.trend.MACD(close, window_fast=12,
                                          window_slow=26, window_sign=9)
        df['macd_line']  = macd_obj.macd()
        df['macd_signal']= macd_obj.macd_signal()
        df['macd_hist']  = macd_obj.macd_diff()

        # ── Bollinger Bands ────────────────────────────────────────────────
        bb_obj           = ta.volatility.BollingerBands(
                               close, window=20, window_dev=2)
        df['bb_upper']   = bb_obj.bollinger_hband()
        df['bb_middle']  = bb_obj.bollinger_mavg()
        df['bb_lower']   = bb_obj.bollinger_lband()
        df['bb_width']   = bb_obj.bollinger_wband()
        df['bb_percent'] = bb_obj.bollinger_pband()

        # ── ATR ────────────────────────────────────────────────────────────
        df['atr'] = ta.volatility.AverageTrueRange(
            high, low, close, window=14
        ).average_true_range()

        # ── ADX ────────────────────────────────────────────────────────────
        adx_obj      = ta.trend.ADXIndicator(high, low, close, window=14)
        df['adx']    = adx_obj.adx()
        df['di_pos'] = adx_obj.adx_pos()
        df['di_neg'] = adx_obj.adx_neg()

        # ── Stochastic ─────────────────────────────────────────────────────
        stoch_obj    = ta.momentum.StochasticOscillator(
                           high, low, close, window=14, smooth_window=3)
        df['stoch_k']= stoch_obj.stoch()
        df['stoch_d']= stoch_obj.stoch_signal()

        # ── Volume Indicators ──────────────────────────────────────────────
        df['obv']          = ta.volume.OnBalanceVolumeIndicator(
                                 close, volume).on_balance_volume()
        df['volume_sma20'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / df['volume_sma20']
        df['mfi']          = ta.volume.MFIIndicator(
                                 high, low, close, volume,
                                 window=14).money_flow_index()

        # ── CCI ────────────────────────────────────────────────────────────
        df['cci'] = ta.trend.CCIIndicator(
            high, low, close, window=20
        ).cci()

        # ── Williams %R ────────────────────────────────────────────────────
        df['williams_r'] = ta.momentum.WilliamsRIndicator(
            high, low, close, lbp=14
        ).williams_r()

        # ── Returns & Volatility ───────────────────────────────────────────
        df['returns']    = close.pct_change()
        df['volatility'] = df['returns'].rolling(20).std() * np.sqrt(252) * 100

        # ── VWAP ───────────────────────────────────────────────────────────
        df['vwap'] = (
            (high + low + close) / 3 * volume
        ).cumsum() / volume.cumsum()

    except Exception as e:
        st.warning(f"⚠️ Some indicators failed to calculate: {e}")

    return df


def detect_patterns(df: pd.DataFrame) -> dict:
    """
    Detect candlestick patterns from latest candles
    Returns dict of detected patterns with direction
    """
    if df.empty or len(df) < 5:
        return {}

    patterns = {}

    o  = df['open']
    h  = df['high']
    l  = df['low']
    c  = df['close']

    body         = abs(c - o)
    total_range  = (h - l).replace(0, np.nan)
    body_ratio   = body / total_range
    upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l
    is_bullish   = c > o
    is_bearish   = c < o

    # ── Single Candle Patterns ─────────────────────────────────────────────
    # Doji
    if body_ratio.iloc[-1] < 0.1:
        patterns['Doji'] = ('NEUTRAL', '✝️',
            'Open ≈ Close. Market indecision.')

    # Hammer (bullish reversal in downtrend)
    if (body_ratio.iloc[-1] < 0.35 and
        lower_shadow.iloc[-1] >= 2 * body.iloc[-1] and
        upper_shadow.iloc[-1] <= body.iloc[-1] * 0.5 and
        c.iloc[-5] > c.iloc[-1]):
        patterns['Hammer'] = ('BULLISH', '🔨',
            'Long lower shadow in downtrend. Bullish reversal signal.')

    # Inverted Hammer (bullish reversal)
    if (body_ratio.iloc[-1] < 0.35 and
        upper_shadow.iloc[-1] >= 2 * body.iloc[-1] and
        lower_shadow.iloc[-1] <= body.iloc[-1] * 0.5 and
        c.iloc[-5] > c.iloc[-1]):
        patterns['Inverted Hammer'] = ('BULLISH', '🔻',
            'Long upper shadow in downtrend. Potential bullish reversal.')

    # Shooting Star (bearish reversal in uptrend)
    if (body_ratio.iloc[-1] < 0.35 and
        upper_shadow.iloc[-1] >= 2 * body.iloc[-1] and
        lower_shadow.iloc[-1] <= body.iloc[-1] * 0.5 and
        c.iloc[-5] < c.iloc[-1]):
        patterns['Shooting Star'] = ('BEARISH', '⭐',
            'Long upper shadow in uptrend. Bearish reversal signal.')

    # Hanging Man (bearish reversal in uptrend)
    if (body_ratio.iloc[-1] < 0.35 and
        lower_shadow.iloc[-1] >= 2 * body.iloc[-1] and
        upper_shadow.iloc[-1] <= body.iloc[-1] * 0.5 and
        c.iloc[-5] < c.iloc[-1]):
        patterns['Hanging Man'] = ('BEARISH', '🪢',
            'Hanging man in uptrend. Potential bearish reversal.')

    # Marubozu Bullish (strong bullish)
    if (is_bullish.iloc[-1] and
        body_ratio.iloc[-1] > 0.9 and
        upper_shadow.iloc[-1] < body.iloc[-1] * 0.05 and
        lower_shadow.iloc[-1] < body.iloc[-1] * 0.05):
        patterns['Bullish Marubozu'] = ('BULLISH', '🟢',
            'Full bullish candle. Very strong buying pressure.')

    # Marubozu Bearish (strong bearish)
    if (is_bearish.iloc[-1] and
        body_ratio.iloc[-1] > 0.9 and
        upper_shadow.iloc[-1] < body.iloc[-1] * 0.05 and
        lower_shadow.iloc[-1] < body.iloc[-1] * 0.05):
        patterns['Bearish Marubozu'] = ('BEARISH', '🔴',
            'Full bearish candle. Very strong selling pressure.')

    # ── Two Candle Patterns ────────────────────────────────────────────────
    # Bullish Engulfing
    if (is_bearish.iloc[-2] and
        is_bullish.iloc[-1] and
        o.iloc[-1] <= c.iloc[-2] and
        c.iloc[-1] >= o.iloc[-2]):
        patterns['Bullish Engulfing'] = ('BULLISH', '🟢⬆️',
            'Bullish candle engulfs previous bearish. Strong buy signal.')

    # Bearish Engulfing
    if (is_bullish.iloc[-2] and
        is_bearish.iloc[-1] and
        o.iloc[-1] >= c.iloc[-2] and
        c.iloc[-1] <= o.iloc[-2]):
        patterns['Bearish Engulfing'] = ('BEARISH', '🔴⬇️',
            'Bearish candle engulfs previous bullish. Strong sell signal.')

    # Bullish Harami
    if (is_bearish.iloc[-2] and
        is_bullish.iloc[-1] and
        o.iloc[-1] > c.iloc[-2] and
        c.iloc[-1] < o.iloc[-2] and
        body.iloc[-1] < body.iloc[-2]):
        patterns['Bullish Harami'] = ('BULLISH', '👶🟢',
            'Small bullish inside large bearish. Potential reversal.')

    # Bearish Harami
    if (is_bullish.iloc[-2] and
        is_bearish.iloc[-1] and
        o.iloc[-1] < c.iloc[-2] and
        c.iloc[-1] > o.iloc[-2] and
        body.iloc[-1] < body.iloc[-2]):
        patterns['Bearish Harami'] = ('BEARISH', '👶🔴',
            'Small bearish inside large bullish. Potential reversal.')

    # Piercing Line
    if (is_bearish.iloc[-2] and
        is_bullish.iloc[-1] and
        o.iloc[-1] < l.iloc[-2] and
        c.iloc[-1] > (o.iloc[-2] + c.iloc[-2]) / 2):
        patterns['Piercing Line'] = ('BULLISH', '🗡️',
            'Bullish reversal. Opens below prev low, closes above midpoint.')

    # Dark Cloud Cover
    if (is_bullish.iloc[-2] and
        is_bearish.iloc[-1] and
        o.iloc[-1] > h.iloc[-2] and
        c.iloc[-1] < (o.iloc[-2] + c.iloc[-2]) / 2):
        patterns['Dark Cloud Cover'] = ('BEARISH', '☁️',
            'Bearish reversal. Opens above prev high, closes below midpoint.')

    # ── Three Candle Patterns ──────────────────────────────────────────────
    # Three White Soldiers (strong bullish)
    if (len(df) >= 3 and
        all(is_bullish.iloc[i] for i in [-3, -2, -1]) and
        c.iloc[-1] > c.iloc[-2] > c.iloc[-3] and
        all(body_ratio.iloc[i] > 0.5 for i in [-3, -2, -1])):
        patterns['Three White Soldiers'] = ('BULLISH', '⬆️⬆️⬆️',
            'Three consecutive strong bullish candles. Very bullish.')

    # Three Black Crows (strong bearish)
    if (len(df) >= 3 and
        all(is_bearish.iloc[i] for i in [-3, -2, -1]) and
        c.iloc[-1] < c.iloc[-2] < c.iloc[-3] and
        all(body_ratio.iloc[i] > 0.5 for i in [-3, -2, -1])):
        patterns['Three Black Crows'] = ('BEARISH', '⬇️⬇️⬇️',
            'Three consecutive strong bearish candles. Very bearish.')

    # Morning Star
    if (len(df) >= 3 and
        is_bearish.iloc[-3] and
        body_ratio.iloc[-3] > 0.5 and
        body_ratio.iloc[-2] < 0.3 and
        is_bullish.iloc[-1] and
        c.iloc[-1] > (o.iloc[-3] + c.iloc[-3]) / 2):
        patterns['Morning Star'] = ('BULLISH', '🌅',
            'Three-candle bullish reversal. Strong buy signal.')

    # Evening Star
    if (len(df) >= 3 and
        is_bullish.iloc[-3] and
        body_ratio.iloc[-3] > 0.5 and
        body_ratio.iloc[-2] < 0.3 and
        is_bearish.iloc[-1] and
        c.iloc[-1] < (o.iloc[-3] + c.iloc[-3]) / 2):
        patterns['Evening Star'] = ('BEARISH', '🌇',
            'Three-candle bearish reversal. Strong sell signal.')

    return patterns


def find_support_resistance(df: pd.DataFrame, window: int = 15) -> dict:
    """
    Find key support and resistance levels using swing highs/lows
    """
    if df.empty or len(df) < window * 2:
        return {'current_price': 0, 'support': [], 'resistance': []}

    current = float(df['close'].iloc[-1])
    levels  = []

    # Swing highs and lows
    for i in range(window, len(df) - window):
        h_slice = df['high'].iloc[i - window: i + window + 1]
        l_slice = df['low'].iloc[i - window: i + window + 1]

        if df['high'].iloc[i] == h_slice.max():
            levels.append(float(df['high'].iloc[i]))
        if df['low'].iloc[i] == l_slice.min():
            levels.append(float(df['low'].iloc[i]))

    # Round number levels
    if current > 10000:
        interval = 500
    elif current > 1000:
        interval = 100
    elif current > 100:
        interval = 10
    else:
        interval = 5

    base = round(current / interval) * interval
    for i in range(-5, 6):
        levels.append(base + i * interval)

    # Cluster nearby levels (0.5% tolerance)
    levels  = sorted(set([round(l, 2) for l in levels]))
    clustered = []
    for level in levels:
        if not clustered:
            clustered.append(level)
        elif abs(level - clustered[-1]) / max(clustered[-1], 1) > 0.005:
            clustered.append(level)

    support    = sorted([l for l in clustered if l < current], reverse=True)[:5]
    resistance = sorted([l for l in clustered if l > current])[:5]

    return {
        'current_price': current,
        'support':       support,
        'resistance':    resistance,
        'nearest_sup':   support[0]    if support    else None,
        'nearest_res':   resistance[0] if resistance else None,
    }


def generate_signal(df: pd.DataFrame, patterns: dict) -> dict:
    """
    Generate Buy/Sell/Hold signal by scoring all indicators
    
    Score:   0  = Strong Sell
             50 = Neutral (Hold)
            100 = Strong Buy
    """
    if df.empty or len(df) < 30:
        return {
            'signal': 'HOLD', 'css': 'hold', 'emoji': '⏸️',
            'score': 50, 'confidence': 0, 'reasons': [],
            'entry': 0, 'stop_loss': 0,
            'target_1': 0, 'target_2': 0, 'target_3': 0,
            'rr_ratio': 0,
        }

    row   = df.iloc[-1]
    prev  = df.iloc[-2]
    score = 50
    reasons = []

    close = float(row['close'])

    # ── 1. Trend Analysis: Moving Averages (30 pts max) ────────────────────
    if 'sma_200' in row and not pd.isna(row['sma_200']):
        if close > row['sma_200']:
            score += 10
            reasons.append("✅ Price above 200 SMA — Long-term uptrend")
        else:
            score -= 10
            reasons.append("⚠️ Price below 200 SMA — Long-term downtrend")

    if 'sma_50' in row and not pd.isna(row['sma_50']):
        if close > row['sma_50']:
            score += 8
            reasons.append("✅ Price above 50 SMA — Medium-term bullish")
        else:
            score -= 8
            reasons.append("⚠️ Price below 50 SMA — Medium-term bearish")

    if 'sma_20' in row and not pd.isna(row['sma_20']):
        if close > row['sma_20']:
            score += 5
            reasons.append("✅ Price above 20 SMA — Short-term bullish")
        else:
            score -= 5
            reasons.append("⚠️ Price below 20 SMA — Short-term bearish")

    # Golden Cross / Death Cross
    if 'sma_50' in df.columns and 'sma_200' in df.columns:
        if (not pd.isna(row['sma_50']) and not pd.isna(row['sma_200']) and
            not pd.isna(prev['sma_50']) and not pd.isna(prev['sma_200'])):
            if (row['sma_50'] > row['sma_200'] and
                prev['sma_50'] <= prev['sma_200']):
                score += 15
                reasons.append("🌟 GOLDEN CROSS — 50 SMA crossed above 200 SMA (Strong bullish!)")
            elif (row['sma_50'] < row['sma_200'] and
                  prev['sma_50'] >= prev['sma_200']):
                score -= 15
                reasons.append("💀 DEATH CROSS — 50 SMA crossed below 200 SMA (Strong bearish!)")

    # EMA alignment
    if all(x in row for x in ['ema_9', 'ema_21', 'ema_55']):
        if (not pd.isna(row['ema_9']) and
            row['ema_9'] > row['ema_21'] > row['ema_55']):
            score += 7
            reasons.append("✅ EMAs aligned bullishly (9 > 21 > 55)")
        elif (not pd.isna(row['ema_9']) and
              row['ema_9'] < row['ema_21'] < row['ema_55']):
            score -= 7
            reasons.append("⚠️ EMAs aligned bearishly (9 < 21 < 55)")

    # ── 2. Momentum: RSI (20 pts max) ─────────────────────────────────────
    if 'rsi' in row and not pd.isna(row['rsi']):
        rsi = float(row['rsi'])
        if rsi < 25:
            score += 18
            reasons.append(f"📉 RSI extremely oversold ({rsi:.1f}) — Strong buy zone")
        elif rsi < 35:
            score += 12
            reasons.append(f"📉 RSI oversold ({rsi:.1f}) — Buy opportunity")
        elif rsi < 45:
            score += 5
            reasons.append(f"📊 RSI below neutral ({rsi:.1f}) — Mildly oversold")
        elif rsi > 75:
            score -= 18
            reasons.append(f"📈 RSI extremely overbought ({rsi:.1f}) — Strong sell zone")
        elif rsi > 65:
            score -= 10
            reasons.append(f"📈 RSI overbought ({rsi:.1f}) — Consider selling")
        elif rsi > 55:
            score -= 3
            reasons.append(f"📊 RSI above neutral ({rsi:.1f}) — Mildly overbought")
        else:
            reasons.append(f"📊 RSI neutral ({rsi:.1f}) — No clear signal")

    # ── 3. MACD (20 pts max) ──────────────────────────────────────────────
    if all(x in df.columns for x in ['macd_line', 'macd_signal', 'macd_hist']):
        if not pd.isna(row['macd_line']) and not pd.isna(prev['macd_line']):
            # Crossover signals
            if (row['macd_line'] > row['macd_signal'] and
                prev['macd_line'] <= prev['macd_signal']):
                score += 15
                reasons.append("🎯 MACD bullish crossover — Buy signal")
            elif (row['macd_line'] < row['macd_signal'] and
                  prev['macd_line'] >= prev['macd_signal']):
                score -= 15
                reasons.append("🎯 MACD bearish crossover — Sell signal")

            # MACD above/below zero
            if row['macd_line'] > 0:
                score += 5
                reasons.append("✅ MACD above zero — Bullish momentum")
            else:
                score -= 5
                reasons.append("⚠️ MACD below zero — Bearish momentum")

            # Histogram momentum
            if (not pd.isna(row['macd_hist']) and
                not pd.isna(prev['macd_hist'])):
                if (row['macd_hist'] > 0 and
                    row['macd_hist'] > prev['macd_hist']):
                    score += 3
                    reasons.append("📈 MACD histogram increasing — Strengthening bullish momentum")
                elif (row['macd_hist'] < 0 and
                      row['macd_hist'] < prev['macd_hist']):
                    score -= 3
                    reasons.append("📉 MACD histogram decreasing — Strengthening bearish momentum")

    # ── 4. Bollinger Bands (15 pts max) ───────────────────────────────────
    if all(x in row for x in ['bb_upper', 'bb_lower', 'bb_percent']):
        if not pd.isna(row['bb_lower']):
            bb_pct = float(row['bb_percent']) if not pd.isna(row['bb_percent']) else 0.5
            if close <= float(row['bb_lower']):
                score += 12
                reasons.append("📊 Price at lower Bollinger Band — Oversold, potential bounce")
            elif close >= float(row['bb_upper']):
                score -= 12
                reasons.append("📊 Price at upper Bollinger Band — Overbought, potential pullback")
            elif bb_pct < 0.2:
                score += 6
                reasons.append(f"📊 Price near lower BB ({bb_pct:.0%}) — Mildly oversold")
            elif bb_pct > 0.8:
                score -= 6
                reasons.append(f"📊 Price near upper BB ({bb_pct:.0%}) — Mildly overbought")

            # BB Squeeze
            if 'bb_width' in row and not pd.isna(row['bb_width']):
                avg_width = df['bb_width'].rolling(20).mean().iloc[-1]
                if row['bb_width'] < avg_width * 0.7:
                    reasons.append("⚡ Bollinger Band squeeze — Big move incoming!")

    # ── 5. ADX Trend Strength (15 pts max) ────────────────────────────────
    if 'adx' in row and not pd.isna(row['adx']):
        adx    = float(row['adx'])
        di_pos = float(row.get('di_pos', 0)) if not pd.isna(row.get('di_pos', 0)) else 0
        di_neg = float(row.get('di_neg', 0)) if not pd.isna(row.get('di_neg', 0)) else 0

        if adx > 40:
            if di_pos > di_neg:
                score += 12
                reasons.append(f"💪 Very strong uptrend (ADX: {adx:.1f}, +DI > -DI)")
            else:
                score -= 12
                reasons.append(f"💪 Very strong downtrend (ADX: {adx:.1f}, -DI > +DI)")
        elif adx > 25:
            if di_pos > di_neg:
                score += 8
                reasons.append(f"📈 Strong uptrend (ADX: {adx:.1f})")
            else:
                score -= 8
                reasons.append(f"📉 Strong downtrend (ADX: {adx:.1f})")
        else:
            reasons.append(f"↔️ Weak/No trend (ADX: {adx:.1f}) — Range-bound market")

    # ── 6. Volume Analysis (10 pts max) ───────────────────────────────────
    if 'volume_ratio' in row and not pd.isna(row['volume_ratio']):
        vol_ratio = float(row['volume_ratio'])
        ret       = float(row.get('returns', 0)) if not pd.isna(row.get('returns', 0)) else 0

        if vol_ratio > 2.0 and ret > 0:
            score += 10
            reasons.append(f"📊 Very high volume ({vol_ratio:.1f}x avg) on up day — Strong buying")
        elif vol_ratio > 1.5 and ret > 0:
            score += 6
            reasons.append(f"📊 High volume ({vol_ratio:.1f}x avg) confirms upward move")
        elif vol_ratio > 2.0 and ret < 0:
            score -= 8
            reasons.append(f"⚠️ Very high volume ({vol_ratio:.1f}x avg) on down day — Strong selling")
        elif vol_ratio > 1.5 and ret < 0:
            score -= 4
            reasons.append(f"⚠️ High volume ({vol_ratio:.1f}x avg) on down day — Selling pressure")
        elif vol_ratio < 0.5:
            reasons.append(f"ℹ️ Very low volume ({vol_ratio:.1f}x avg) — Low conviction")

    # ── 7. Stochastic (10 pts max) ────────────────────────────────────────
    if 'stoch_k' in row and not pd.isna(row['stoch_k']):
        stoch_k = float(row['stoch_k'])
        stoch_d = float(row['stoch_d']) if not pd.isna(row.get('stoch_d', np.nan)) else stoch_k

        if stoch_k < 20 and stoch_k > stoch_d:
            score += 8
            reasons.append(f"📉 Stochastic bullish crossover in oversold zone ({stoch_k:.1f})")
        elif stoch_k < 20:
            score += 5
            reasons.append(f"📉 Stochastic oversold ({stoch_k:.1f})")
        elif stoch_k > 80 and stoch_k < stoch_d:
            score -= 8
            reasons.append(f"📈 Stochastic bearish crossover in overbought zone ({stoch_k:.1f})")
        elif stoch_k > 80:
            score -= 5
            reasons.append(f"📈 Stochastic overbought ({stoch_k:.1f})")

    # ── 8. CCI (5 pts max) ────────────────────────────────────────────────
    if 'cci' in row and not pd.isna(row['cci']):
        cci = float(row['cci'])
        if cci < -100:
            score += 5
            reasons.append(f"📉 CCI oversold ({cci:.1f}) — Potential reversal up")
        elif cci > 100:
            score -= 5
            reasons.append(f"📈 CCI overbought ({cci:.1f}) — Potential reversal down")

    # ── 9. Candlestick Patterns ────────────────────────────────────────────
    for name, (direction, emoji, desc) in patterns.items():
        if direction == 'BULLISH':
            score += 5
            reasons.append(f"{emoji} Bullish pattern: {name} — {desc}")
        elif direction == 'BEARISH':
            score -= 5
            reasons.append(f"{emoji} Bearish pattern: {name} — {desc}")

    # ── Clamp Score ────────────────────────────────────────────────────────
    score = int(np.clip(score, 0, 100))

    # ── Determine Signal ───────────────────────────────────────────────────
    if score >= 75:
        signal, css, emoji = 'STRONG BUY',  'strong-buy',  '🚀'
    elif score >= 60:
        signal, css, emoji = 'BUY',         'buy',         '✅'
    elif score >= 40:
        signal, css, emoji = 'HOLD',        'hold',        '⏸️'
    elif score >= 25:
        signal, css, emoji = 'SELL',        'sell',        '⚠️'
    else:
        signal, css, emoji = 'STRONG SELL', 'strong-sell', '🔴'

    # ── Confidence Calculation ─────────────────────────────────────────────
    # Higher when score is far from 50 (more decisive)
    confidence = min(95, 40 + abs(score - 50) * 1.1)

    # ── Trade Parameters ───────────────────────────────────────────────────
    atr = float(row['atr']) if ('atr' in row and not pd.isna(row['atr'])) else close * 0.02

    entry     = round(close, 2)
    stop_loss = round(close - 2.0 * atr, 2)
    risk      = entry - stop_loss

    target_1  = round(entry + 1.5 * risk, 2)
    target_2  = round(entry + 3.0 * risk, 2)
    target_3  = round(entry + 5.0 * risk, 2)
    rr_ratio  = round((target_2 - entry) / risk, 2) if risk > 0 else 0

    # Position size (2% risk rule)
    risk_pct       = abs(entry - stop_loss) / entry * 100
    position_size  = round(min(2.0 / risk_pct * 100, 25), 1) if risk_pct > 0 else 5.0

    return {
        'signal':        signal,
        'css':           css,
        'emoji':         emoji,
        'score':         score,
        'confidence':    round(confidence, 1),
        'reasons':       reasons,
        'entry':         entry,
        'stop_loss':     stop_loss,
        'target_1':      target_1,
        'target_2':      target_2,
        'target_3':      target_3,
        'rr_ratio':      rr_ratio,
        'position_size': position_size,
        'risk_pct':      round(risk_pct, 2),
    }


def simple_forecast(df: pd.DataFrame, days: int = 30) -> dict:
    """
    Linear regression based price forecast with confidence interval
    """
    from sklearn.linear_model import LinearRegression

    close   = df['close'].values
    n       = len(close)
    X       = np.arange(n).reshape(-1, 1)

    model   = LinearRegression()
    model.fit(X, close)

    # Residuals for confidence interval
    y_pred  = model.predict(X)
    residuals = close - y_pred
    std_err  = np.std(residuals)

    future_X      = np.arange(n, n + days).reshape(-1, 1)
    future_prices = model.predict(future_X)
    upper         = future_prices + 1.96 * std_err
    lower         = future_prices - 1.96 * std_err

    future_dates  = pd.date_range(
        start   = df.index[-1] + pd.Timedelta(days=1),
        periods = days,
        freq    = 'B'
    )

    current   = float(df['close'].iloc[-1])
    predicted = float(future_prices[-1])
    chg_pct   = (predicted - current) / current * 100

    return {
        'dates':     future_dates,
        'prices':    future_prices,
        'upper':     upper,
        'lower':     lower,
        'current':   current,
        'predicted': predicted,
        'chg_pct':   chg_pct,
        'direction': '📈 UP' if chg_pct > 0 else '📉 DOWN',
    }


# ══════════════════════════════════════════════════════════════════════════════
# CHART BUILDING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def build_main_chart(
    df:         pd.DataFrame,
    symbol:     str,
    sr_levels:  dict,
    forecast:   dict   = None,
    show_sma:   bool   = True,
    show_bb:    bool   = True,
) -> go.Figure:
    """Build main interactive candlestick chart with all indicators"""

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.55, 0.17, 0.14, 0.14],
        subplot_titles=[
            f'{symbol} — Price Chart',
            'MACD (12, 26, 9)',
            'RSI (14)',
            'Volume'
        ]
    )

    # ── Row 1: Candlestick ─────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['open'], high=df['high'],
        low=df['low'],   close=df['close'],
        name='OHLC',
        increasing_line_color='#26a69a',
        increasing_fillcolor='#26a69a',
        decreasing_line_color='#ef5350',
        decreasing_fillcolor='#ef5350',
    ), row=1, col=1)

    # ── Moving Averages ────────────────────────────────────────────────────
    if show_sma:
        ma_list = [
            ('sma_20',  '#FF9800', 'SMA 20',  1.5, 'solid'),
            ('sma_50',  '#2196F3', 'SMA 50',  1.5, 'solid'),
            ('sma_200', '#9C27B0', 'SMA 200', 2.0, 'solid'),
            ('ema_9',   '#00E5FF', 'EMA 9',   1.2, 'dot'),
            ('ema_21',  '#76FF03', 'EMA 21',  1.2, 'dot'),
        ]
        for col, color, name, width, dash in ma_list:
            if col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df[col],
                    name=name,
                    line=dict(color=color, width=width, dash=dash),
                    opacity=0.85,
                ), row=1, col=1)

    # ── Bollinger Bands ────────────────────────────────────────────────────
    if show_bb and 'bb_upper' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['bb_upper'],
            name='BB Upper',
            line=dict(color='#1565C0', width=1),
            opacity=0.6,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['bb_lower'],
            name='BB Lower',
            line=dict(color='#1565C0', width=1),
            fill='tonexty',
            fillcolor='rgba(21, 101, 192, 0.08)',
            opacity=0.6,
        ), row=1, col=1)

    # ── VWAP ──────────────────────────────────────────────────────────────
    if 'vwap' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['vwap'],
            name='VWAP',
            line=dict(color='#FF6D00', width=1.5, dash='dashdot'),
            opacity=0.8,
        ), row=1, col=1)

    # ── Support & Resistance Lines ─────────────────────────────────────────
    if sr_levels:
        for i, level in enumerate(sr_levels.get('support', [])[:4]):
            fig.add_hline(
                y=level, line_dash='dash',
                line_color='#4CAF50', opacity=0.5,
                annotation_text=f'S{i+1} ₹{level:,.0f}',
                annotation_font_color='#4CAF50',
                annotation_font_size=10,
                row=1, col=1
            )
        for i, level in enumerate(sr_levels.get('resistance', [])[:4]):
            fig.add_hline(
                y=level, line_dash='dash',
                line_color='#F44336', opacity=0.5,
                annotation_text=f'R{i+1} ₹{level:,.0f}',
                annotation_font_color='#F44336',
                annotation_font_size=10,
                row=1, col=1
            )

    # ── AI Forecast ────────────────────────────────────────────────────────
    if forecast:
        pred_color = '#00ff88' if forecast['chg_pct'] > 0 else '#ff4444'

        # Confidence interval shading
        fig.add_trace(go.Scatter(
            x=list(forecast['dates']) + list(forecast['dates'][::-1]),
            y=list(forecast['upper']) + list(forecast['lower'][::-1]),
            fill='toself',
            fillcolor='rgba(123, 140, 222, 0.12)',
            line=dict(color='rgba(0,0,0,0)'),
            name='Forecast ±95% CI',
            showlegend=True,
        ), row=1, col=1)

        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast['dates'],
            y=forecast['prices'],
            name=f"AI Forecast ({forecast['direction']})",
            line=dict(color=pred_color, width=2, dash='dash'),
            mode='lines+markers',
            marker=dict(size=3),
        ), row=1, col=1)

    # ── Row 2: MACD ───────────────────────────────────────────────────────
    if all(c in df.columns for c in ['macd_line', 'macd_signal', 'macd_hist']):
        hist_colors = [
            '#26a69a' if v >= 0 else '#ef5350'
            for v in df['macd_hist'].fillna(0)
        ]
        fig.add_trace(go.Bar(
            x=df.index, y=df['macd_hist'],
            name='MACD Histogram',
            marker_color=hist_colors,
            opacity=0.7,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['macd_line'],
            name='MACD',
            line=dict(color='#2196F3', width=1.5),
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['macd_signal'],
            name='Signal',
            line=dict(color='#FF9800', width=1.5),
        ), row=2, col=1)
        fig.add_hline(
            y=0, line_color='white', opacity=0.2, row=2, col=1
        )

    # ── Row 3: RSI ────────────────────────────────────────────────────────
    if 'rsi' in df.columns:
        # Color RSI line based on value
        rsi_colors = []
        for v in df['rsi'].fillna(50):
            if v > 70:
                rsi_colors.append('#ef5350')
            elif v < 30:
                rsi_colors.append('#26a69a')
            else:
                rsi_colors.append('#E91E63')

        fig.add_trace(go.Scatter(
            x=df.index, y=df['rsi'],
            name='RSI (14)',
            line=dict(color='#E91E63', width=1.5),
            fill='tozeroy',
            fillcolor='rgba(233, 30, 99, 0.07)',
        ), row=3, col=1)

        # Reference lines
        for level, color, label in [
            (70, 'rgba(239,83,80,0.6)',   'OB'),
            (30, 'rgba(38,166,154,0.6)',  'OS'),
            (50, 'rgba(255,255,255,0.2)', ''),
        ]:
            fig.add_hline(
                y=level, line_dash='dash',
                line_color=color, opacity=0.7,
                row=3, col=1
            )

    # ── Row 4: Volume ─────────────────────────────────────────────────────
    vol_colors = [
        '#26a69a' if c >= o else '#ef5350'
        for c, o in zip(df['close'], df['open'])
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df['volume'],
        name='Volume',
        marker_color=vol_colors,
        opacity=0.65,
    ), row=4, col=1)

    if 'volume_sma20' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['volume_sma20'],
            name='Vol MA(20)',
            line=dict(color='#FF9800', width=1.5),
        ), row=4, col=1)

    # ── Layout ────────────────────────────────────────────────────────────
    fig.update_layout(
        height=900,
        template='plotly_dark',
        paper_bgcolor='#131722',
        plot_bgcolor='#131722',
        font=dict(color='#D9D9D9', size=11),
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        legend=dict(
            orientation='h',
            y=1.01, x=0,
            bgcolor='rgba(19,23,34,0.8)',
            bordercolor='#2a2e39',
            font=dict(size=10),
        ),
        margin=dict(l=60, r=100, t=80, b=40),
    )

    # Grid styling for all rows
    for i in range(1, 5):
        fig.update_xaxes(
            gridcolor='#1e2130',
            zerolinecolor='#2a2e39',
            row=i, col=1
        )
        fig.update_yaxes(
            gridcolor='#1e2130',
            zerolinecolor='#2a2e39',
            row=i, col=1
        )

    fig.update_yaxes(range=[0, 100], row=3, col=1)

    return fig


def build_gauge(score: int, title: str = "Signal Strength") -> go.Figure:
    """Build signal strength gauge chart"""
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = score,
        delta = {'reference': 50, 'valueformat': '.0f'},
        title = {'text': title, 'font': {'size': 13, 'color': '#D9D9D9'}},
        number= {'font': {'size': 28, 'color': '#D9D9D9'}},
        gauge = {
            'axis':       {'range': [0, 100],
                           'tickcolor': '#D9D9D9',
                           'tickfont': {'size': 10}},
            'bar':        {'color': '#7B8CDE', 'thickness': 0.25},
            'bgcolor':    '#1e222d',
            'bordercolor':'#2a2e39',
            'steps': [
                {'range': [0,  20],  'color': '#7f0000'},
                {'range': [20, 35],  'color': '#c62828'},
                {'range': [35, 50],  'color': '#e65100'},
                {'range': [50, 65],  'color': '#558B2F'},
                {'range': [65, 80],  'color': '#2E7D32'},
                {'range': [80, 100], 'color': '#1B5E20'},
            ],
            'threshold': {
                'line':      {'color': 'white', 'width': 3},
                'thickness': 0.85,
                'value':     score,
            }
        }
    ))
    fig.update_layout(
        height=230,
        paper_bgcolor='#131722',
        plot_bgcolor='#131722',
        font=dict(color='#D9D9D9'),
        margin=dict(l=20, r=20, t=60, b=10),
    )
    return fig


def build_score_bar(scores: dict) -> go.Figure:
    """Build horizontal bar chart for individual indicator scores"""
    labels = [k.replace('_', ' ').title() for k in scores.keys()]
    values = list(scores.values())
    colors = []

    for v in values:
        if v >= 65:
            colors.append('#26a69a')
        elif v <= 35:
            colors.append('#ef5350')
        else:
            colors.append('#FFC107')

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation='h',
        marker_color=colors,
        text=[f'{v:.0f}' for v in values],
        textposition='outside',
        textfont=dict(color='#D9D9D9', size=11),
    ))

    fig.add_vline(
        x=50, line_dash='dash',
        line_color='white', opacity=0.4
    )

    fig.update_layout(
        title=dict(text='Indicator Score Breakdown',
                   font=dict(color='#D9D9D9', size=13)),
        template='plotly_dark',
        paper_bgcolor='#131722',
        plot_bgcolor='#131722',
        font=dict(color='#D9D9D9'),
        xaxis=dict(range=[0, 115], gridcolor='#1e2130'),
        yaxis=dict(gridcolor='#1e2130'),
        height=280,
        margin=dict(l=10, r=60, t=40, b=20),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR (FIXED - No symbol conflict)
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> dict:
    """
    Render sidebar with two separate input methods.
    Radio toggle ensures ONLY ONE is active at a time.
    final_symbol always comes from exactly one source.
    """
    with st.sidebar:

        # Header
        st.markdown("""
        <div style='text-align:center; padding:10px 0'>
            <span style='font-size:2.5em'>📈</span><br>
            <b style='font-size:1.2em; color:#7B8CDE'>Stock AI Analyzer</b><br>
            <small style='color:#888'>NSE · BSE · Indices</small>
        </div>
        """, unsafe_allow_html=True)
        st.divider()

        # ── Input Method Selection ─────────────────────────────────────────
        st.subheader("🔍 Stock Selection")

        input_method = st.radio(
            "Select input method:",
            options=["🔤 Type Symbol", "📋 Search from List"],
            index=0,
            horizontal=False,
            key="input_method_radio",
            help="Choose how you want to select a stock"
        )

        final_symbol = "RELIANCE.NS"   # Safe default

        # ══════════════════════════════════════════════════════════════════
        # METHOD A: Manual Symbol Input
        # ══════════════════════════════════════════════════════════════════
        if input_method == "🔤 Type Symbol":

            typed = st.text_input(
                label       = "Enter Stock Symbol",
                value       = "RELIANCE.NS",
                placeholder = "e.g. TCS.NS, INFY.NS, ^NSEI",
                key         = "manual_input",        # unique key
                help        = (
                    "NSE stocks → add .NS (e.g. RELIANCE.NS)\n"
                    "BSE stocks → add .BO (e.g. RELIANCE.BO)\n"
                    "Indices    → use ^ prefix (e.g. ^NSEI)"
                )
            ).upper().strip()

            # Auto-fix: add .NS if no suffix
            if typed and '.' not in typed and '^' not in typed:
                typed = typed + ".NS"
                st.caption(f"✨ Auto-corrected to: **{typed}**")

            if typed:
                final_symbol = typed

            # Symbol format guide
            st.markdown("""
            <div class='info-box'>
            <b>📌 Format Guide:</b><br>
            <code>RELIANCE.NS</code> → NSE<br>
            <code>RELIANCE.BO</code> → BSE<br>
            <code>^NSEI</code> → Nifty 50<br>
            <code>^BSESN</code> → Sensex<br>
            <code>^NSEBANK</code> → Bank Nifty
            </div>
            """, unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════
        # METHOD B: Search from Stock List
        # ══════════════════════════════════════════════════════════════════
        else:

            # Search box
            search_query = st.text_input(
                label       = "🔎 Search by company name or symbol",
                value       = "",
                placeholder = "Type: Reliance, TCS, Bank, IT...",
                key         = "search_input",        # unique key (different from manual_input)
                help        = "Search by company name or NSE symbol"
            )

            # Filter stocks
            filtered = search_stocks(search_query)

            # Result count
            total     = len(ALL_STOCKS)
            found     = len(filtered)
            count_color = '#26a69a' if found > 0 else '#ef5350'

            st.markdown(
                f"<small style='color:{count_color}'>"
                f"📊 {found} of {total} stocks found</small>",
                unsafe_allow_html=True
            )

            if filtered:
                # Build display options
                names   = list(filtered.keys())
                symbols = list(filtered.values())

                display_options = [
                    f"{name}  [{sym}]"
                    for name, sym in zip(names, symbols)
                ]

                selected_idx = st.selectbox(
                    label         = "Choose Stock",
                    options       = range(len(display_options)),
                    format_func   = lambda i: display_options[i],
                    key           = "stock_list_select",   # unique key
                    help          = "Select from filtered list"
                )

                final_symbol = symbols[selected_idx]

            else:
                st.error(f"No results for '{search_query}'")
                st.caption("Try: Reliance, TCS, HDFC, Nifty...")
                final_symbol = "RELIANCE.NS"

        # ── Show Active Symbol ─────────────────────────────────────────────
        st.markdown(f"""
        <div class='symbol-display'>
            <small style='color:#888'>Active Symbol</small><br>
            <b style='color:#7B8CDE; font-size:1.15em'>{final_symbol}</b><br>
            <small style='color:#aaa'>{get_company_name(final_symbol)}</small>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # ── Data Settings ──────────────────────────────────────────────────
        st.subheader("📅 Data Settings")

        period = st.select_slider(
            label   = "Historical Period",
            options = ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
            value   = "1y",
            key     = "period_slider",
            help    = "Longer = better indicator accuracy (1y recommended)"
        )

        st.divider()

        # ── Chart Options ──────────────────────────────────────────────────
        st.subheader("📊 Chart Options")

        col_a, col_b = st.columns(2)
        with col_a:
            show_sma  = st.checkbox("SMA/EMA Lines",    value=True, key="cb_sma")
            show_bb   = st.checkbox("Bollinger Bands",   value=True, key="cb_bb")
        with col_b:
            show_sr   = st.checkbox("Support/Resistance",value=True, key="cb_sr")
            show_fore = st.checkbox("AI Forecast",       value=True, key="cb_fore")

        fore_days = st.slider(
            label   = "📅 Forecast Days",
            min_value=7, max_value=60, value=30, step=7,
            key     = "forecast_slider",
            help    = "Number of future days to predict"
        )

        st.divider()

        # ── Analyze Button ─────────────────────────────────────────────────
        analyze_btn = st.button(
            label            = f"🚀 Analyze  {final_symbol}",
            type             = "primary",
            use_container_width = True,
            key              = "analyze_button"
        )

        # Disclaimer
        st.markdown("""
        <div class='disclaimer'>
        ⚠️ <b>Disclaimer:</b> This tool is for educational purposes
        only. It does NOT constitute financial or investment advice.
        Markets are subject to risk. Always consult a SEBI-registered
        financial advisor before investing.
        </div>
        """, unsafe_allow_html=True)

        return {
            'symbol':     final_symbol,   # ← single, clean, correct symbol
            'period':     period,
            'show_sma':   show_sma,
            'show_bb':    show_bb,
            'show_sr':    show_sr,
            'show_fore':  show_fore,
            'fore_days':  fore_days,
            'analyze':    analyze_btn,
        }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def main():

    # ── Render Sidebar & Get Config ────────────────────────────────────────
    cfg    = render_sidebar()
    symbol = cfg['symbol']        # Always correct — comes from ONE source

    # ── Landing Page ───────────────────────────────────────────────────────
    if not cfg['analyze']:

        st.title("📈 Stock AI Analyzer")
        st.subheader("AI-Powered Technical Analysis for Indian Stock Markets")
        st.markdown("---")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📊 Indicators",  "20+",  "RSI, MACD, BB, ADX...")
        c2.metric("🕯️ Patterns",    "15+",  "Engulfing, Doji, Star...")
        c3.metric("📏 S&R Levels",  "Auto", "Swing High/Low + Round")
        c4.metric("🤖 AI Forecast", "30d",  "Linear + Confidence Band")

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            ### 🚀 How to Use
            1. **Select input method** in sidebar
               - Type symbol manually, OR
               - Search from list of 150+ stocks
            2. **Choose period** (1 year recommended)
            3. **Toggle chart options** as needed
            4. **Click Analyze** button
            5. View interactive charts and signals

            ### 📌 Symbol Format
            | Exchange | Format | Example |
            |----------|--------|---------|
            | NSE | TICKER.NS | RELIANCE.NS |
            | BSE | TICKER.BO | RELIANCE.BO |
            | Index | ^CODE | ^NSEI |
            """)

        with col2:
            st.markdown("""
            ### 📊 Popular Stocks
            """)
            popular_list = [
                ("🏭", "Reliance",  "RELIANCE.NS"),
                ("💻", "TCS",       "TCS.NS"),
                ("🏦", "HDFC Bank", "HDFCBANK.NS"),
                ("💻", "Infosys",   "INFY.NS"),
                ("🏦", "ICICI Bank","ICICIBANK.NS"),
                ("🏦", "SBI",       "SBIN.NS"),
                ("📱", "Airtel",    "BHARTIARTL.NS"),
                ("🚗", "Maruti",    "MARUTI.NS"),
            ]
            for emoji, name, sym in popular_list:
                st.markdown(
                    f"{emoji} **{name}** — `{sym}`"
                )

        st.markdown("---")
        st.info(
            "👈 **Select a stock from the sidebar and click "
            "'Analyze' to get started!**"
        )
        return

    # ══════════════════════════════════════════════════════════════════════
    # RUN ANALYSIS PIPELINE
    # ══════════════════════════════════════════════════════════════════════

    st.title(f"📈 {symbol} — AI Analysis Dashboard")

    # Progress bar
    progress = st.progress(0, text="🚀 Starting analysis...")

    # ── Step 1: Fetch Data ─────────────────────────────────────────────────
    progress.progress(10, text=f"📥 Fetching data for {symbol}...")
    df   = fetch_stock_data(symbol, cfg['period'])
    info = fetch_stock_info(symbol)

    if df is None or df.empty:
        progress.empty()
        st.error(f"""
        ### ❌ Could not fetch data for **{symbol}**

        **Possible reasons:**
        - Wrong symbol format (use `.NS` for NSE, `.BO` for BSE)
        - Symbol doesn't exist on Yahoo Finance
        - Network/internet issue

        **Try these:**
        - `RELIANCE.NS` not `RELIANCE`
        - `TCS.NS` not `TCS`
        - Check internet connection
        """)
        return

    # ── Step 2: Calculate Indicators ──────────────────────────────────────
    progress.progress(30, text="📊 Calculating 20+ technical indicators...")
    df = calculate_indicators(df)

    # ── Step 3: Detect Patterns ────────────────────────────────────────────
    progress.progress(50, text="🕯️ Detecting candlestick patterns...")
    patterns = detect_patterns(df)

    # ── Step 4: Support & Resistance ──────────────────────────────────────
    sr_levels = {}
    if cfg['show_sr']:
        progress.progress(60, text="📏 Finding support & resistance levels...")
        sr_levels = find_support_resistance(df)

    # ── Step 5: Generate Signal ────────────────────────────────────────────
    progress.progress(75, text="🎯 Generating AI trading signal...")
    sig = generate_signal(df, patterns)

    # ── Step 6: Forecast ──────────────────────────────────────────────────
    forecast = None
    if cfg['show_fore']:
        progress.progress(88, text="🤖 Running AI price forecast...")
        forecast = simple_forecast(df, cfg['fore_days'])

    progress.progress(100, text="✅ Analysis complete!")
    time.sleep(0.4)
    progress.empty()

    # ══════════════════════════════════════════════════════════════════════
    # RENDER DASHBOARD
    # ══════════════════════════════════════════════════════════════════════

    # ── Stock Header ───────────────────────────────────────────────────────
    current    = float(df['close'].iloc[-1])
    prev_close = float(df['close'].iloc[-2])
    chg        = current - prev_close
    chg_pct    = chg / prev_close * 100
    chg_color  = "#26a69a" if chg >= 0 else "#ef5350"
    arrow      = "▲" if chg >= 0 else "▼"

    company    = info.get('name', get_company_name(symbol))
    exchange   = "NSE" if ".NS" in symbol else "BSE" if ".BO" in symbol else "Index"

    st.markdown(f"""
    <div style='padding: 10px 0'>
        <span style='color:#aaa; font-size:0.9em'>{exchange} · {info.get('sector','')}</span><br>
        <span style='font-size:1.1em; font-weight:bold'>{company}</span><br>
        <span style='font-size:2em; font-weight:bold'>₹{current:,.2f}</span>
        &nbsp;
        <span style='font-size:1.2em; color:{chg_color}'>
            {arrow} ₹{abs(chg):.2f} ({chg_pct:+.2f}%)
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Key fundamental metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("52W High", f"₹{info.get('week52_high', 0):,.0f}")
    m2.metric("52W Low",  f"₹{info.get('week52_low', 0):,.0f}")
    m3.metric("P/E",      f"{info.get('pe_ratio', 'N/A')}")
    m4.metric("P/B",      f"{info.get('pb_ratio', 'N/A')}")
    m5.metric("Beta",     f"{info.get('beta', 'N/A')}")
    m6.metric("Mkt Cap",  format_number(info.get('market_cap', 0))
              if info.get('market_cap', 0) else "N/A")

    st.divider()

    # ── Main Chart ─────────────────────────────────────────────────────────
    main_fig = build_main_chart(
        df       = df,
        symbol   = symbol,
        sr_levels= sr_levels,
        forecast = forecast,
        show_sma = cfg['show_sma'],
        show_bb  = cfg['show_bb'],
    )
    st.plotly_chart(main_fig, use_container_width=True)

    st.divider()

    # ── Two Column Layout ──────────────────────────────────────────────────
    left_col, right_col = st.columns([3, 2], gap="large")

    # ════════════════════════════════
    # LEFT COLUMN
    # ════════════════════════════════
    with left_col:

        # Signal Box
        st.subheader("🎯 Trading Signal")
        st.markdown(f"""
        <div class="signal-box {sig['css']}">
            {sig['emoji']} &nbsp; {sig['signal']}
            <br>
            <span style='font-size:0.55em; font-weight:normal;
                         letter-spacing:0.5px'>
                Confidence: {sig['confidence']:.1f}% &nbsp;|&nbsp;
                Score: {sig['score']}/100
            </span>
        </div>
        """, unsafe_allow_html=True)

        # Trade Parameters
        st.subheader("💰 Trade Parameters")

        tp1, tp2 = st.columns(2)

        with tp1:
            risk_amt = sig['entry'] - sig['stop_loss']
            st.markdown(f"""
            <div class='metric-box'>
            <b>📍 Current Price</b><br>
            ₹{sig['entry']:,.2f}
            <br><br>
            <b>🛑 Stop Loss</b><br>
            <span style='color:#ef5350'>
                ₹{sig['stop_loss']:,.2f}
            </span><br>
            <small style='color:#888'>
                Risk: ₹{abs(risk_amt):.2f}
                ({sig['risk_pct']:.1f}% of price)
            </small>
            <br><br>
            <b>📐 Position Size</b><br>
            {sig['position_size']:.1f}% of portfolio<br>
            <small style='color:#888'>(Based on 2% risk rule)</small>
            </div>
            """, unsafe_allow_html=True)

        with tp2:
            r1 = ((sig['target_1'] - sig['entry']) / sig['entry'] * 100)
            r2 = ((sig['target_2'] - sig['entry']) / sig['entry'] * 100)
            r3 = ((sig['target_3'] - sig['entry']) / sig['entry'] * 100)
            st.markdown(f"""
            <div class='metric-box'>
            <b>🎯 Target 1 (Conservative)</b><br>
            <span style='color:#26a69a'>
                ₹{sig['target_1']:,.2f}
            </span>
            <small style='color:#888'>(+{r1:.1f}%)</small>
            <br><br>
            <b>🎯 Target 2 (Moderate)</b><br>
            <span style='color:#26a69a'>
                ₹{sig['target_2']:,.2f}
            </span>
            <small style='color:#888'>(+{r2:.1f}%)</small>
            <br><br>
            <b>🎯 Target 3 (Aggressive)</b><br>
            <span style='color:#26a69a'>
                ₹{sig['target_3']:,.2f}
            </span>
            <small style='color:#888'>(+{r3:.1f}%)</small>
            </div>
            """, unsafe_allow_html=True)

        st.success(
            f"⚖️ Risk : Reward = **1 : {sig['rr_ratio']:.1f}** "
            f"(Minimum recommended: 1:2)"
        )

        # AI Forecast Box
        if forecast:
            fc_color = '#26a69a' if forecast['chg_pct'] > 0 else '#ef5350'
            st.subheader("🤖 AI Price Forecast")
            st.markdown(f"""
            <div class='metric-box'>
            <b>Model:</b> Linear Regression (Trend Extrapolation)<br>
            <b>Forecast Period:</b> {cfg['fore_days']} trading days<br>
            <br>
            <b>Current Price:</b>   ₹{forecast['current']:,.2f}<br>
            <b>Predicted Price:</b>
            <span style='color:{fc_color}; font-size:1.1em; font-weight:bold'>
                ₹{forecast['predicted']:,.2f}
                ({forecast['chg_pct']:+.1f}%)
                {forecast['direction']}
            </span><br>
            <br>
            <b>95% Range:</b>
            ₹{forecast['lower'][-1]:,.2f} — ₹{forecast['upper'][-1]:,.2f}
            <br>
            <small style='color:#888'>
            ⚠️ Forecast is based on historical trend only.
            Actual prices may vary significantly.
            </small>
            </div>
            """, unsafe_allow_html=True)

        # Analysis Reasoning
        st.subheader("📋 Signal Analysis Breakdown")
        st.caption(
            f"Total signals analyzed: {len(sig['reasons'])} | "
            f"Final score: {sig['score']}/100"
        )

        for reason in sig['reasons']:
            st.write(reason)

    # ════════════════════════════════
    # RIGHT COLUMN
    # ════════════════════════════════
    with right_col:

        # Gauge Chart
        gauge_fig = build_gauge(sig['score'])
        st.plotly_chart(gauge_fig, use_container_width=True)

        # Score bar chart
        indicator_scores = {
            'Moving Averages': min(100, max(0,
                50 + (10 if df['close'].iloc[-1] > df.get('sma_200', pd.Series([df['close'].iloc[-1]])).iloc[-1] else -10)
                   + (8  if df['close'].iloc[-1] > df.get('sma_50',  pd.Series([df['close'].iloc[-1]])).iloc[-1] else -8)
            )),
            'RSI': min(100, max(0,
                50 + (20 - df['rsi'].iloc[-1] / 3.5)
                if 'rsi' in df.columns and not pd.isna(df['rsi'].iloc[-1]) else 50
            )),
            'MACD': min(100, max(0,
                65 if (not pd.isna(df['macd_line'].iloc[-1]) and df['macd_line'].iloc[-1] > 0) else 35
                if 'macd_line' in df.columns else 50
            )),
            'Volume': min(100, max(0,
                50 + (df['volume_ratio'].iloc[-1] - 1) * 15
                if 'volume_ratio' in df.columns and not pd.isna(df['volume_ratio'].iloc[-1]) else 50
            )),
            'Patterns': min(100, max(0,
                50 + sum(
                    5 if v[0] == 'BULLISH' else -5
                    for v in patterns.values()
                )
            )),
        }

        score_fig = build_score_bar(indicator_scores)
        st.plotly_chart(score_fig, use_container_width=True)

        # Key Indicator Values Table
        st.subheader("📊 Key Indicator Values")

        latest = df.iloc[-1]

        def ind_row(label, col, fmt, note_fn):
            if col in df.columns and not pd.isna(latest.get(col, np.nan)):
                val  = float(latest[col])
                note = note_fn(val)
                st.markdown(f"""
                <div class='indicator-row'>
                    <span style='color:#aaa'>{label}</span>
                    <span>
                        <b>{fmt.format(val)}</b>
                        <small style='color:#666; margin-left:6px'>{note}</small>
                    </span>
                </div>
                """, unsafe_allow_html=True)

        ind_row("RSI (14)",       "rsi",          "{:.1f}",
                lambda v: "🔴 Overbought" if v>70 else "🟢 Oversold" if v<30 else "🟡 Neutral")
        ind_row("MACD Line",      "macd_line",    "{:.3f}",
                lambda v: "📈 Bullish"   if v>0  else "📉 Bearish")
        ind_row("MACD Signal",    "macd_signal",  "{:.3f}",  lambda v: "")
        ind_row("ADX",            "adx",          "{:.1f}",
                lambda v: "💪 Strong" if v>25 else "😴 Weak trend")
        ind_row("+DI",            "di_pos",       "{:.1f}",  lambda v: "")
        ind_row("-DI",            "di_neg",       "{:.1f}",  lambda v: "")
        ind_row("Stoch %K",       "stoch_k",      "{:.1f}",
                lambda v: "🔴 OB" if v>80 else "🟢 OS" if v<20 else "")
        ind_row("BB %",           "bb_percent",   "{:.2f}",
                lambda v: "🔴 Near Upper" if v>0.8 else "🟢 Near Lower" if v<0.2 else "🟡 Middle")
        ind_row("ATR (14)",       "atr",          "₹{:.2f}", lambda v: "")
        ind_row("Volume Ratio",   "volume_ratio", "{:.2f}x",
                lambda v: "📈 High" if v>1.5 else "📉 Low" if v<0.7 else "Normal")
        ind_row("MFI",            "mfi",          "{:.1f}",
                lambda v: "🔴 OB" if v>80 else "🟢 OS" if v<20 else "")
        ind_row("CCI",            "cci",          "{:.1f}",
                lambda v: "🔴 OB" if v>100 else "🟢 OS" if v<-100 else "")
        ind_row("Williams %R",    "williams_r",   "{:.1f}",
                lambda v: "🔴 OB" if v>-20 else "🟢 OS" if v<-80 else "")
        ind_row("Volatility",     "volatility",   "{:.1f}%", lambda v: "")
        ind_row("VWAP",           "vwap",         "₹{:,.2f}",
                lambda v: "📈 Above" if float(latest['close']) > v else "📉 Below")

        # Patterns Detected
        st.subheader("🕯️ Patterns Detected")

        if patterns:
            for name, (direction, emoji, desc) in patterns.items():
                p_color = (
                    '#26a69a' if direction == 'BULLISH'
                    else '#ef5350' if direction == 'BEARISH'
                    else '#FFC107'
                )
                st.markdown(f"""
                <div style='padding:6px 0; border-bottom:1px solid #2a2e39'>
                    <span style='color:{p_color}'>
                        {emoji} <b>{name}</b>
                    </span> —
                    <span style='color:{p_color}; font-size:0.85em'>
                        {direction}
                    </span><br>
                    <small style='color:#777'>{desc}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No significant patterns detected in recent candles.")

        # Support & Resistance
        if sr_levels and (sr_levels.get('support') or sr_levels.get('resistance')):
            st.subheader("📏 Support & Resistance")

            for i, lvl in enumerate(sr_levels.get('resistance', [])[:4], 1):
                dist = (lvl - current) / current * 100
                st.markdown(
                    f"<div style='color:#ef5350; padding:3px 0'>"
                    f"🔴 R{i}: <b>₹{lvl:,.2f}</b> "
                    f"<small style='color:#888'>(+{dist:.1f}%)</small></div>",
                    unsafe_allow_html=True
                )

            st.markdown(
                f"<div style='background:#1e222d; padding:6px; border-radius:5px;"
                f"text-align:center; margin:4px 0'>"
                f"📍 <b>₹{current:,.2f}</b> (Current)</div>",
                unsafe_allow_html=True
            )

            for i, lvl in enumerate(sr_levels.get('support', [])[:4], 1):
                dist = (current - lvl) / current * 100
                st.markdown(
                    f"<div style='color:#26a69a; padding:3px 0'>"
                    f"🟢 S{i}: <b>₹{lvl:,.2f}</b> "
                    f"<small style='color:#888'>(-{dist:.1f}%)</small></div>",
                    unsafe_allow_html=True
                )

    st.divider()

    # ── Raw Data Table ─────────────────────────────────────────────────────
    with st.expander("📋 View Raw Data & All Indicators (Last 50 Days)"):
        show_cols = [
            'open', 'high', 'low', 'close', 'volume',
            'sma_20', 'sma_50', 'sma_200',
            'ema_9', 'ema_21',
            'rsi', 'macd_line', 'macd_signal', 'macd_hist',
            'bb_upper', 'bb_middle', 'bb_lower', 'bb_percent',
            'atr', 'adx', 'di_pos', 'di_neg',
            'stoch_k', 'stoch_d',
            'obv', 'mfi', 'cci', 'williams_r',
            'volume_ratio', 'volatility', 'vwap',
        ]
        avail_cols = [c for c in show_cols if c in df.columns]
        st.dataframe(
            df[avail_cols].tail(50).round(3),
            use_container_width=True,
            height=400,
        )

        # Download button
        csv = df[avail_cols].tail(100).round(3).to_csv()
        st.download_button(
            label     = "📥 Download CSV",
            data      = csv,
            file_name = f"{symbol}_analysis.csv",
            mime      = "text/csv",
        )

    # ── Disclaimer ─────────────────────────────────────────────────────────
    st.markdown("""
    <div class='disclaimer'>
    ⚠️ <b>Important Disclaimer:</b>
    This tool is for <b>educational and informational purposes ONLY</b>.
    It does NOT constitute investment advice, financial recommendation, or
    solicitation to buy/sell securities. Stock markets are subject to
    market risks. Past performance does not guarantee future results.
    AI predictions are probabilistic estimates — not guaranteed outcomes.
    Please consult a <b>SEBI-registered financial advisor</b> before
    making any investment decisions. The developers are not responsible
    for any financial losses incurred.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()