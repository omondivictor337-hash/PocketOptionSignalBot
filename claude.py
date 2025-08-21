from BinaryOptionsToolsV2.pocketoption import PocketOptionAsync

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd
import math
import os
import csv
import json
from scipy import stats, signal
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings('ignore')

# =======================
# ENHANCED CONFIG - Exhaustive Rule-based TA
# =======================
@dataclass
class Config:
    SYMBOL: str = "EURUSD_otc"

    # Rolling window
    WINDOW_SECONDS: int = 600  # Increased for better pattern detection
    MAX_TICKS: int = 100000

    # TFs derived from 1s bars
    TF_FAST: int = 1     # 1s base
    TF_MID: int = 5      # 5s aggregate
    TF_SLOW: int = 10    # 10s aggregate
    TF_ANCHOR: int = 60  # 60s anchor timeframe

    # Base weights (dynamic tilts apply)
    W_BASE_FAST: float = 0.22
    W_BASE_MID: float = 0.28
    W_BASE_SLOW: float = 0.25
    W_BASE_MICRO: float = 0.15
    W_BASE_ANCHOR: float = 0.10

    # Smoothing & hysteresis
    SCORE_EMA_ALPHA: float = 0.18
    HYST_BASE_MARGIN: float = 0.04
    HYST_MAX_MARGIN: float = 0.14

    # Microstructure denoising
    USE_KALMAN: bool = True
    KALMAN_Q: float = 1e-6
    KALMAN_R: float = 1e-4
    USE_WAVELET: bool = True
    WAVELET_LEVEL: int = 3
    USE_EMD: bool = True
    EMD_COMPONENTS: int = 3
    USE_SAVGOL: bool = True
    SAVGOL_WINDOW: int = 11
    SAVGOL_POLY: int = 3

    # Advanced microstructure
    TICK_VELOCITY_WINDOW: int = 50
    TICK_ACCELERATION_LAG: int = 10
    ORDER_FLOW_IMBALANCE_WINDOW: int = 100
    MICROSTRUCTURE_NOISE_PERCENTILE: float = 95.0

    # Market Profile
    ENABLE_MARKET_PROFILE: bool = True
    PROFILE_PERIODS: list = [120, 300, 600]  # 2min, 5min, 10min
    VALUE_AREA_PCT: float = 0.70
    POC_PROXIMITY_SCORE: float = 0.05

    # Volume Analysis (synthetic from tick rate)
    ENABLE_VOLUME_ANALYSIS: bool = True
    VOLUME_MA_PERIOD: int = 50
    VOLUME_SPIKE_MULTIPLIER: float = 2.0
    
    # Wyckoff
    ENABLE_WYCKOFF: bool = True
    WYCKOFF_LOOKBACK: int = 300
    
    # Market Regime Detection
    REGIME_LOOKBACK: int = 200
    EFFICIENCY_RATIO_PERIOD: int = 20
    FRACTAL_DIMENSION_PERIOD: int = 30
    
    # Liquidity & Order Flow
    ENABLE_LIQUIDITY_ANALYSIS: bool = True
    LIQUIDITY_LEVELS_COUNT: int = 10
    STOP_HUNT_ATR_MULT: float = 1.5
    
    # Harmonic Patterns
    ENABLE_HARMONICS: bool = True
    HARMONIC_ERROR_PCT: float = 0.05
    
    # Elliott Wave
    ENABLE_ELLIOTT: bool = True
    ELLIOTT_MIN_WAVE_SIZE: float = 0.0003
    
    # Cycle Analysis
    ENABLE_CYCLES: bool = True
    CYCLE_MIN_PERIOD: int = 10
    CYCLE_MAX_PERIOD: int = 100
    DOMINANT_CYCLE_STRENGTH: float = 0.3
    
    # Intraday Seasonality
    ENABLE_SEASONALITY: bool = True
    SEASONALITY_LOOKBACK_DAYS: int = 20
    
    # Advanced Volatility
    VOLATILITY_ESTIMATORS: list = ["close_close", "parkinson", "garman_klass", "rogers_satchell", "yang_zhang"]
    VOLATILITY_PERCENTILE_PERIOD: int = 500
    
    # Multi-timeframe Correlation
    MTF_CORRELATION_THRESHOLD: float = 0.7
    MTF_LAG_PERIODS: int = 5
    
    # Pattern Recognition
    ENABLE_DTW: bool = True
    DTW_TEMPLATE_SIZE: int = 20
    DTW_SIMILARITY_THRESHOLD: float = 0.8
    
    # Signal Quality
    MIN_CONFLUENCE_SCORE: float = 3.0
    SIGNAL_DECAY_HALFLIFE: float = 30.0  # seconds
    SIGNAL_CORRELATION_WINDOW: int = 100
    
    # Advanced Entry
    MOMENTUM_EXHAUSTION_PERCENTILE: float = 90.0
    VOLUME_CLIMAX_PERCENTILE: float = 95.0
    MICRO_PULLBACK_ATR_FRACTION: float = 0.3
    
    # Session-based Analysis
    ENABLE_SESSION_PIVOTS: bool = True
    PIVOT_TYPES: list = ["traditional", "woodie", "camarilla", "fibonacci", "demark"]
    
    # VWAP
    ENABLE_VWAP: bool = True
    VWAP_BANDS_STD: list = [1.0, 2.0, 3.0]
    
    # Correlation Analysis
    ENABLE_CORRELATION: bool = True
    CORRELATION_SYMBOLS: list = ["GBPUSD_otc", "USDJPY_otc"]  # if available
    CORRELATION_WINDOW: int = 100
    
    # News & Events
    ENABLE_TIME_FILTERS: bool = True
    NEWS_BLACKOUT_MINUTES: int = 5
    MAJOR_NEWS_TIMES_UTC: list = [(8,30), (10,0), (13,30), (15,0)]  # Common news times
    
    # Options Greeks proxy
    ENABLE_GREEKS_PROXY: bool = True
    GAMMA_FLIP_LEVELS: list = []  # Define key strike levels if known
    
    # Advanced Indicators
    ENABLE_ADVANCED_OSCILLATORS: bool = True
    
    # Performance Tracking
    TRACK_PATTERN_PERFORMANCE: bool = True
    PERFORMANCE_WINDOW: int = 1000
    
    # Existing parameters (kept)
    HURST_WINDOW_SEC: int = 180
    TICKRATE_WINDOW_SEC: int = 3
    EXPIRY_SECONDS: int = 120
    EXPIRY_OFFSET_SEC: float = 0.0
    
    # Enhanced gating thresholds
    ATR_PCT_MIN: float = 0.0001
    ATR_PCT_MAX: float = 0.0020
    MICRO_ALIGN_MIN: float = 0.06
    
    # Signal emission
    EMIT_SIGNALS: bool = True
    SIGNAL_CONF_THRESHOLD: float = 0.75
    SIGNAL_G_MIN: float = 0.95
    SIGNAL_TF_AGREE_MIN: int = 3  # Increased for 5 timeframes
    SIGNAL_COOLDOWN_SEC: float = 5.0
    
    # Logging
    LOG_DETAILED_CSV: bool = True
    LOG_DIR: str = "logs"
    LOG_FILE: str = "signals_exhaustive.csv"
    LOG_SIGNALS: bool = True
    SIGNALS_FILE: str = "signals.csv"
    
    # Output
    USE_LOCAL_TIME: bool = True
    TIMEZONE_NAME: str | None = None
    PRINT_ONE_PER_SECOND: bool = True

def default_cfg():
    return Config()

CFG = default_cfg()

# =======================
# Time helpers
# =======================
try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

def ts_to_str(ts: float) -> str:
    if not CFG.USE_LOCAL_TIME:
        return datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    if CFG.TIMEZONE_NAME and ZoneInfo:
        try:
            tz = ZoneInfo(CFG.TIMEZONE_NAME)
            return datetime.fromtimestamp(ts, tz=tz).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
    tz = datetime.now().astimezone().tzinfo
    return datetime.fromtimestamp(ts, tz=tz).strftime("%Y-%m-%d %H:%M:%S")

# =======================
# Enhanced Data Structures
# =======================
@dataclass
class SecondBar:
    sec: int
    open: float
    high: float
    low: float
    close: float
    volume: int = 0  # Synthetic volume from tick count
    ticks: int = 0
    buy_ticks: int = 0
    sell_ticks: int = 0

class EnhancedSecondBarRing:
    def __init__(self, window_seconds=600):
        self.window = int(window_seconds)
        self.current = None
        self.bars = deque(maxlen=self.window)
        self.tick_buffer = deque(maxlen=1000)  # For order flow analysis
        
    def update(self, ts: float, price: float):
        sec = int(math.floor(ts))
        
        # Track tick direction
        is_buy = False
        if len(self.tick_buffer) > 0:
            last_price = self.tick_buffer[-1][1]
            is_buy = price >= last_price
        
        self.tick_buffer.append((ts, price, is_buy))
        
        if self.current is None:
            self.current = SecondBar(sec, price, price, price, price, 1, 1, 
                                   1 if is_buy else 0, 0 if is_buy else 1)
            return
            
        if sec == self.current.sec:
            self.current.high = max(self.current.high, price)
            self.current.low = min(self.current.low, price)
            self.current.close = price
            self.current.volume += 1
            self.current.ticks += 1
            if is_buy:
                self.current.buy_ticks += 1
            else:
                self.current.sell_ticks += 1
            return
            
        # New second
        last_close = self.current.close
        self.bars.append(self.current)
        
        # Fill gaps
        fill_sec = self.current.sec + 1
        while fill_sec < sec:
            self.bars.append(SecondBar(fill_sec, last_close, last_close, 
                                     last_close, last_close, 0, 0, 0, 0))
            fill_sec += 1
            
        self.current = SecondBar(sec, price, price, price, price, 1, 1,
                               1 if is_buy else 0, 0 if is_buy else 1)
    
    def dataframe(self):
        rows = []
        for b in self.bars:
            rows.append({
                "timestamp": b.sec, "open": b.open, "high": b.high, 
                "low": b.low, "close": b.close, "volume": b.volume,
                "ticks": b.ticks, "buy_ticks": b.buy_ticks, 
                "sell_ticks": b.sell_ticks
            })
        if self.current:
            rows.append({
                "timestamp": self.current.sec, "open": self.current.open,
                "high": self.current.high, "low": self.current.low,
                "close": self.current.close, "volume": self.current.volume,
                "ticks": self.current.ticks, "buy_ticks": self.current.buy_ticks,
                "sell_ticks": self.current.sell_ticks
            })
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    
    def get_order_flow_imbalance(self, window=100):
        """Calculate order flow imbalance from recent ticks"""
        if len(self.tick_buffer) < 2:
            return 0.0
        
        recent = list(self.tick_buffer)[-window:]
        buy_volume = sum(1 for _, _, is_buy in recent if is_buy)
        sell_volume = len(recent) - buy_volume
        
        total = buy_volume + sell_volume
        if total == 0:
            return 0.0
            
        return (buy_volume - sell_volume) / total

# =======================
# Resilient subscribe
# =======================
async def subscribe_with_bootstrap(api, symbol: str, tries: int = 5):
    last_err = None
    for i in range(tries):
        try:
            if hasattr(api, "start") and callable(getattr(api, "start")):
                await api.start()
            await asyncio.sleep(2 + i)
            stream = await api.subscribe_symbol(symbol)
            return stream
        except Exception as e:
            last_err = e
            print(f"Subscribe attempt {i+1}/{tries} failed: {e}. Retrying...")
            await asyncio.sleep(1 + i)
    raise last_err

# =======================
# Tick parser
# =======================
def parse_tick(event: dict):
    ts = None
    for k in ("timestamp","ts","time"):
        if k in event:
            try:
                ts = float(event[k]); break
            except:
                pass
    if ts is None: return None, None
    if ts > 1e10: ts /= 1000.0
    price = None
    if "price" in event: price = float(event["price"])
    elif "close" in event: price = float(event["close"])
    elif "ask" in event and "bid" in event: price = (float(event["ask"]) + float(event["bid"])) / 2.0
    elif "open" in event: price = float(event["open"])
    return (ts, price) if price is not None else (None, None)

# =======================
# Aggregation
# =======================
def aggregate_scale(df1s: pd.DataFrame, scale_seconds: int):
    if df1s.empty: return df1s.copy()
    g = (df1s["timestamp"] // scale_seconds) * scale_seconds
    agg = df1s.groupby(g, as_index=False).agg(
        timestamp=("timestamp","last"),
        open=("open","first"), high=("high","max"),
        low=("low","min"), close=("close","last"),
        volume=("volume","sum"), ticks=("ticks","sum"),
        buy_ticks=("buy_ticks","sum"), sell_ticks=("sell_ticks","sum")
    )
    return agg
# =======================
# Core indicators (NaN-safe)
# =======================
def ema(s, span): 
    return s.ewm(span=span, adjust=False, min_periods=1).mean()

def wma(s: pd.Series, period: int):
    period = max(1, int(period))
    weights = np.arange(1, period+1)
    return s.rolling(period, min_periods=1).apply(
        lambda x: np.dot(x, weights[-len(x):])/weights[-len(x):].sum(), raw=True)

def sma(s: pd.Series, period: int): 
    return s.rolling(period, min_periods=1).mean()

def compute_rsi(s, period=14):
    d = s.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    rsi = 100 - 100/(1 + up.rolling(period,1).mean()/(dn.rolling(period,1).mean()+1e-12))
    return float(rsi.iloc[-1])

def rsi_series(s, period=14):
    d = s.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    rs = up.ewm(alpha=1/period, adjust=False, min_periods=1).mean()/(
        dn.ewm(alpha=1/period, adjust=False, min_periods=1).mean()+1e-12)
    return 100 - 100/(1 + rs)

def compute_macd(s, fast=12, slow=26, signal=9):
    ef, es = ema(s, fast), ema(s, slow)
    macd = ef - es
    sig = ema(macd, signal)
    return float(macd.iloc[-1]), float(sig.iloc[-1]), float((macd - sig).iloc[-1])

def compute_bollinger(s, window=20, num_std=2):
    roll = s.rolling(window=window, min_periods=1)
    ma = roll.mean().iloc[-1]
    std = roll.std(ddof=0).iloc[-1]
    if not np.isfinite(std): std = 0.0
    return float(ma + num_std*std), float(ma - num_std*std), float(ma), float(std)

def compute_percent_b(c, upper, lower): 
    return float(np.clip((c - lower)/max(upper - lower, 1e-12), 0.0, 1.0))

def compute_stochastic(h, l, c, k_window=14, d_window=3):
    ll = l.rolling(k_window,1).min().iloc[-1]
    hh = h.rolling(k_window,1).max().iloc[-1]
    k = 100.0*(c.iloc[-1]-ll)/max(hh-ll,1e-12)
    k_series = 100.0*(c - l.rolling(k_window,1).min())/(
        (h.rolling(k_window,1).max()-l.rolling(k_window,1).min())+1e-12)
    d = float(k_series.rolling(d_window,1).mean().iloc[-1])
    return float(k), d

def compute_atr(h, l, c, period=14):
    pc = c.shift(1)
    tr = pd.concat([(h-l),(h-pc).abs(),(l-pc).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1/period, adjust=False, min_periods=1).mean().iloc[-1])

def compute_adx(h, l, c, period=14):
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = c.shift(1)
    tr = pd.concat([(h-l),(h-pc).abs(),(l-pc).abs()], axis=1).max(axis=1)
    atr = pd.Series(tr).ewm(alpha=1/period, adjust=False, min_periods=1).mean()
    plus_di = 100*pd.Series(plus_dm).ewm(alpha=1/period, adjust=False, min_periods=1).mean()/(atr+1e-12)
    minus_di= 100*pd.Series(minus_dm).ewm(alpha=1/period, adjust=False, min_periods=1).mean()/(atr+1e-12)
    dx = 100*(plus_di - minus_di).abs()/(plus_di + minus_di + 1e-12)
    adx = dx.ewm(alpha=1/period, adjust=False, min_periods=1).mean()
    return float(adx.iloc[-1]), float(plus_di.iloc[-1]), float(minus_di.iloc[-1])

def compute_cci(h, l, c, window=20):
    tp = (h+l+c)/3.0
    sma_ = tp.rolling(window,1).mean()
    md = tp.rolling(window,1).apply(lambda x: np.mean(np.abs(x-x.mean())), raw=True)
    return float(((tp - sma_)/(0.015*(md+1e-12))).iloc[-1])

def choppiness_index(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr_sum = tr.rolling(n, min_periods=1).sum()
    high_n = h.rolling(n, min_periods=1).max()
    low_n = l.rolling(n, min_periods=1).min()
    rng = (high_n - low_n).replace(0, np.nan)
    ratio = (atr_sum / rng).clip(lower=1e-12).fillna(1e-12)
    denom = np.log10(max(n, 2))
    val_series = 100.0 * np.log10(ratio) / denom
    return float(val_series.iloc[-1])

def zscore(s, window=20):
    roll = s.rolling(window,1)
    m = roll.mean().iloc[-1]
    sd = roll.std(ddof=0).iloc[-1]
    return float((s.iloc[-1]-m)/(sd+1e-12))

def linreg_slope_time(x_sec: np.ndarray, y: np.ndarray):
    if x_sec.size < 2: return 0.0
    x = x_sec - x_sec.mean()
    y = y - y.mean()
    den = (x*x).sum()
    return float(0.0 if den==0 else (x*y).sum()/den)

def heikin_ashi(df):
    ha = df.copy()
    ha['ha_close'] = (df['open']+df['high']+df['low']+df['close'])/4.0
    ha['ha_open'] = 0.0
    for i in range(len(df)):
        ha.iat[i, ha.columns.get_loc('ha_open')] = (
            (ha['ha_open'].iloc[i-1]+ha['ha_close'].iloc[i-1])/2.0 
            if i>0 else (df['open'].iloc[0]+df['close'].iloc[0])/2.0)
    ha['ha_high'] = ha[['ha_open','ha_close','high']].max(axis=1)
    ha['ha_low']  = ha[['ha_open','ha_close','low']].min(axis=1)
    return ha

def compute_supertrend(h, l, c, period=10, multiplier=3.0):
    tr = pd.concat([(h-l),(h-c.shift()).abs(),(l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False, min_periods=1).mean()
    hl2 = (h+l)/2.0
    upper = hl2 + multiplier*atr
    lower = hl2 - multiplier*atr
    fup = upper.copy()
    flo = lower.copy()
    direction = pd.Series(index=c.index, dtype=float)
    for i in range(1, len(c)):
        fup.iloc[i] = min(upper.iloc[i], fup.iloc[i-1]) if c.iloc[i-1] > fup.iloc[i-1] else upper.iloc[i]
        flo.iloc[i] = max(lower.iloc[i], flo.iloc[i-1]) if c.iloc[i-1] < flo.iloc[i-1] else lower.iloc[i]
        if c.iloc[i] > fup.iloc[i-1]: direction.iloc[i] = 1.0
        elif c.iloc[i] < flo.iloc[i-1]: direction.iloc[i] = -1.0
        else: direction.iloc[i] = direction.iloc[i-1] if not np.isnan(direction.iloc[i-1]) else 1.0
    last_dir = float(direction.iloc[-1] if not np.isnan(direction.iloc[-1]) else 1.0)
    return last_dir

def compute_keltner(h, l, c, ema_period=20, atr_period=20, multiplier=2.0):
    mid = ema(c, ema_period)
    tr = pd.concat([(h-l),(h-c.shift()).abs(),(l-c.shift()).abs()], axis=1).max(axis=1)
    atr_val = pd.Series(tr).ewm(alpha=1/atr_period, adjust=False, min_periods=1).mean()
    upper = mid + multiplier*atr_val
    lower = mid - multiplier*atr_val
    return float(upper.iloc[-1]), float(lower.iloc[-1]), float(mid.iloc[-1])

def compute_donchian(h, l, window=20):
    return float(h.rolling(window,1).max().iloc[-1]), float(l.rolling(window,1).min().iloc[-1])

# =======================
# Advanced Signal Filtering
# =======================
def wavelet_denoise(data: np.ndarray, wavelet='db4', level=3):
    """Wavelet denoising using PyWavelets logic"""
    if len(data) < 2**level:
        return data
    
    # Simple wavelet-like decomposition using differences
    denoised = data.copy()
    for i in range(level):
        # High-pass filter (differences)
        diff = np.diff(denoised)
        # Soft thresholding
        threshold = np.std(diff) * np.sqrt(2 * np.log(len(diff)))
        diff_thresh = np.sign(diff) * np.maximum(np.abs(diff) - threshold, 0)
        # Reconstruct
        denoised[1:] = denoised[0] + np.cumsum(diff_thresh)
    
    return denoised

def emd_decomposition(data: np.ndarray, n_imfs=3):
    """Simplified Empirical Mode Decomposition"""
    if len(data) < 10:
        return [data]
    
    imfs = []
    residue = data.copy()
    
    for _ in range(n_imfs):
        # Find local maxima and minima
        d = np.diff(residue)
        d1, d2 = d[:-1], d[1:]
        
        # Find peaks and troughs
        peak_idx = (d1 * d2 < 0) & (d1 > 0)
        trough_idx = (d1 * d2 < 0) & (d1 < 0)
        
        if np.sum(peak_idx) < 2 or np.sum(trough_idx) < 2:
            break
            
        # Create envelope
        peak_locs = np.where(peak_idx)[0] + 1
        trough_locs = np.where(trough_idx)[0] + 1
        
        # Interpolate
        try:
            upper_env = np.interp(np.arange(len(residue)), peak_locs, residue[peak_locs])
            lower_env = np.interp(np.arange(len(residue)), trough_locs, residue[trough_locs])
            mean_env = (upper_env + lower_env) / 2
            
            # Extract IMF
            imf = residue - mean_env
            imfs.append(imf)
            residue = mean_env
        except:
            break
    
    return imfs

def savgol_filter(data: pd.Series, window=11, poly=3):
    """Savitzky-Golay filter"""
    if len(data) < window:
        return data
    
    # Simple polynomial smoothing
    result = data.copy()
    half_window = window // 2
    
    for i in range(half_window, len(data) - half_window):
        window_data = data.iloc[i-half_window:i+half_window+1]
        x = np.arange(len(window_data))
        coeffs = np.polyfit(x, window_data, poly)
        result.iloc[i] = np.polyval(coeffs, half_window)
    
    return result

# =======================
# Robust stats helpers
# =======================
def robust_center_std_last(s: pd.Series, window=20):
    x = s.iloc[-window:] if len(s) >= window else s
    med = float(np.median(x)) if len(x) else 0.0
    mad = float(np.median(np.abs(x - med))) if len(x) else 0.0
    rsd = 1.4826*(mad + 1e-12)
    return med, rsd

def compute_bollinger_robust_last(s: pd.Series, window=20, k=2.0):
    m, rsd = robust_center_std_last(s, window)
    return m + k*rsd, m - k*rsd, m, rsd

def quantile_channel_last(s: pd.Series, window=60, low_q=0.1, high_q=0.9):
    x = s.iloc[-window:] if len(s) >= window else s
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    hi = float(x.quantile(high_q))
    lo = float(x.quantile(low_q))
    mid = (hi + lo)/2.0
    return hi, lo, mid

def percent_rank_of_last(s: pd.Series, window=20):
    if len(s) < 2: return 0.5
    w = s.iloc[-window:] if len(s) >= window else s
    val = w.iloc[-1]
    return float((np.sum(w.values <= val) / len(w)))
# =======================
# Advanced Oscillators
# =======================
def schaff_trend_cycle(c: pd.Series, fast=23, slow=50, k=10, d=3):
    if len(c) < slow + k + d + 2: 
        return 50.0
    macd_line = ema(c, fast) - ema(c, slow)
    macd_min = macd_line.rolling(k, min_periods=1).min()
    macd_max = macd_line.rolling(k, min_periods=1).max()
    stoch_macd = 100.0*(macd_line - macd_min)/((macd_max - macd_min) + 1e-12)
    stc = ema(stoch_macd, d)
    return float(stc.iloc[-1])

def kst_oscillator(c: pd.Series):
    if len(c) < 60: 
        return 0.0
    def roc(series, n): 
        return (series/series.shift(n) - 1.0) * 100.0
    r1 = roc(c, 10).rolling(10, min_periods=1).mean()
    r2 = roc(c, 15).rolling(10, min_periods=1).mean()
    r3 = roc(c, 20).rolling(10, min_periods=1).mean()
    r4 = roc(c, 30).rolling(15, min_periods=1).mean()
    kst = r1 + 2*r2 + 3*r3 + 4*r4
    return float(np.tanh(kst.iloc[-1]/50.0))

def fractal_energy(c: pd.Series, n=100):
    if len(c) < 10:
        return 0.0
    n = min(n, len(c)-1)
    x = c.iloc[-(n+1):].to_numpy(dtype=float)
    rng = abs(x.max() - x.min()) + 1e-12
    vol = np.sum(np.abs(np.diff(x))) + 1e-12
    fe = np.log(rng) / np.log(vol)
    return float((fe - 0.5)*2.0)

# =======================
# Essential Helper Functions
# =======================
def petrosian_fdi(series: pd.Series, n: int = None) -> float:
    if len(series) < 2:
        return 1.0
    if n is None:
        n = len(series)
    n = min(n, len(series))
    x = series.iloc[-n:].to_numpy(dtype=float)
    dx = np.diff(x)
    N_delta = np.sum(np.diff(np.sign(dx)) != 0)
    return float(np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * N_delta))))

def nr7_inside(df: pd.DataFrame) -> tuple:
    if len(df) < 7:
        return False, False
    ranges = (df['high'] - df['low']).iloc[-7:]
    is_nr7 = bool(ranges.iloc[-1] == ranges.min())
    if len(df) >= 2:
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        is_inside = bool(curr['high'] <= prev['high'] and curr['low'] >= prev['low'])
    else:
        is_inside = False
    return is_nr7, is_inside

def efficiency_ratio(series: pd.Series, period: int = 10) -> float:
    if len(series) < period + 1:
        return 0.5
    s = series.iloc[-(period+1):]
    change = abs(s.iloc[-1] - s.iloc[0])
    volatility = np.sum(np.abs(np.diff(s))) + 1e-12
    return float(change / volatility)

def compute_starc(h: pd.Series, l: pd.Series, c: pd.Series, 
                  ema_period: int = 20, atr_period: int = 20, 
                  multiplier: float = 2.0) -> tuple:
    mid = ema(c, ema_period)
    atr = compute_atr(h, l, c, atr_period)
    upper = mid + multiplier * atr
    lower = mid - multiplier * atr
    return float(upper.iloc[-1]), float(lower.iloc[-1]), float(mid.iloc[-1])

def chandelier_exits(h: pd.Series, l: pd.Series, c: pd.Series, 
                     period: int = 22, multiplier: float = 3.0) -> tuple:
    atr = compute_atr(h, l, c, period)
    highest = h.rolling(period, min_periods=1).max()
    lowest = l.rolling(period, min_periods=1).min()
    long_exit = highest - multiplier * atr
    short_exit = lowest + multiplier * atr
    return float(long_exit.iloc[-1]), float(short_exit.iloc[-1])

def connors_rsi(c: pd.Series, rsi_period: int = 3, 
                streak_period: int = 2, rank_period: int = 100) -> float:
    if len(c) < max(rsi_period, streak_period, rank_period) + 2:
        return 50.0
    
    # Component 1: Regular RSI
    rsi1 = compute_rsi(c, rsi_period)
    
    # Component 2: RSI of streak
    streak = pd.Series(index=c.index, dtype=float)
    streak.iloc[0] = 0
    for i in range(1, len(c)):
        if c.iloc[i] > c.iloc[i-1]:
            streak.iloc[i] = max(0, streak.iloc[i-1]) + 1
        elif c.iloc[i] < c.iloc[i-1]:
            streak.iloc[i] = min(0, streak.iloc[i-1]) - 1
        else:
            streak.iloc[i] = 0
    rsi2 = compute_rsi(streak, streak_period)
    
    # Component 3: Percent rank
    pct_rank = percent_rank_of_last(c, rank_period) * 100
    
    # Average
    return float((rsi1 + rsi2 + pct_rank) / 3.0)

def bb_width_percentile(c: pd.Series, window: int = 20, 
                       pct_window: int = 120) -> tuple:
    if len(c) < max(window, pct_window):
        return 50.0, 0.0
    
    _, _, _, std = compute_bollinger(c, window, 2)
    bbw = 2 * 2 * std  # 2 * num_std * std
    
    # Calculate percentile rank of current width
    bbw_series = c.rolling(window, min_periods=1).std() * 4
    bbw_recent = bbw_series.iloc[-pct_window:] if len(bbw_series) >= pct_window else bbw_series
    percentile = float((bbw_recent <= bbw).sum() / len(bbw_recent) * 100)
    
    return percentile, float(bbw)

def rsi_divergence(h: pd.Series, l: pd.Series, c: pd.Series, 
                   period: int = 14) -> int:
    if len(c) < period + 10:
        return 0
    
    rsi = rsi_series(c, period)
    
    # Find recent high/low
    recent_bars = 20
    if len(c) < recent_bars:
        return 0
    
    # Price highs/lows
    price_high_idx = h.iloc[-recent_bars:].idxmax()
    price_low_idx = l.iloc[-recent_bars:].idxmin()
    
    # Check for divergence at recent high
    if price_high_idx == len(h) - 1:  # Most recent bar is a high
        # Look for previous high
        prev_highs = h.iloc[-recent_bars:-1]
        if len(prev_highs) > 0:
            prev_high_idx = prev_highs.idxmax()
            if h.iloc[-1] > h.iloc[prev_high_idx] and rsi.iloc[-1] < rsi.iloc[prev_high_idx]:
                return -1  # Bearish divergence
    
    # Check for divergence at recent low
    if price_low_idx == len(l) - 1:  # Most recent bar is a low
        # Look for previous low
        prev_lows = l.iloc[-recent_bars:-1]
        if len(prev_lows) > 0:
            prev_low_idx = prev_lows.idxmin()
            if l.iloc[-1] < l.iloc[prev_low_idx] and rsi.iloc[-1] > rsi.iloc[prev_low_idx]:
                return 1  # Bullish divergence
    
    return 0

def estimate_hurst(ts_arr: np.ndarray, pr_arr: np.ndarray, 
                   window_sec: int) -> float:
    if ts_arr.size < 10:
        return 0.5
    
    # Get data within window
    cutoff = ts_arr[-1] - window_sec
    idx = np.searchsorted(ts_arr, cutoff, side='left')
    prices = pr_arr[idx:]
    
    if prices.size < 10:
        return 0.5
    
    # Log returns
    log_returns = np.diff(np.log(prices + 1e-12))
    if log_returns.size < 4:
        return 0.5
    
    # R/S analysis
    n = log_returns.size
    max_k = min(n // 2, 20)
    if max_k < 4:
        return 0.5
    
    rs_values = []
    k_values = []
    
    for k in range(4, max_k + 1):
        # Divide into chunks
        n_chunks = n // k
        if n_chunks < 1:
            continue
        
        rs_chunk = []
        for i in range(n_chunks):
            chunk = log_returns[i*k:(i+1)*k]
            if len(chunk) < 2:
                continue
            
            # Mean-adjusted
            mean_chunk = np.mean(chunk)
            y = np.cumsum(chunk - mean_chunk)
            
            # Range
            R = np.max(y) - np.min(y)
            S = np.std(chunk, ddof=1) + 1e-12
            
            rs_chunk.append(R / S)
        
        if rs_chunk:
            rs_values.append(np.mean(rs_chunk))
            k_values.append(k)
    
    if len(rs_values) < 2:
        return 0.5
    
    # Log-log regression
    log_k = np.log(k_values)
    log_rs = np.log(rs_values)
    
    # Fit line
    A = np.vstack([log_k, np.ones(len(log_k))]).T
    try:
        H, _ = np.linalg.lstsq(A, log_rs, rcond=None)[0]
        return float(np.clip(H, 0.0, 1.0))
    except:
        return 0.5
# =======================
# Microstructure Analysis
# =======================
def micro_score(ts_arr: np.ndarray, pr_arr: np.ndarray, 
                window_ticks: int, weight: float = 1.0) -> tuple:
    if ts_arr.size < 10:
        return 0.0, {"vel": 0.0, "imb": 0.0, "run": 0.0, "vol": 0.0}
    
    # Get window
    w = min(window_ticks, ts_arr.size)
    ts_w = ts_arr[-w:]
    pr_w = pr_arr[-w:]
    
    # Kalman filter (if enabled)
    if CFG.USE_KALMAN:
        pr_filtered = np.zeros_like(pr_w)
        P = 1.0
        x = pr_w[0]
        
        for i in range(len(pr_w)):
            # Predict
            P = P + CFG.KALMAN_Q
            
            # Update
            K = P / (P + CFG.KALMAN_R)
            x = x + K * (pr_w[i] - x)
            P = (1 - K) * P
            
            pr_filtered[i] = x
        
        pr_w = pr_filtered
    
    # Returns
    if pr_w.size < 2:
        return 0.0, {"vel": 0.0, "imb": 0.0, "run": 0.0, "vol": 0.0}
    
    returns = np.diff(pr_w) / pr_w[:-1]
    
    # Hampel filter on returns
    if CFG.USE_HAMPEL_MICRO and returns.size >= CFG.HAMPEL_K * 2:
        filtered_returns = []
        k = CFG.HAMPEL_K
        
        for i in range(len(returns)):
            start = max(0, i - k)
            end = min(len(returns), i + k + 1)
            window = returns[start:end]
            
            if len(window) < 3:
                filtered_returns.append(returns[i])
                continue
            
            median = np.median(window)
            mad = np.median(np.abs(window - median))
            threshold = CFG.HAMPEL_NSIGMA * 1.4826 * mad
            
            if abs(returns[i] - median) > threshold:
                filtered_returns.append(median)
            else:
                filtered_returns.append(returns[i])
        
        returns = np.array(filtered_returns)
    
    # Velocity (momentum)
    vel = np.mean(returns) if returns.size > 0 else 0.0
    
    # Imbalance (buy vs sell pressure)
    up_moves = np.sum(returns > 0)
    down_moves = np.sum(returns < 0)
    total_moves = up_moves + down_moves
    imb = (up_moves - down_moves) / max(total_moves, 1)
    
    # Run length
    if returns.size > 0:
        signs = np.sign(returns)
        run = 1
        for i in range(len(signs) - 2, -1, -1):
            if signs[i] == signs[-1]:
                run += 1
            else:
                break
        run_score = run / max(len(signs), 1)
    else:
        run_score = 0.0
    
    # Volatility
    vol = np.std(returns) if returns.size > 1 else 0.0
    
    # Composite score
    score = (0.4 * np.tanh(vel * 100) +
             0.3 * imb +
             0.2 * np.tanh(run_score * 2) +
             0.1 * np.tanh((0.001 - vol) * 100))
    
    score = float(np.clip(score * weight, -1.0, 1.0))
    
    meta = {
        "vel": float(vel),
        "imb": float(imb),
        "run": float(run_score),
        "vol": float(vol)
    }
    
    return score, meta

# =======================
# Advanced Volatility Estimators
# =======================
def volatility_parkinson(h: pd.Series, l: pd.Series, period=20):
    """Parkinson volatility estimator"""
    if len(h) < period:
        return 0.0
    hl_ratio = np.log(h / l)
    factor = 1.0 / (4.0 * np.log(2.0))
    vol = np.sqrt(factor * (hl_ratio**2).rolling(period).mean())
    return float(vol.iloc[-1])

def volatility_garman_klass(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, period=20):
    """Garman-Klass volatility estimator"""
    if len(o) < period:
        return 0.0
    hl = np.log(h / l)
    co = np.log(c / o)
    vol = np.sqrt(0.5 * (hl**2).rolling(period).mean() - 
                  (2*np.log(2)-1) * (co**2).rolling(period).mean())
    return float(vol.iloc[-1])

def volatility_rogers_satchell(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, period=20):
    """Rogers-Satchell volatility estimator"""
    if len(o) < period:
        return 0.0
    hc = np.log(h / c)
    ho = np.log(h / o)
    lc = np.log(l / c)
    lo = np.log(l / o)
    rs = hc * ho + lc * lo
    vol = np.sqrt(rs.rolling(period).mean())
    return float(vol.iloc[-1])

def volatility_yang_zhang(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, period=20):
    """Yang-Zhang volatility estimator"""
    if len(o) < period + 1:
        return 0.0
    
    # Overnight volatility
    oc = np.log(o / c.shift(1))
    oc_var = oc.rolling(period).var()
    
    # Open-to-close volatility
    co = np.log(c / o)
    co_var = co.rolling(period).var()
    
    # Rogers-Satchell component
    rs_vol = volatility_rogers_satchell(o, h, l, c, period)
    
    # Combine components
    k = 0.34 / (1.34 + (period + 1) / (period - 1))
    vol = np.sqrt(oc_var + k * co_var + (1 - k) * rs_vol**2)
    return float(vol.iloc[-1])

# =======================
# VWAP and Pivot Points
# =======================
def compute_vwap(df: pd.DataFrame, anchor='session'):
    """Volume-Weighted Average Price with bands"""
    if 'volume' not in df.columns or len(df) < 2:
        return {'vwap': float(df['close'].iloc[-1]), 'upper1': 0, 'lower1': 0, 
                'upper2': 0, 'lower2': 0, 'upper3': 0, 'lower3': 0}
    
    # Use synthetic volume if needed
    v = df['volume'].replace(0, 1)
    tp = (df['high'] + df['low'] + df['close']) / 3.0
    
    # Calculate VWAP
    cum_vol = v.cumsum()
    cum_tp_vol = (tp * v).cumsum()
    vwap = cum_tp_vol / cum_vol
    
    # Calculate standard deviation bands
    vwap_var = ((tp - vwap) ** 2 * v).cumsum() / cum_vol
    vwap_std = np.sqrt(vwap_var)
    
    last_vwap = float(vwap.iloc[-1])
    last_std = float(vwap_std.iloc[-1])
    
    return {
        'vwap': last_vwap,
        'upper1': last_vwap + last_std,
        'lower1': last_vwap - last_std,
        'upper2': last_vwap + 2 * last_std,
        'lower2': last_vwap - 2 * last_std,
        'upper3': last_vwap + 3 * last_std,
        'lower3': last_vwap - 3 * last_std
    }

def compute_pivot_points(h: float, l: float, c: float, type='traditional'):
    """Calculate various pivot point types"""
    if type == 'traditional':
        p = (h + l + c) / 3.0
        r1 = 2 * p - l
        s1 = 2 * p - h
        r2 = p + (h - l)
        s2 = p - (h - l)
        r3 = h + 2 * (p - l)
        s3 = l - 2 * (h - p)
        return {'p': p, 'r1': r1, 'r2': r2, 'r3': r3, 's1': s1, 's2': s2, 's3': s3}
    
    elif type == 'woodie':
        p = (h + l + 2 * c) / 4.0
        r1 = 2 * p - l
        s1 = 2 * p - h
        r2 = p + (h - l)
        s2 = p - (h - l)
        return {'p': p, 'r1': r1, 'r2': r2, 's1': s1, 's2': s2}
    
    elif type == 'camarilla':
        p = (h + l + c) / 3.0
        r1 = c + (h - l) * 1.1 / 12.0
        s1 = c - (h - l) * 1.1 / 12.0
        r2 = c + (h - l) * 1.1 / 6.0
        s2 = c - (h - l) * 1.1 / 6.0
        r3 = c + (h - l) * 1.1 / 4.0
        s3 = c - (h - l) * 1.1 / 4.0
        r4 = c + (h - l) * 1.1 / 2.0
        s4 = c - (h - l) * 1.1 / 2.0
        return {'p': p, 'r1': r1, 'r2': r2, 'r3': r3, 'r4': r4, 
                's1': s1, 's2': s2, 's3': s3, 's4': s4}
    
    elif type == 'fibonacci':
        p = (h + l + c) / 3.0
        r1 = p + 0.382 * (h - l)
        s1 = p - 0.382 * (h - l)
        r2 = p + 0.618 * (h - l)
        s2 = p - 0.618 * (h - l)
        r3 = p + 1.000 * (h - l)
        s3 = p - 1.000 * (h - l)
        return {'p': p, 'r1': r1, 'r2': r2, 'r3': r3, 's1': s1, 's2': s2, 's3': s3}
    
    elif type == 'demark':
        x = c + c + h + l
        p = x / 4.0
        r1 = x / 2.0 - l
        s1 = x / 2.0 - h
        return {'p': p, 'r1': r1, 's1': s1}

# =======================
# Additional Momentum Indicators
# =======================
def compute_relative_vigor_index(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, period=10):
    """Relative Vigor Index"""
    if len(o) < period + 3:
        return 0.0, 0.0
    
    co = c - o
    hl = h - l
    
    # 4-period symmetrically weighted moving average
    numerator = (co + 2*co.shift(1) + 2*co.shift(2) + co.shift(3)) / 6.0
    denominator = (hl + 2*hl.shift(1) + 2*hl.shift(2) + hl.shift(3)) / 6.0
    
    # RVI calculation
    rvi = numerator.rolling(period).sum() / (denominator.rolling(period).sum() + 1e-12)
    
    # Signal line (4-period weighted average of RVI)
    signal = (rvi + 2*rvi.shift(1) + 2*rvi.shift(2) + rvi.shift(3)) / 6.0
    
    return float(rvi.iloc[-1]), float(signal.iloc[-1])

def compute_chande_momentum_oscillator(c: pd.Series, period=14):
    """Chande Momentum Oscillator"""
    if len(c) < period + 1:
        return 0.0
    
    diff = c.diff()
    up = diff.clip(lower=0)
    down = -diff.clip(upper=0)
    
    sum_up = up.rolling(period).sum()
    sum_down = down.rolling(period).sum()
    
    cmo = 100 * (sum_up - sum_down) / (sum_up + sum_down + 1e-12)
    return float(cmo.iloc[-1])

def compute_intraday_momentum_index(o: pd.Series, c: pd.Series, period=14):
    """Intraday Momentum Index"""
    if len(o) < period + 1:
        return 0.0
    
    gains = pd.Series(np.where(c > o, c - o, 0), index=c.index)
    losses = pd.Series(np.where(c < o, o - c, 0), index=c.index)
    
    sum_gains = gains.rolling(period).sum()
    sum_losses = losses.rolling(period).sum()
    
    imi = 100 * sum_gains / (sum_gains + sum_losses + 1e-12)
    return float(imi.iloc[-1])

def compute_volume_weighted_rsi(c: pd.Series, v: pd.Series, period=14):
    """Volume-Weighted RSI"""
    if len(c) < period + 1:
        return 0.0
    
    diff = c.diff()
    up = diff.clip(lower=0) * v
    down = -diff.clip(upper=0) * v
    
    avg_up = up.rolling(period).sum() / v.rolling(period).sum()
    avg_down = down.rolling(period).sum() / v.rolling(period).sum()
    
    rs = avg_up / (avg_down + 1e-12)
    vw_rsi = 100 - 100 / (1 + rs)
    
    return float(vw_rsi.iloc[-1])
# =======================
# Candle patterns (basic + extra set)
# =======================
def detect_candlestick_pattern(df):
    if len(df) < 2: return 0.0
    prev, curr = df.iloc[-2], df.iloc[-1]
    body = abs(curr['close']-curr['open'])
    total= max(curr['high']-curr['low'],1e-12)
    upper= curr['high']-max(curr['open'],curr['close'])
    lower= min(curr['open'],curr['close'])-curr['low']
    if (curr['close']>curr['open'] and prev['close']<prev['open'] and 
        curr['close']>prev['open'] and curr['open']<prev['close']): return 1.0
    if (curr['close']<curr['open'] and prev['close']>prev['open'] and 
        curr['close']<prev['open'] and curr['open']>prev['close']): return -1.0
    if body < 0.1*total: return 0.3
    if lower>2*body and upper<body: return 0.7
    if upper>2*body and lower<body: return -0.7
    return 0.0

def candle_patterns_full(df: pd.DataFrame) -> dict:
    out = {k: 0.0 for k in ["pa_engulf","pa_star","pa_pinbar","pa_tweezer","pa_maru",
                            "pa_belthold","pa_kicker","pa_inside","pa_outside","pa_doji"]}
    if len(df) < 5: return out
    p = df.iloc[-5:].copy()
    def is_bull(r): return r["close"] > r["open"]
    def is_bear(r): return r["close"] < r["open"]
    c1,c2,c3,c4,c5 = [p.iloc[i] for i in range(len(p))]
    b5 = abs(c5["close"]-c5["open"])
    rng5 = max(c5["high"]-c5["low"], 1e-12)
    up5 = c5["high"] - max(c5["open"], c5["close"])
    lo5 = min(c5["open"], c5["close"]) - c5["low"]

    # Engulfing
    if is_bull(c5) and is_bear(c4) and c5["close"] > c4["open"] and c5["open"] < c4["close"]:
        out["pa_engulf"] += 0.8
    if is_bear(c5) and is_bull(c4) and c5["close"] < c4["open"] and c5["open"] > c4["close"]:
        out["pa_engulf"] -= 0.8
    # Morning/Evening star
    if (is_bear(c3) and abs(c4["close"]-c4["open"]) < 0.25*(c4["high"]-c4["low"]+1e-9) and 
        is_bull(c5) and c5["close"] > np.median([c3["open"],c3["close"]])):
        out["pa_star"] += 0.7
    if (is_bull(c3) and abs(c4["close"]-c4["open"]) < 0.25*(c4["high"]-c4["low"]+1e-9) and 
        is_bear(c5) and c5["close"] < np.median([c3["open"],c3["close"]])):
        out["pa_star"] -= 0.7
    # Pin bars
    if lo5 > 2*b5 and up5 < b5 and b5 < 0.35*rng5: out["pa_pinbar"] += 0.6
    if up5 > 2*b5 and lo5 < b5 and b5 < 0.35*rng5: out["pa_pinbar"] -= 0.6
    # Tweezers
    if abs(c5["high"] - c4["high"]) <= 0.0003*max(c5["high"],1) and is_bear(c5): 
        out["pa_tweezer"] -= 0.4
    if abs(c5["low"] - c4["low"]) <= 0.0003*max(c5["low"],1) and is_bull(c5): 
        out["pa_tweezer"] += 0.4
    # Marubozu
    if b5 >= 0.9*rng5: out["pa_maru"] += (0.5 if is_bull(c5) else -0.5)
    # Belt-hold
    if is_bull(c5) and abs(c5["open"] - c5["low"]) <= 0.1*rng5 and b5 > 0.6*rng5: 
        out["pa_belthold"] += 0.5
    if is_bear(c5) and abs(c5["open"] - c5["high"]) <= 0.1*rng5 and b5 > 0.6*rng5: 
        out["pa_belthold"] -= 0.5
    # Kicker (gap-like)
    if is_bull(c5) and c5["open"] > c4["high"]: out["pa_kicker"] += 0.6
    if is_bear(c5) and c5["open"] < c4["low"]:  out["pa_kicker"] -= 0.6
    # Inside/Outside
    if c5["high"] <= c4["high"] and c5["low"] >= c4["low"]: 
        out["pa_inside"] = 0.3 if is_bull(c5) else -0.3
    if c5["high"] >= c4["high"] and c5["low"] <= c4["low"]: 
        out["pa_outside"] = 0.3 if is_bull(c5) else -0.3
    # Doji
    if b5 < 0.1*rng5 and up5 > b5 and lo5 > b5: out["pa_doji"] = 0.2
    return out

def candle_patterns_extra(df: pd.DataFrame) -> dict:
    # Heuristic versions that work without true gaps
    keys = ["three_inside","three_outside","rising_three","falling_three",
            "abandoned_baby","counterattack","tasuki_up","tasuki_down","mat_hold"]
    out = {k:0.0 for k in keys}
    if len(df) < 6: return out
    c = df.iloc[-6:].reset_index(drop=True)
    def is_bull(i): return c.loc[i,"close"] > c.loc[i,"open"]
    def is_bear(i): return c.loc[i,"close"] < c.loc[i,"open"]
    def body(i): return abs(c.loc[i,"close"]-c.loc[i,"open"])
    # Three inside/outside up/down (loose)
    if is_bear(3) and body(2) < body(3)*0.6 and is_bull(4) and c.loc[4,"close"]>c.loc[3,"open"]:
        out["three_inside"] += 0.5
    if is_bull(3) and body(2) < body(3)*0.6 and is_bear(4) and c.loc[4,"close"]<c.loc[3,"open"]:
        out["three_inside"] -= 0.5
    if is_bull(2) and is_bull(3) and is_bull(4): out["three_outside"] += 0.3
    if is_bear(2) and is_bear(3) and is_bear(4): out["three_outside"] -= 0.3
    # Rising/Falling three (trend pause)
    if (is_bull(1) and all(c.loc[i,"high"]<c.loc[1,"high"] and 
        c.loc[i,"low"]>c.loc[1,"low"] for i in [2,3,4]) and is_bull(5)):
        out["rising_three"] += 0.5
    if (is_bear(1) and all(c.loc[i,"high"]<c.loc[1,"high"] and 
        c.loc[i,"low"]>c.loc[1,"low"] for i in [2,3,4]) and is_bear(5)):
        out["falling_three"] -= 0.5
    # Abandoned baby (approx: micro "gap" + doji + reversal)
    if (body(2)>body(1)*1.2 and body(4)>body(3)*1.2 and 
        abs(c.loc[3,"close"]-c.loc[3,"open"])<0.15*(c.loc[3,"high"]-c.loc[3,"low"]+1e-9)):
        if is_bull(4) and is_bear(2): out["abandoned_baby"] += 0.4
        if is_bear(4) and is_bull(2): out["abandoned_baby"] -= 0.4
    # Counterattack (close near previous close in reversal)
    if abs(c.loc[4,"close"]-c.loc[3,"close"])<0.15*(c.loc[3,"high"]-c.loc[3,"low"]+1e-9):
        out["counterattack"] += (0.3 if is_bull(4) else -0.3)
    # Tasuki / Mat hold (loose)
    if is_bull(2) and is_bull(3) and is_bull(4) and body(3)<body(2) and body(4)>body(3): 
        out["mat_hold"] += 0.3
    if is_bear(2) and is_bear(3) and is_bear(4) and body(3)<body(2) and body(4)>body(3): 
        out["mat_hold"] -= 0.3
    # Tasuki ups/downs pseudo-gaps
    if is_bull(2) and is_bear(3) and c.loc[3,"open"]>c.loc[2,"close"] and is_bull(4): 
        out["tasuki_up"] += 0.3
    if is_bear(2) and is_bull(3) and c.loc[3,"open"]<c.loc[2,"close"] and is_bear(4): 
        out["tasuki_down"] -= 0.3
    return out
# =======================
# ZigZag swings
# =======================
def zigzag_swings(h: pd.Series, l: pd.Series, c: pd.Series, pct=0.001, atr_mult=0.5, min_bars=3):
    n = len(c)
    if n < min_bars + 3:
        return []
    # dynamic threshold in price units
    atr_est = compute_atr(h, l, c, period=min(14, max(3, n//10)))
    th = max(pct * float(c.iloc[-1]), atr_mult * atr_est)
    pivots = []
    last_p = float(c.iloc[0])
    last_i = 0
    dir_up = None
    extreme_p = last_p
    extreme_i = 0
    for i in range(1, n):
        px = float(c.iloc[i])
        if dir_up is None:
            if px >= last_p + th:
                dir_up = True
                extreme_p = px
                extreme_i = i
            elif px <= last_p - th:
                dir_up = False
                extreme_p = px
                extreme_i = i
            if abs(px - last_p) > 0:
                last_p = px
        else:
            if dir_up:
                if px > extreme_p:
                    extreme_p = px
                    extreme_i = i
                elif extreme_p - px >= th and (i - extreme_i) >= min_bars:
                    pivots.append((extreme_i, extreme_p, 'H'))
                    dir_up = False
                    extreme_p = px
                    extreme_i = i
            else:
                if px < extreme_p:
                    extreme_p = px
                    extreme_i = i
                elif px - extreme_p >= th and (i - extreme_i) >= min_bars:
                    pivots.append((extreme_i, extreme_p, 'L'))
                    dir_up = True
                    extreme_p = px
                    extreme_i = i
    # ensure last swing recorded
    if dir_up is not None and (n-1 - extreme_i) >= 1:
        pivots.append((extreme_i, extreme_p, 'H' if dir_up else 'L'))
    # keep last 12 pivots
    return pivots[-12:]

# =======================
# Divergences (regular/hidden) + MACD hist slope divergence
# =======================
def divergence_scores(h: pd.Series, l: pd.Series, c: pd.Series, pivots):
    # Build oscillators
    rsi = rsi_series(c, 14)
    macd_line = ema(c, 12) - ema(c, 26)
    st_k = 100.0*(c - l.rolling(14,1).min())/((h.rolling(14,1).max()-l.rolling(14,1).min())+1e-12)
    res = {"div_rsi":0.0,"hid_rsi":0.0,"div_macd":0.0,"hid_macd":0.0,
           "div_stoch":0.0,"hid_stoch":0.0,"macd_hist_slope_div":0.0}
    if len(pivots) < 4 or len(c) < 20:
        return res
    # last two highs and last two lows
    highs = [(i,p) for (i,p,k) in pivots if k=='H']
    lows  = [(i,p) for (i,p,k) in pivots if k=='L']
    def last2(arr): 
        return (arr[-2], arr[-1]) if len(arr) >= 2 else (None, None)
    (hA, hB) = last2(highs)
    (lA, lB) = last2(lows)
    # regular: price HH + osc LH -> bearish; price LL + osc HL -> bullish
    if hA and hB:
        i1, p1 = hA; i2, p2 = hB
        if p2 > p1:
            if rsi.iloc[i2] < rsi.iloc[i1]: res["div_rsi"] -= 0.6
            if macd_line.iloc[i2] < macd_line.iloc[i1]: res["div_macd"] -= 0.5
            if st_k.iloc[i2] < st_k.iloc[i1]: res["div_stoch"] -= 0.4
    if lA and lB:
        i1, p1 = lA; i2, p2 = lB
        if p2 < p1:
            if rsi.iloc[i2] > rsi.iloc[i1]: res["div_rsi"] += 0.6
            if macd_line.iloc[i2] > macd_line.iloc[i1]: res["div_macd"] += 0.5
            if st_k.iloc[i2] > st_k.iloc[i1]: res["div_stoch"] += 0.4
    # hidden: price HL + osc LL -> bullish; price LH + osc HH -> bearish
    if CFG.ENABLE_HIDDEN_DIVERGENCES:
        if lA and lB:
            i1,p1 = lA; i2,p2 = lB
            if p2 > p1 and rsi.iloc[i2] < rsi.iloc[i1]: res["hid_rsi"] += 0.4
            if p2 > p1 and macd_line.iloc[i2] < macd_line.iloc[i1]: res["hid_macd"] += 0.3
            if p2 > p1 and st_k.iloc[i2] < st_k.iloc[i1]: res["hid_stoch"] += 0.25
        if hA and hB:
            i1,p1 = hA; i2,p2 = hB
            if p2 < p1 and rsi.iloc[i2] > rsi.iloc[i1]: res["hid_rsi"] -= 0.4
            if p2 < p1 and macd_line.iloc[i2] > macd_line.iloc[i1]: res["hid_macd"] -= 0.3
            if p2 < p1 and st_k.iloc[i2] > st_k.iloc[i1]: res["hid_stoch"] -= 0.25
    # MACD histogram slope divergence
    if CFG.ENABLE_MACD_HIST_DIVERGENCE:
        macd, sig, hist = compute_macd(c)
        # approximate slope over last 5 bars
        hist_series = (ema(c, 12) - ema(c, 26)) - ema(ema(c, 12) - ema(c, 26), 9)
        if len(hist_series) >= 6:
            s = float(hist_series.iloc[-1] - hist_series.iloc[-6])
            # if last pivot was HH but hist slope down => bearish
            if hB and hA and hB[1] > hA[1] and s < 0: res["macd_hist_slope_div"] -= 0.3
            if lB and lA and lB[1] < lA[1] and s > 0: res["macd_hist_slope_div"] += 0.3
    return res

# =======================
# Chart patterns via ZigZag
# =======================
def detect_double_triple(pivots, tol_frac=0.0007):
    out = {"double":0, "triple":0}
    highs = [(i,p) for (i,p,k) in pivots if k=='H']
    lows  = [(i,p) for (i,p,k) in pivots if k=='L']
    def near(a,b): return abs(a-b) <= tol_frac*max((a+b)/2.0, 1e-12)
    # double top/bottom
    if len(highs) >= 2:
        a,b = highs[-2], highs[-1]
        if near(a[1], b[1]): out["double"] -= 0.6
    if len(lows) >= 2:
        a,b = lows[-2], lows[-1]
        if near(a[1], b[1]): out["double"] += 0.6
    # triple (last 3)
    if len(highs) >= 3:
        a,b,c = highs[-3], highs[-2], highs[-1]
        if near(a[1], b[1]) and near(b[1], c[1]): out["triple"] -= 0.5
    if len(lows) >= 3:
        a,b,c = lows[-3], lows[-2], lows[-1]
        if near(a[1], b[1]) and near(b[1], c[1]): out["triple"] += 0.5
    return out

def detect_head_shoulders(pivots, tol_sym=0.002):
    # Simple H&S: H1 < H2 > H3 and neckline across L1, L2
    out = {"hs":0}
    highs = [(i,p) for (i,p,k) in pivots if k=='H']
    lows  = [(i,p) for (i,p,k) in pivots if k=='L']
    if len(highs) >= 3 and len(lows) >= 2:
        h1,h2,h3 = highs[-3], highs[-2], highs[-1]
        l1,l2 = lows[-2], lows[-1]
        if h2[1] > h1[1] and h2[1] > h3[1]:
            neck = (l1[1] + l2[1])/2.0
            if h3[0] > l2[0] and h1[0] < l1[0]:
                out["hs"] -= 0.7  # bearish H&S
        # Inverse H&S
        if len(lows) >= 3 and len(highs) >= 2:
            l1,l2,l3 = lows[-3], lows[-2], lows[-1]
            h1,h2 = highs[-2], highs[-1]
            if l2[1] < l1[1] and l2[1] < l3[1]:
                neck = (h1[1] + h2[1])/2.0
                if l3[0] > h2[0] and l1[0] < h1[0]:
                    out["hs"] += 0.7
    return out

def detect_triangle_wedge(pivots):
    out = {"triangle_break":0, "wedge_break":0, "flag":0}
    if len(pivots) < 6: return out
    highs = [(i,p) for (i,p,k) in pivots if k=='H']
    lows  = [(i,p) for (i,p,k) in pivots if k=='L']
    if len(highs) >= 3 and len(lows) >= 3:
        xs_hi = np.array([i for i,_ in highs[-3:]], dtype=float)
        ys_hi = np.array([p for _,p in highs[-3:]], dtype=float)
        xs_lo = np.array([i for i,_ in lows[-3:]], dtype=float)
        ys_lo = np.array([p for _,p in lows[-3:]], dtype=float)
        def fit(x,y):
            x0 = x - x.mean(); den = (x0*x0).sum()
            m = 0.0 if den==0 else float((x0*y).sum()/den); b=float(y.mean())
            return m,b
        m_hi,b_hi=fit(xs_hi, ys_hi); m_lo,b_lo=fit(xs_lo, ys_lo)
        # Converging lines -> triangle
        if m_hi < 0 and m_lo > 0:
            # breakout if last close > upper line or < lower line
            x_last = max(xs_hi[-1], xs_lo[-1])
            up = m_hi*x_last + b_hi; lo = m_lo*x_last + b_lo
            # approximate close equals last pivot price
            last_price = (highs[-1][1] + lows[-1][1])/2.0
            if last_price > up: out["triangle_break"] += 0.4
            if last_price < lo: out["triangle_break"] -= 0.4
        # Wedge: lines same slope sign
        if (m_hi < 0 and m_lo < 0) or (m_hi > 0 and m_lo > 0):
            x_last = max(xs_hi[-1], xs_lo[-1])
            up = m_hi*x_last + b_hi; lo = m_lo*x_last + b_lo
            last_price = (highs[-1][1] + lows[-1][1])/2.0
            # break opposite to wedge slope
            if m_hi < 0 and last_price > up: out["wedge_break"] += 0.4
            if m_lo > 0 and last_price < lo: out["wedge_break"] -= 0.4
        # Flag: small channel after impulse (use slopes magnitude small and narrow range)
        rng = abs(ys_hi.mean() - ys_lo.mean())
        if rng/ max((ys_hi.max()-ys_lo.min()),1e-12) < 0.35 and abs(m_hi - m_lo) < 1e-9:
            # flag direction: previous leg (sign from last two pivots)
            if pivots[-1][2] == 'H' and pivots[-2][2] == 'L': out["flag"] += 0.3
            if pivots[-1][2] == 'L' and pivots[-2][2] == 'H': out["flag"] -= 0.3
    return out
# =======================
# More Chart Patterns
# =======================
def detect_channel(h: pd.Series, l: pd.Series, c: pd.Series):
    out = {"channel_dir":0.0}
    n = min(60, len(c))
    if n < 20: return out
    idx = np.arange(n, dtype=float)
    def fit(x,y):
        x0 = x - x.mean(); den = (x0*x0).sum()
        m = 0.0 if den==0 else float((x0*y).sum()/den); b=float(y.mean())
        # R^2 rough
        yhat = m*x + b; ss_res = float(((y - yhat)**2).sum()); ss_tot=float(((y - y.mean())**2).sum()+1e-12)
        r2 = 1.0 - ss_res/ss_tot
        return m, b, r2
    m_hi,b_hi,r2_hi = fit(idx, h.iloc[-n:].to_numpy(dtype=float))
    m_lo,b_lo,r2_lo = fit(idx, l.iloc[-n:].to_numpy(dtype=float))
    if r2_hi > 0.85 and r2_lo > 0.85 and abs(abs(m_hi)-abs(m_lo))/max(abs(m_hi)+abs(m_lo),1e-12) < 0.25:
        # channel direction = average slope sign
        s = 1.0 if (m_hi+m_lo)/2.0 > 0 else -1.0
        out["channel_dir"] = s*0.4
    return out

def detect_wolfe_wave(pivots, tol_frac=0.001):
    out = {"wolfe":0.0}
    if len(pivots) < 5: return out
    p = pivots[-5:]
    # simple heuristic: for bullish, point5 makes a slight LL near line(1,3); for bearish HH near line(1,3)
    def line_y(xa, ya, xb, yb, xq):
        if xb==xa: return ya
        m = (yb-ya)/(xb-xa); b = ya - m*xa; return m*xq + b
    x1,y1,_=p[0]; x2,y2,_=p[1]; x3,y3,_=p[2]; x4,y4,_=p[3]; x5,y5,_=p[4]
    y13_at5 = line_y(x1,y1,x3,y3,x5)
    if y5 < y13_at5 and p[4][2]=='L': out["wolfe"] += 0.4
    if y5 > y13_at5 and p[4][2]=='H': out["wolfe"] -= 0.4
    return out

def detect_123_ross(pivots):
    out = {"p123":0.0}
    if len(pivots) < 4: return out
    # Last three alternating pivots define 1-2-3
    p1 = pivots[-3]; p2 = pivots[-2]; p3 = pivots[-1]
    if p1[2]=='L' and p2[2]=='H' and p3[2]=='L' and p3[1] > p1[1]:
        out["p123"] += 0.4
    if p1[2]=='H' and p2[2]=='L' and p3[2]=='H' and p3[1] < p1[1]:
        out["p123"] -= 0.4
    return out

def detect_quasimodo(pivots):
    out = {"qm":0.0}
    if len(pivots) < 5: return out
    # Bearish QM: HL-HH-LL-LH
    seq = [k for _,_,k in pivots[-5:]]
    ps  = [p for _,p,_ in pivots[-5:]]
    # very loose heuristic using sequence only
    if seq[-5:] == ['L','H','L','H','L']: out["qm"] += 0.3
    if seq[-5:] == ['H','L','H','L','H']: out["qm"] -= 0.3
    return out

def detect_abcd(pivots, tol=0.15):
    out = {"abcd":0.0}
    if len(pivots) < 4: return out
    # Use last 4 pivots A,B,C,D. AB ~= CD magnitude
    A,B,C,D = pivots[-4], pivots[-3], pivots[-2], pivots[-1]
    ab = B[1] - A[1]; cd = D[1] - C[1]
    if ab == 0: return out
    ratio = abs(cd/ab)
    if 1.0 - tol <= ratio <= 1.0 + tol:
        # reversal bias at D
        out["abcd"] += 0.3 if (ab < 0 and cd < 0) else 0.0  # AB down + CD down -> bullish reversal zone
        out["abcd"] -= 0.3 if (ab > 0 and cd > 0) else 0.0  # AB up + CD up -> bearish reversal zone
    return out

# =======================
# S/R zones clustering + proximity
# =======================
def sr_zones_from_swings(pivots, tol_pct=0.08, min_touches=2):
    # cluster prices by tolerance %
    if not pivots: return []
    zones = []
    for (i,p,k) in pivots:
        merged = False
        for z in zones:
            mid = (z["low"]+z["high"])/2.0
            if abs(p - mid)/max(mid,1e-12) <= tol_pct/100.0:
                # merge
                z["low"] = min(z["low"], p); z["high"] = max(z["high"], p)
                z["touches"] += 1; z["last_idx"] = max(z["last_idx"], i)
                merged = True; break
        if not merged:
            zones.append({"low":p, "high":p, "touches":1, "last_idx":i})
    # filter
    zones = [z for z in zones if z["touches"] >= min_touches]
    # compute strength and freshness
    for z in zones:
        z["mid"] = (z["low"]+z["high"])/2.0
        z["strength"] = z["touches"]
    zones.sort(key=lambda z: (z["strength"], -z["last_idx"]), reverse=True)
    return zones[:20]

def sr_near_bias(price: float, zones, tol_pct=0.08):
    if not zones: return 0.0, None
    best = None; best_d = 1e9
    for z in zones:
        d = abs(price - z["mid"])/max(price,1e-12)*100.0
        if d < best_d:
            best_d = d; best = z
    if best is None: return 0.0, None
    near = best_d <= tol_pct
    if not near: return 0.0, best
    # bias: if price above mid and rejects down -> bearish small tilt, and vice versa
    return (0.25 if price > best["mid"] else -0.25), best

# =======================
# Order blocks (simple heuristic)
# =======================
def detect_order_blocks(df: pd.DataFrame, lookback=120, atr_mult=2.0, tol_frac=0.0006):
    out = {"ob_bias":0.0, "ob_dir":0, "ob_zone":None, "breaker":0}
    if len(df) < max(lookback, 30): return out
    d = df.iloc[-lookback:]
    h,l,c,o = d["high"], d["low"], d["close"], d["open"]
    atr = compute_atr(h, l, c, period=min(20, len(d)-1))
    # impulse up: big bull candle > atr_mult*ATR and follow-through
    for i in range(len(d)-3, 3, -1):
        rng = abs(d["close"].iloc[i] - d["open"].iloc[i])
        if rng > atr_mult*atr:
            bull = d["close"].iloc[i] > d["open"].iloc[i]
            if bull:
                # bullish OB: last down candle before i
                j = i-1
                while j>0 and d["close"].iloc[j] < d["open"].iloc[j]:
                    # take the last down candle body as OB
                    ob_low = min(d["open"].iloc[j], d["close"].iloc[j], d["low"].iloc[j])
                    ob_high= max(d["open"].iloc[j], d["close"].iloc[j], d["high"].iloc[j])
                    out["ob_zone"] = (float(ob_low), float(ob_high)); out["ob_dir"]=1
                    break
                break
            else:
                j = i-1
                while j>0 and d["close"].iloc[j] > d["open"].iloc[j]:
                    ob_low = min(d["open"].iloc[j], d["close"].iloc[j], d["low"].iloc[j])
                    ob_high= max(d["open"].iloc[j], d["close"].iloc[j], d["high"].iloc[j])
                    out["ob_zone"] = (float(ob_low), float(ob_high)); out["ob_dir"]=-1
                    break
                break
    # bias if current price is mitigating into OB
    if out["ob_zone"]:
        price = float(c.iloc[-1])
        lo, hi = out["ob_zone"]
        if lo - tol_frac*price <= price <= hi + tol_frac*price:
            out["ob_bias"] = 0.4 * out["ob_dir"]
    # breaker (very loose): price closed through opposite OB zone recently
    out["breaker"] = 0
    return out

# =======================
# Pivot variants
# =======================
def pivots_woodie(H,L,C):
    P = (H + L + 2*C)/4.0
    R1 = 2*P - L; S1 = 2*P - H
    R2 = P + (H - L); S2 = P - (H - L)
    return P,R1,R2,S1,S2

def pivots_fib(H,L,C):
    P = (H+L+C)/3.0
    R1 = P + 0.382*(H-L); S1 = P - 0.382*(H-L)
    R2 = P + 0.618*(H-L); S2 = P - 0.618*(H-L)
    R3 = P + 1.000*(H-L); S3 = P - 1.000*(H-L)
    return P,R1,R2,R3,S1,S2,S3

def pivots_demark(H,L,C):
    X = C + C + H + L
    P = X/4.0
    R1 = X/2.0 - L
    S1 = X/2.0 - H
    return P,R1,S1

# =======================
# Fibo confluence from last swing
# =======================
def fibo_confluence_from_swings(pivots, price: float, tol_pct=0.08):
    if len(pivots) < 2: return {"fib_bias":0.0, "near":False, "level":None}
    last = pivots[-1]; prev = pivots[-2]
    swing_high = last[1] if last[2]=='H' else prev[1] if prev[2]=='H' else None
    swing_low  = last[1] if last[2]=='L' else prev[1] if prev[2]=='L' else None
    if swing_high is None or swing_low is None or swing_high == swing_low:
        return {"fib_bias":0.0, "near":False, "level":None}
    hi, lo = (swing_high, swing_low) if swing_high > swing_low else (swing_high, swing_low)
    levels = [0.382, 0.5, 0.618]
    fib_levels = [lo + (hi-lo)*r for r in levels]
    for r, lvl in zip(levels, fib_levels):
        if abs(price - lvl)/max(price,1e-12)*100.0 <= tol_pct:
            # reversal tilt
            bias = -0.3 if price > (hi+lo)/2.0 else 0.3
            return {"fib_bias":bias, "near":True, "level":r}
    # extensions (1.272/1.618) beyond hi/lo
    ext_levels = [hi + (hi-lo)*1.272, hi + (hi-lo)*1.618, lo - (hi-lo)*1.272, lo - (hi-lo)*1.618]
    for lvl in ext_levels:
        if abs(price - lvl)/max(price,1e-12)*100.0 <= tol_pct:
            return {"fib_bias": (-0.3 if price>hi else 0.3), "near":True, "level":"ext"}
    return {"fib_bias":0.0, "near":False, "level":None}
# =======================
# Squeeze, HA run, ADX slope, robust helpers
# =======================
def squeeze_state(h: pd.Series, l: pd.Series, c: pd.Series, window=20, bb_k=2.0, kc_mult=1.5):
    bb_u, bb_l, _, _ = compute_bollinger(c, window, bb_k)
    ku, kl, _ = compute_keltner(h, l, c, ema_period=window, atr_period=window, multiplier=kc_mult)
    bb_w = max(bb_u - bb_l, 1e-12)
    kc_w = max(ku - kl, 1e-12)
    inside = (bb_u < ku and bb_l > kl)
    return bool(inside), float(bb_w/kc_w)

def ha_runlen(df: pd.DataFrame):
    if df.empty: return 0, 0
    ha = heikin_ashi(df)
    sign = np.sign(ha['ha_close'] - ha['ha_open']).to_numpy()
    if sign.size == 0: return 0, 0
    rl = 1; last = int(sign[-1])
    for i in range(sign.size-2, -1, -1):
        if int(sign[i]) == last: rl += 1
        else: break
    return int(rl), int(last)

def adx_rising_and_di_sep(h: pd.Series, l: pd.Series, c: pd.Series, period=14, lookback=10):
    if len(c) < max(period+2, lookback+2): 
        adx_now, pdi, ndi = compute_adx(h, l, c, period)
        return 0.0, float(abs(pdi - ndi))
    adx_now, pdi_now, ndi_now = compute_adx(h, l, c, period)
    adx_prev, _, _ = compute_adx(h.iloc[:-lookback], l.iloc[:-lookback], c.iloc[:-lookback], period)
    return float(adx_now - adx_prev), float(abs(pdi_now - ndi_now))

def robust_extremes(c: pd.Series, window=20, k=2.0):
    u, d, m, rsd = compute_bollinger_robust_last(c, window, k)
    pb = compute_percent_b(float(c.iloc[-1]), u, d)
    zrob = (float(c.iloc[-1]) - m) / max(rsd, 1e-12)
    return pb, zrob, u, d, m, rsd

def stochastic_cross_dir(h: pd.Series, l: pd.Series, c: pd.Series, k_window=14, d_window=3):
    if len(c) < k_window + d_window + 2: return 0
    low_k = l.rolling(k_window, 1).min()
    high_k = h.rolling(k_window, 1).max()
    k_series = 100.0 * (c - low_k) / ((high_k - low_k) + 1e-12)
    d_series = k_series.rolling(d_window, 1).mean()
    if len(k_series) < 2 or len(d_series) < 2: return 0
    diff_now = float(k_series.iloc[-1] - d_series.iloc[-1])
    diff_prev = float(k_series.iloc[-2] - d_series.iloc[-2])
    cross = np.sign(diff_now - diff_prev)
    return int(np.sign(diff_now)) if cross != 0 else 0

# =======================
# Renko (micro) direction
# =======================
def renko_direction_from_prices(pr_arr: np.ndarray, brick_size: float):
    if pr_arr.size < 3 or brick_size <= 0: return 0
    bricks = []
    last_close = pr_arr[0]
    direction = 0
    for p in pr_arr[1:]:
        diff = p - last_close
        while abs(diff) >= brick_size:
            direction = 1 if diff > 0 else -1
            last_close += brick_size * direction
            bricks.append(direction)
            diff = p - last_close
    return bricks[-1] if bricks else 0

# =======================
# Market Profile Analysis
# =======================
def compute_market_profile(df: pd.DataFrame, period_seconds=300, bins=30):
    """Compute market profile (TPO-like) for given period"""
    if len(df) < period_seconds or 'volume' not in df.columns:
        return {"poc": float(df['close'].iloc[-1]), "vah": 0, "val": 0, 
                "value_area_ratio": 0, "profile": {}}
    
    # Get data for period
    df_period = df.iloc[-period_seconds:]
    
    # Create price bins
    price_min = df_period['low'].min()
    price_max = df_period['high'].max()
    price_range = price_max - price_min
    
    if price_range == 0:
        return {"poc": float(df['close'].iloc[-1]), "vah": 0, "val": 0, 
                "value_area_ratio": 0, "profile": {}}
    
    bin_size = price_range / bins
    profile = {}
    
    # Build profile
    for _, row in df_period.iterrows():
        # Distribute volume across price range of bar
        bar_bins = int((row['high'] - row['low']) / bin_size) + 1
        vol_per_bin = row['volume'] / bar_bins
        
        for i in range(bar_bins):
            price_level = row['low'] + i * bin_size
            bin_key = round(price_level / bin_size) * bin_size
            profile[bin_key] = profile.get(bin_key, 0) + vol_per_bin
    
    if not profile:
        return {"poc": float(df['close'].iloc[-1]), "vah": 0, "val": 0, 
                "value_area_ratio": 0, "profile": {}}
    
    # Find POC (Point of Control)
    poc = max(profile.items(), key=lambda x: x[1])[0]
    
    # Calculate Value Area (70% of volume)
    total_volume = sum(profile.values())
    value_area_volume = total_volume * CFG.VALUE_AREA_PCT
    
    # Sort by volume
    sorted_levels = sorted(profile.items(), key=lambda x: x[1], reverse=True)
    
    # Build value area
    va_volume = 0
    va_levels = []
    for level, vol in sorted_levels:
        va_volume += vol
        va_levels.append(level)
        if va_volume >= value_area_volume:
            break
    
    vah = max(va_levels) if va_levels else poc
    val = min(va_levels) if va_levels else poc
    
    # Value area ratio
    current_price = float(df['close'].iloc[-1])
    if vah != val:
        value_area_ratio = (current_price - val) / (vah - val)
    else:
        value_area_ratio = 0.5
    
    return {
        "poc": float(poc),
        "vah": float(vah),
        "val": float(val),
        "value_area_ratio": float(value_area_ratio),
        "profile": profile
    }

# =======================
# Wyckoff Analysis
# =======================
def detect_wyckoff_phase(df: pd.DataFrame, lookback=300):
    """Detect Wyckoff accumulation/distribution phases"""
    if len(df) < lookback:
        return {"phase": "unknown", "strength": 0.0}
    
    d = df.iloc[-lookback:]
    h, l, c, v = d['high'], d['low'], d['close'], d['volume']
    
    # Volume analysis
    avg_vol = v.rolling(50).mean()
    vol_spikes = (v > avg_vol * 2.0).sum()
    
    # Price range analysis
    price_range = h.max() - l.min()
    current_pos = (c.iloc[-1] - l.min()) / price_range
    
    # Trend before range
    trend_before = linreg_slope_time(
        d['timestamp'].iloc[:lookback//3].to_numpy(dtype=float),
        c.iloc[:lookback//3].to_numpy(dtype=float)
    )
    
    # Spring/Upthrust detection
    recent_low = l.iloc[-20:].min()
    recent_high = h.iloc[-20:].max()
    
    spring = False
    upthrust = False
    
    # Spring: brief break below support with quick recovery
    if l.iloc[-5:].min() < l.iloc[-lookback:-20].min() and c.iloc[-1] > recent_low:
        spring = True
    
    # Upthrust: brief break above resistance with quick rejection
    if h.iloc[-5:].max() > h.iloc[-lookback:-20].max() and c.iloc[-1] < recent_high:
        upthrust = True
    
    # Phase detection
    if trend_before < 0 and current_pos < 0.3 and spring:
        phase = "accumulation_spring"
        strength = 0.8
    elif trend_before < 0 and current_pos < 0.5 and vol_spikes > 5:
        phase = "accumulation_early"
        strength = 0.6
    elif trend_before > 0 and current_pos > 0.7 and upthrust:
        phase = "distribution_upthrust"
        strength = -0.8
    elif trend_before > 0 and current_pos > 0.5 and vol_spikes > 5:
        phase = "distribution_early"
        strength = -0.6
    else:
        phase = "ranging"
        strength = 0.0
    
    return {"phase": phase, "strength": float(strength)}

# =======================
# Liquidity Analysis
# =======================
def detect_liquidity_levels(df: pd.DataFrame, lookback=200, min_touches=2):
    """Detect liquidity pools and stop hunt levels"""
    if len(df) < lookback:
        return {"levels": [], "recent_sweep": False}
    
    d = df.iloc[-lookback:]
    h, l = d['high'], d['low']
    
    # Find swing highs/lows
    swing_highs = []
    swing_lows = []
    
    for i in range(2, len(d)-2):
        if h.iloc[i] == max(h.iloc[i-2:i+3]):
            swing_highs.append((i, float(h.iloc[i])))
        if l.iloc[i] == min(l.iloc[i-2:i+3]):
            swing_lows.append((i, float(l.iloc[i])))
    
    # Cluster similar levels
    liquidity_levels = []
    
    # Process highs
    for i, level in swing_highs:
        found = False
        for liq in liquidity_levels:
            if abs(level - liq['level']) / liq['level'] < 0.0005:  # 0.05% tolerance
                liq['touches'] += 1
                liq['last_touch'] = i
                found = True
                break
        if not found:
            liquidity_levels.append({
                'level': level,
                'type': 'high',
                'touches': 1,
                'last_touch': i
            })
    
    # Process lows
    for i, level in swing_lows:
        found = False
        for liq in liquidity_levels:
            if abs(level - liq['level']) / liq['level'] < 0.0005:
                liq['touches'] += 1
                liq['last_touch'] = i
                found = True
                break
        if not found:
            liquidity_levels.append({
                'level': level,
                'type': 'low',
                'touches': 1,
                'last_touch': i
            })
    
    # Filter by minimum touches
    liquidity_levels = [l for l in liquidity_levels if l['touches'] >= min_touches]
    
    # Sort by strength (touches * recency)
    for liq in liquidity_levels:
        liq['strength'] = liq['touches'] * (1 - (len(d) - liq['last_touch']) / len(d))
    
    liquidity_levels.sort(key=lambda x: x['strength'], reverse=True)
    
    # Detect recent sweep
    recent_sweep = False
    if len(liquidity_levels) > 0:
        for liq in liquidity_levels:
            if liq['type'] == 'high' and h.iloc[-5:].max() > liq['level'] and d['close'].iloc[-1] < liq['level']:
                recent_sweep = True
                break
            elif liq['type'] == 'low' and l.iloc[-5:].min() < liq['level'] and d['close'].iloc[-1] > liq['level']:
                recent_sweep = True
                break
    
    return {
        "levels": liquidity_levels[:CFG.LIQUIDITY_LEVELS_COUNT],
        "recent_sweep": recent_sweep
    }
# =======================
# Harmonic Pattern Detection
# =======================
def detect_harmonic_patterns(pivots, price: float):
    """Detect Gartley, Bat, Butterfly, Crab patterns"""
    out = {"gartley": 0.0, "bat": 0.0, "butterfly": 0.0, "crab": 0.0}
    
    if len(pivots) < 5:
        return out
    
    # Get last 5 pivots for XABCD pattern
    p = pivots[-5:]
    X, A, B, C, D = p[0], p[1], p[2], p[3], p[4]
    
    # Calculate retracements and extensions
    XA = A[1] - X[1]
    AB = B[1] - A[1]
    BC = C[1] - B[1]
    CD = D[1] - C[1]
    
    if XA == 0:
        return out
    
    # Ratios
    AB_XA = abs(AB / XA)
    BC_AB = abs(BC / AB) if AB != 0 else 0
    CD_BC = abs(CD / BC) if BC != 0 else 0
    AD_XA = abs((D[1] - A[1]) / XA)
    
    # Tolerance
    tol = CFG.HARMONIC_ERROR_PCT
    
    # Bullish patterns (D is a low)
    if D[2] == 'L' and X[2] == 'L' and A[2] == 'H' and B[2] == 'L' and C[2] == 'H':
        # Gartley
        if (0.618 - tol <= AB_XA <= 0.618 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            1.13 - tol <= CD_BC <= 1.618 + tol and
            0.786 - tol <= AD_XA <= 0.786 + tol):
            out["gartley"] = 0.7
        
        # Bat
        if (0.382 - tol <= AB_XA <= 0.5 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            1.618 - tol <= CD_BC <= 2.618 + tol and
            0.886 - tol <= AD_XA <= 0.886 + tol):
            out["bat"] = 0.7
        
        # Butterfly
        if (0.786 - tol <= AB_XA <= 0.786 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            1.618 - tol <= CD_BC <= 2.24 + tol and
            1.27 - tol <= AD_XA <= 1.27 + tol):
            out["butterfly"] = 0.7
        
        # Crab
        if (0.382 - tol <= AB_XA <= 0.618 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            2.618 - tol <= CD_BC <= 3.618 + tol and
            1.618 - tol <= AD_XA <= 1.618 + tol):
            out["crab"] = 0.7
    
    # Bearish patterns (D is a high)
    elif D[2] == 'H' and X[2] == 'H' and A[2] == 'L' and B[2] == 'H' and C[2] == 'L':
        # Similar logic but with bearish bias
        if (0.618 - tol <= AB_XA <= 0.618 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            1.13 - tol <= CD_BC <= 1.618 + tol and
            0.786 - tol <= AD_XA <= 0.786 + tol):
            out["gartley"] = -0.7
        
        if (0.382 - tol <= AB_XA <= 0.5 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            1.618 - tol <= CD_BC <= 2.618 + tol and
            0.886 - tol <= AD_XA <= 0.886 + tol):
            out["bat"] = -0.7
        
        if (0.786 - tol <= AB_XA <= 0.786 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            1.618 - tol <= CD_BC <= 2.24 + tol and
            1.27 - tol <= AD_XA <= 1.27 + tol):
            out["butterfly"] = -0.7
        
        if (0.382 - tol <= AB_XA <= 0.618 + tol and
            0.382 - tol <= BC_AB <= 0.886 + tol and
            2.618 - tol <= CD_BC <= 3.618 + tol and
            1.618 - tol <= AD_XA <= 1.618 + tol):
            out["crab"] = -0.7
    
    return out

# =======================
# Elliott Wave Detection (Simplified)
# =======================
def detect_elliott_waves(df: pd.DataFrame, pivots):
    """Detect basic Elliott Wave patterns"""
    out = {"elliott_impulse": 0.0, "elliott_corrective": 0.0}
    
    if len(pivots) < 6:
        return out
    
    # Check for 5-wave impulse pattern
    # Rules: Wave 2 doesn't retrace 100% of Wave 1
    #        Wave 3 is not the shortest
    #        Wave 4 doesn't overlap Wave 1
    
    waves = pivots[-6:]
    
    # Bullish impulse
    if (waves[0][2] == 'L' and waves[1][2] == 'H' and 
        waves[2][2] == 'L' and waves[3][2] == 'H' and 
        waves[4][2] == 'L' and waves[5][2] == 'H'):
        
        w1 = waves[1][1] - waves[0][1]
        w2 = waves[1][1] - waves[2][1]
        w3 = waves[3][1] - waves[2][1]
        w4 = waves[3][1] - waves[4][1]
        w5 = waves[5][1] - waves[4][1]
        
        # Check rules
        if (w2 < w1 and  # Wave 2 doesn't fully retrace
            w3 > 0 and  # Wave 3 is positive
            waves[4][1] > waves[1][1] and  # Wave 4 doesn't overlap Wave 1
            w3 >= max(w1, w5) * 0.8):  # Wave 3 not shortest (with tolerance)
            out["elliott_impulse"] = 0.6
    
    # Bearish impulse
    elif (waves[0][2] == 'H' and waves[1][2] == 'L' and 
          waves[2][2] == 'H' and waves[3][2] == 'L' and 
          waves[4][2] == 'H' and waves[5][2] == 'L'):
        
        w1 = waves[0][1] - waves[1][1]
        w2 = waves[2][1] - waves[1][1]
        w3 = waves[2][1] - waves[3][1]
        w4 = waves[4][1] - waves[3][1]
        w5 = waves[4][1] - waves[5][1]
        
        if (w2 < w1 and
            w3 > 0 and
            waves[4][1] < waves[1][1] and
            w3 >= max(w1, w5) * 0.8):
            out["elliott_impulse"] = -0.6
    
    # ABC corrective pattern
    if len(pivots) >= 3:
        last3 = pivots[-3:]
        if (last3[0][2] == 'L' and last3[1][2] == 'H' and last3[2][2] == 'L'):
            # Bullish ABC
            A = last3[1][1] - last3[0][1]
            B = last3[1][1] - last3[2][1]
            if 0.382 <= B/A <= 0.886:  # B retraces 38.2% to 88.6% of A
                out["elliott_corrective"] = 0.4
        elif (last3[0][2] == 'H' and last3[1][2] == 'L' and last3[2][2] == 'H'):
            # Bearish ABC
            A = last3[0][1] - last3[1][1]
            B = last3[2][1] - last3[1][1]
            if 0.382 <= B/A <= 0.886:
                out["elliott_corrective"] = -0.4
    
    return out

# =======================
# Cycle Analysis
# =======================
def detect_dominant_cycle(c: pd.Series):
    """Detect dominant market cycle using simplified Fourier analysis"""
    if len(c) < CFG.CYCLE_MAX_PERIOD * 2:
        return {"period": 0, "strength": 0.0, "phase": 0.0}
    
    # Detrend the data
    x = np.arange(len(c))
    coeffs = np.polyfit(x, c.values, 1)
    trend = np.polyval(coeffs, x)
    detrended = c.values - trend
    
    # Find dominant cycle using autocorrelation
    best_period = 0
    best_corr = 0.0
    
    for period in range(CFG.CYCLE_MIN_PERIOD, min(CFG.CYCLE_MAX_PERIOD, len(detrended)//2)):
        if period >= len(detrended):
            continue
        
        # Calculate autocorrelation at this lag
        corr = np.corrcoef(detrended[:-period], detrended[period:])[0, 1]
        
        if corr > best_corr:
            best_corr = corr
            best_period = period
    
    # Calculate phase
    phase = 0.0
    if best_period > 0 and best_corr > CFG.DOMINANT_CYCLE_STRENGTH:
        # Find where we are in the cycle
        recent_pos = len(detrended) % best_period
        phase = recent_pos / best_period
    
    return {
        "period": best_period,
        "strength": float(best_corr),
        "phase": float(phase)
    }

def hilbert_transform_phase(c: pd.Series):
    """Compute instantaneous phase using Hilbert Transform"""
    if len(c) < 7:
        return 0.0
    
    # Simple approximation of Hilbert Transform
    # Real Hilbert would use scipy.signal.hilbert
    x = c.values[-7:]
    
    # Approximate quadrature
    q = np.zeros_like(x)
    for i in range(2, len(x)):
        q[i] = 0.5 * (x[i] - x[i-2])
    
    # Instantaneous phase
    if abs(x[-1]) > 1e-10:
        phase = np.arctan(q[-1] / x[-1])
    else:
        phase = 0.0
    
    return float(phase)

# =======================
# Seasonality Analysis
# =======================
def compute_intraday_seasonality(df: pd.DataFrame, lookback_days=20):
    """Compute average returns by time of day"""
    if len(df) < 86400 * lookback_days:  # Not enough data
        return {"hourly_bias": {}, "current_hour_bias": 0.0}
    
    # Create hour column
    df_copy = df.copy()
    df_copy['hour'] = pd.to_datetime(df_copy['timestamp'], unit='s').dt.hour
    df_copy['returns'] = df_copy['close'].pct_change()
    
    # Average returns by hour
    hourly_returns = df_copy.groupby('hour')['returns'].mean()
    
    # Current hour bias
    current_hour = datetime.fromtimestamp(df['timestamp'].iloc[-1]).hour
    current_bias = hourly_returns.get(current_hour, 0.0)
    
    # Normalize to [-1, 1]
    max_abs = max(abs(hourly_returns.max()), abs(hourly_returns.min()))
    if max_abs > 0:
        hourly_bias = {h: float(r / max_abs) for h, r in hourly_returns.items()}
    else:
        hourly_bias = {h: 0.0 for h in range(24)}
    
    return {
        "hourly_bias": hourly_bias,
        "current_hour_bias": float(np.tanh(current_bias * 1000))  # Scale and bound
    }

# =======================
# Time-based Filters
# =======================
def check_news_proximity(ts: float):
    """Check if we're near a major news time"""
    dt = datetime.utcfromtimestamp(ts)
    current_minutes = dt.hour * 60 + dt.minute
    
    for news_hour, news_minute in CFG.MAJOR_NEWS_TIMES_UTC:
        news_minutes = news_hour * 60 + news_minute
        
        # Check if within blackout window
        if abs(current_minutes - news_minutes) <= CFG.NEWS_BLACKOUT_MINUTES:
            return True
    
    return False

def check_killzone_active(ts: float):
    """Check if we're in a major trading session"""
    if CFG.KILLZONE_UTC:
        hour = datetime.utcfromtimestamp(ts).hour
    else:
        hour = datetime.fromtimestamp(ts).hour
    
    # London session
    if CFG.LONDON_OPEN_UTC[0] <= hour < CFG.LONDON_OPEN_UTC[1]:
        return True, "london"
    
    # New York session
    if CFG.NY_OPEN_UTC[0] <= hour < CFG.NY_OPEN_UTC[1]:
        return True, "newyork"
    
    return False, "none"
# =======================
# Dynamic Time Warping for Pattern Matching
# =======================
def dtw_distance(s1: np.ndarray, s2: np.ndarray):
    """Compute Dynamic Time Warping distance between two series"""
    n, m = len(s1), len(s2)
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0
    
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(s1[i-1] - s2[j-1])
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i-1, j],    # insertion
                dtw_matrix[i, j-1],    # deletion
                dtw_matrix[i-1, j-1]   # match
            )
    
    return dtw_matrix[n, m]

def find_similar_patterns(c: pd.Series, template_size=20, similarity_threshold=0.8):
    """Find historical patterns similar to current"""
    if len(c) < template_size * 3:
        return {"matches": 0, "avg_future_return": 0.0, "confidence": 0.0}
    
    # Normalize current pattern
    current = c.iloc[-template_size:].values
    current_norm = (current - current.mean()) / (current.std() + 1e-12)
    
    matches = []
    
    # Scan historical data
    for i in range(template_size, len(c) - template_size - 10):
        historical = c.iloc[i-template_size:i].values
        historical_norm = (historical - historical.mean()) / (historical.std() + 1e-12)
        
        # Compute similarity (inverse of DTW distance)
        distance = dtw_distance(current_norm, historical_norm)
        similarity = 1.0 / (1.0 + distance)
        
        if similarity >= similarity_threshold:
            # Get future return after this pattern
            future_return = (c.iloc[i+10] - c.iloc[i]) / c.iloc[i]
            matches.append({
                "index": i,
                "similarity": similarity,
                "future_return": future_return
            })
    
    if not matches:
        return {"matches": 0, "avg_future_return": 0.0, "confidence": 0.0}
    
    # Aggregate results
    avg_return = np.mean([m["future_return"] for m in matches])
    confidence = np.mean([m["similarity"] for m in matches])
    
    return {
        "matches": len(matches),
        "avg_future_return": float(avg_return),
        "confidence": float(confidence)
    }

# =======================
# Volume Analysis Functions
# =======================
def compute_obv(c: pd.Series, v: pd.Series):
    """On-Balance Volume"""
    if len(c) < 2:
        return 0.0
    
    obv = np.zeros(len(c))
    obv[0] = v.iloc[0]
    
    for i in range(1, len(c)):
        if c.iloc[i] > c.iloc[i-1]:
            obv[i] = obv[i-1] + v.iloc[i]
        elif c.iloc[i] < c.iloc[i-1]:
            obv[i] = obv[i-1] - v.iloc[i]
        else:
            obv[i] = obv[i-1]
    
    # Return normalized slope
    if len(obv) >= 10:
        slope = linreg_slope_time(np.arange(10), obv[-10:])
        return float(np.tanh(slope / (np.std(obv[-10:]) + 1e-12)))
    
    return 0.0

def compute_mfi(h: pd.Series, l: pd.Series, c: pd.Series, v: pd.Series, period=14):
    """Money Flow Index"""
    if len(c) < period + 1:
        return 50.0
    
    tp = (h + l + c) / 3.0
    mf = tp * v
    
    pos_mf = pd.Series(np.where(tp > tp.shift(1), mf, 0), index=tp.index)
    neg_mf = pd.Series(np.where(tp < tp.shift(1), mf, 0), index=tp.index)
    
    pos_sum = pos_mf.rolling(period).sum()
    neg_sum = neg_mf.rolling(period).sum()
    
    mfi = 100 - 100 / (1 + pos_sum / (neg_sum + 1e-12))
    
    return float(mfi.iloc[-1])

def compute_vwma(c: pd.Series, v: pd.Series, period=20):
    """Volume Weighted Moving Average"""
    if len(c) < period:
        return float(c.iloc[-1])
    
    vwma = (c * v).rolling(period).sum() / v.rolling(period).sum()
    return float(vwma.iloc[-1])

def compute_volume_profile_poc(df: pd.DataFrame, lookback=100):
    """Simplified Point of Control from volume profile"""
    if len(df) < lookback or 'volume' not in df.columns:
        return float(df['close'].iloc[-1])
    
    d = df.iloc[-lookback:]
    
    # Create price bins
    price_range = d['high'].max() - d['low'].min()
    if price_range == 0:
        return float(df['close'].iloc[-1])
    
    bins = 20
    bin_size = price_range / bins
    volume_profile = {}
    
    for _, row in d.iterrows():
        # Simplified: assign all volume to close price bin
        bin_price = round(row['close'] / bin_size) * bin_size
        volume_profile[bin_price] = volume_profile.get(bin_price, 0) + row['volume']
    
    if not volume_profile:
        return float(df['close'].iloc[-1])
    
    # Find POC
    poc = max(volume_profile.items(), key=lambda x: x[1])[0]
    return float(poc)

# =======================
# Failed Pattern Detection
# =======================
def detect_failed_patterns(df: pd.DataFrame, pivots):
    """Detect failed breakouts and failed patterns"""
    out = {"failed_breakout": 0.0, "failed_pattern": 0.0}
    
    if len(df) < 20 or len(pivots) < 2:
        return out
    
    h, l, c = df['high'], df['low'], df['close']
    
    # Failed breakout: price breaks recent high/low but quickly reverses
    recent_high = h.iloc[-20:-5].max()
    recent_low = l.iloc[-20:-5].min()
    
    # Check for failed bullish breakout
    if h.iloc[-5:].max() > recent_high * 1.0005:  # Broke above
        if c.iloc[-1] < recent_high:  # But closed back below
            out["failed_breakout"] = -0.5
    
    # Check for failed bearish breakout
    if l.iloc[-5:].min() < recent_low * 0.9995:  # Broke below
        if c.iloc[-1] > recent_low:  # But closed back above
            out["failed_breakout"] = 0.5
    
    # Failed pattern: recent pattern signal that reversed
    if len(pivots) >= 3:
        last_pivot = pivots[-1]
        prev_pivot = pivots[-2]
        
        # If last pivot was supposed to confirm a pattern but reversed
        if last_pivot[2] == 'H' and prev_pivot[2] == 'L':
            # Was setting up for bullish but reversed down
            if c.iloc[-1] < prev_pivot[1]:
                out["failed_pattern"] = -0.4
        elif last_pivot[2] == 'L' and prev_pivot[2] == 'H':
            # Was setting up for bearish but reversed up
            if c.iloc[-1] > prev_pivot[1]:
                out["failed_pattern"] = 0.4
    
    return out

# =======================
# Multi-Timeframe Momentum Alignment
# =======================
def compute_mtf_momentum_alignment(df_fast: pd.DataFrame, df_mid: pd.DataFrame, 
                                  df_slow: pd.DataFrame, df_anchor: pd.DataFrame):
    """Check momentum alignment across timeframes"""
    if df_fast.empty or df_mid.empty or df_slow.empty:
        return {"aligned": 0, "strength": 0.0}
    
    # Get momentum indicators for each timeframe
    mom_fast = compute_rsi(df_fast['close'], 14) - 50
    mom_mid = compute_rsi(df_mid['close'], 14) - 50
    mom_slow = compute_rsi(df_slow['close'], 14) - 50
    mom_anchor = compute_rsi(df_anchor['close'], 14) - 50 if not df_anchor.empty else 0
    
    # Check alignment
    signs = [np.sign(mom_fast), np.sign(mom_mid), np.sign(mom_slow)]
    if not df_anchor.empty:
        signs.append(np.sign(mom_anchor))
    
    # Count aligned timeframes
    aligned = sum(1 for s in signs if s == signs[0])
    total = len(signs)
    
    # Strength is average magnitude when aligned
    if aligned == total:
        strength = np.mean([abs(mom_fast), abs(mom_mid), abs(mom_slow)])
        if not df_anchor.empty:
            strength = (strength * 3 + abs(mom_anchor)) / 4
        strength = strength / 50.0  # Normalize
    else:
        strength = 0.0
    
    return {
        "aligned": int(signs[0]) if aligned == total else 0,
        "strength": float(strength)
    }

# =======================
# Fractal Dimension Variations
# =======================
def compute_hurst_2d(h: pd.Series, l: pd.Series, period=100):
    """2D Hurst exponent using high-low range"""
    if len(h) < period:
        return 0.5
    
    # Use log of high/low ratio as measure of volatility
    log_hl = np.log(h / l)
    
    # R/S analysis on log H/L
    n = len(log_hl)
    max_k = min(n // 2, 20)
    
    rs_values = []
    k_values = []
    
    for k in range(4, max_k + 1):
        n_chunks = n // k
        if n_chunks < 1:
            continue
        
        rs_chunk = []
        for i in range(n_chunks):
            chunk = log_hl.iloc[i*k:(i+1)*k]
            if len(chunk) < 2:
                continue
            
            mean_chunk = chunk.mean()
            y = (chunk - mean_chunk).cumsum()
            
            R = y.max() - y.min()
            S = chunk.std() + 1e-12
            
            rs_chunk.append(R / S)
        
        if rs_chunk:
            rs_values.append(np.mean(rs_chunk))
            k_values.append(k)
    
    if len(rs_values) < 2:
        return 0.5
    
    # Log-log regression
    log_k = np.log(k_values)
    log_rs = np.log(rs_values)
    
    A = np.vstack([log_k, np.ones(len(log_k))]).T
    try:
        H, _ = np.linalg.lstsq(A, log_rs, rcond=None)[0]
        return float(np.clip(H, 0.0, 1.0))
    except:
        return 0.5
# =======================
# score_tf (TA composite with exhaustive features)
# =======================
def score_tf(df: pd.DataFrame):
    if df.empty or len(df) < 5:
        return 0.0, {}, {"adx": 0.0, "chop": 50.0}
    
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    v = df["volume"] if "volume" in df.columns else pd.Series(1, index=df.index)

    # Core/legacy indicators
    rsi = compute_rsi(c, 14)
    rsi_score = float((rsi - 50.0)/50.0)
    macd, macds, macdh = compute_macd(c)
    macd_score = float(np.tanh((macd - macds)))
    st_k, st_d = compute_stochastic(h, l, c, 14, 3)
    stoch_score = float((st_k - 50.0)/50.0)
    st_x = float(np.tanh((st_k - st_d)/10.0))
    bb_u, bb_l, bb_ma, bb_sd = compute_bollinger(c, 20, 2)
    pb = compute_percent_b(c.iloc[-1], bb_u, bb_l)
    percent_b_score = float(1.0 - 2.0*pb)
    bb_touch = float(1.0 if c.iloc[-1] < bb_l else -1.0 if c.iloc[-1] > bb_u else 0.0)
    ema5, ema9, ema20 = ema(c,5).iloc[-1], ema(c,9).iloc[-1], ema(c,20).iloc[-1]
    atr = compute_atr(h, l, c, 14)
    ema_cross_val = (ema5 - ema9) + 0.5*(ema9 - ema20)
    ema_cross_score = float(np.tanh(ema_cross_val/(atr+1e-12)))
    slope = linreg_slope_time(df["timestamp"].to_numpy(dtype=float)[-min(len(c),60):], 
                             c.iloc[-min(len(c),60):].to_numpy(dtype=float))
    trend_slope_score = float(np.tanh(slope/(atr+1e-12)))
    adx, plus_di, minus_di = compute_adx(h, l, c, 14)
    adx_score = float((1.0 if plus_di>=minus_di else -1.0)*np.tanh(max(adx-20,0)/10.0))
    wr = -100*(h.rolling(14,1).max().iloc[-1]-c.iloc[-1])/max(h.rolling(14,1).max().iloc[-1]-l.rolling(14,1).min().iloc[-1],1e-12)
    wr_score = float(((-wr) - 50.0)/50.0)
    cci = compute_cci(h, l, c, 20)
    cci_score = float(np.tanh(cci/100.0))
    roc10 = (c.iloc[-1]/(c.iloc[-11]+1e-12)-1.0) if len(c)>10 else 0.0
    roc_score = float(np.tanh(roc10*50.0))
    mom_raw = c.iloc[-1] - (c.iloc[-11] if len(c)>10 else c.iloc[0])
    momentum_score = float(np.tanh(mom_raw/(atr+1e-12)))
    z = zscore(c,20)
    zrev = float(-np.tanh(z/2.0))
    chop = choppiness_index(h, l, c, 14)
    chop_score = float(-((chop-50.0)/50.0))
    st_dir = compute_supertrend(h, l, c, 10, 3.0)
    st_score = float(st_dir)
    ku, kl, km = compute_keltner(h, l, c, 20, 20, 2.0)
    kc_pos = float((c.iloc[-1]-km)/max(ku-kl,1e-12))
    du, dl = compute_donchian(h, l, 20)
    dn_pos = float((c.iloc[-1] - (dl+du)/2.0)/max(du-dl,1e-12))
    ha = heikin_ashi(df)
    ha_tr = float(np.sign(ha['ha_close'].iloc[-1] - ha['ha_open'].iloc[-1]))

    # Robust extras
    if CFG.USE_ROBUST_STATS:
        ru, rl, rm, rsd = compute_bollinger_robust_last(c, CFG.ROBUST_WINDOW, 2.0)
        pb_rob = compute_percent_b(c.iloc[-1], ru, rl)
        pb_rob_score = float(1.0 - 2.0*pb_rob)
        zrob = (c.iloc[-1] - rm)/max(rsd,1e-12)
        zrob_rev = float(-np.tanh(zrob/2.0))
        qh, ql, qm = quantile_channel_last(c, CFG.QUANTILE_WINDOW, CFG.QUANTILE_LOW_Q, CFG.QUANTILE_HIGH_Q)
        qpos = float(np.clip((c.iloc[-1]-qm)/max(qh-ql,1e-12), -1.0, 1.0))
    else:
        pb_rob_score = 0.0
        zrob_rev = 0.0
        qpos = 0.0

    # Advanced TA additions
    aroon_up, aroon_dn, aroon_osc = compute_aroon(h, l, 25)
    aroon_score = float(aroon_osc)
    sar_val, sar_ep, sar_dir = compute_parabolic_sar(h, l, 0.02, 0.2)
    sar_score = float(sar_dir)
    hma_val = compute_hma(c, 21)
    hma_prev = compute_hma(c.iloc[:-1], 21) if len(c)>1 else hma_val
    hma_slope = float(np.tanh((hma_val - hma_prev)/(atr+1e-12)))
    kama_val = compute_kama(c, er_period=10, fast=2, slow=30)
    kama_prev = compute_kama(c.iloc[:-1],10,2,30) if len(c)>1 else kama_val
    kama_slope = float(np.tanh((kama_val - kama_prev)/(atr+1e-12)))
    tsi_val = compute_tsi(c, 25, 13)
    tsi_score = float(np.tanh(tsi_val/30.0))
    sr_k, sr_d = compute_stoch_rsi(c, 14, 14, 3)
    stoch_rsi_score = float((sr_k - 0.5)*2.0)
    dem = compute_demark(h, l, 14)
    dem_score = float((dem - 0.5)*2.0)
    fish = compute_fisher(c, 10)
    fisher_score = float(np.tanh(fish/2.0))
    ich = compute_ichimoku(h, l, c, 9, 26, 52)
    ich_trend = float(ich["above_cloud"])
    ich_tk_kj = float(ich["tk_kj"])
    ich_cloud_pos = float(np.clip(ich["cloud_pos"], -1.5, 1.5))
    f_up, f_dn = compute_fractals(h, l)
    fractal_break = 0.0
    if f_up is not None and c.iloc[-1] >= f_up: fractal_break = 1.0
    elif f_dn is not None and c.iloc[-1] <= f_dn: fractal_break = -1.0
    fdi = petrosian_fdi(c)
    fdi_bias = float(np.tanh((1.5 - fdi)*2.0))
    
    # Additional momentum indicators
    rvi, rvi_sig = compute_relative_vigor_index(o, h, l, c, 10)
    rvi_score = float(np.tanh((rvi - rvi_sig)*10.0))
    cmo = compute_chande_momentum_oscillator(c, 14)
    cmo_score = float(cmo/100.0)
    imi = compute_intraday_momentum_index(o, c, 14)
    imi_score = float((imi - 50.0)/50.0)
    vw_rsi = compute_volume_weighted_rsi(c, v, 14)
    vw_rsi_score = float((vw_rsi - 50.0)/50.0)
    
    # Volume indicators
    obv_score = compute_obv(c, v)
    mfi = compute_mfi(h, l, c, v, 14)
    mfi_score = float((mfi - 50.0)/50.0)
    vwma_val = compute_vwma(c, v, 20)
    vwma_bias = float(np.tanh((c.iloc[-1] - vwma_val)/(atr+1e-12)))
    
    # VWAP
    vwap_data = compute_vwap(df) if CFG.ENABLE_VWAP else {"vwap": c.iloc[-1]}
    vwap_pos = float(np.tanh((c.iloc[-1] - vwap_data["vwap"])/(atr+1e-12)))
    
    # Volatility estimators
    vol_scores = {}
    if CFG.VOLATILITY_ESTIMATORS:
        vol_scores["parkinson"] = volatility_parkinson(h, l, 20)
        vol_scores["garman_klass"] = volatility_garman_klass(o, h, l, c, 20)
        vol_scores["rogers_satchell"] = volatility_rogers_satchell(o, h, l, c, 20)
        vol_scores["yang_zhang"] = volatility_yang_zhang(o, h, l, c, 20)
        # Normalize to score
        avg_vol = np.mean(list(vol_scores.values()))
        vol_percentile = percent_rank_of_last(pd.Series([avg_vol]*20 + [avg_vol]), 20)
        vol_regime_score = float(1.0 - 2.0*vol_percentile)  # High vol = negative
    else:
        vol_regime_score = 0.0
    
    # Pattern detection helpers
    is_nr7, is_inside = nr7_inside(df)
    er_val = efficiency_ratio(c, 10)
    er_score = float((er_val - 0.5)*2.0)
    starc_u, starc_l, starc_m = compute_starc(h, l, c, 20, 20, 2.0)
    starc_pos = float(np.clip((c.iloc[-1] - starc_m)/max(starc_u - starc_l,1e-12), -1.0, 1.0))
    chand_long, chand_short = chandelier_exits(h, l, c, 22, 3.0)
    chand_break = 1.0 if c.iloc[-1] > chand_long else (-1.0 if c.iloc[-1] < chand_short else 0.0)
    crsi = connors_rsi(c, 3, 2, 20)
    crsi_score = float(((crsi - 50.0)/50.0))
    bb_pr, bbw = bb_width_percentile(c, window=20, pct_window=120)
    bbw_pct_score = float((bb_pr - 50.0)/50.0)
    
    # Hurst variations
    hurst_2d = compute_hurst_2d(h, l, 100)
    hurst_bias = float((hurst_2d - 0.5)*2.0)
    
    # Pivots
    pivots = zigzag_swings(h, l, c, CFG.ZZ_PCT, CFG.ZZ_ATR_MULT, CFG.ZZ_MIN_BARS) if CFG.ENABLE_ZIGZAG else []
    
    # Divergences
    divs = divergence_scores(h, l, c, pivots) if CFG.ENABLE_ZIGZAG else {
        "div_rsi":0,"hid_rsi":0,"div_macd":0,"hid_macd":0,
        "div_stoch":0,"hid_stoch":0,"macd_hist_slope_div":0
    }
    
    # Price action patterns
    pa = candle_patterns_full(df) if CFG.ENABLE_CANDLE_PATTERNS else {
        k:0.0 for k in ["pa_engulf","pa_star","pa_pinbar","pa_tweezer",
                        "pa_maru","pa_belthold","pa_kicker","pa_inside","pa_outside","pa_doji"]
    }
    pa2 = candle_patterns_extra(df) if CFG.ENABLE_EXTRA_CANDLES else {}
    
    # Chart patterns
    patt = {"double":0,"triple":0,"hs":0,"triangle_break":0,"wedge_break":0,
            "flag":0,"channel_dir":0,"wolfe":0,"p123":0,"qm":0,"abcd":0}
    if CFG.ENABLE_ZIGZAG:
        if CFG.ENABLE_DOUBLE_TRIPLE: patt.update(detect_double_triple(pivots))
        if CFG.ENABLE_HEAD_SHOULDERS: patt.update(detect_head_shoulders(pivots))
        if CFG.ENABLE_TRIANGLES or CFG.ENABLE_FLAGS: patt.update({**patt, **detect_triangle_wedge(pivots)})
        if CFG.ENABLE_CHANNELS: patt.update({**patt, **detect_channel(h, l, c)})
        if CFG.ENABLE_WOLFE: patt.update({**patt, **detect_wolfe_wave(pivots)})
        if CFG.ENABLE_123_ROSS: patt.update({**patt, **detect_123_ross(pivots)})
        if CFG.ENABLE_QM: patt.update({**patt, **detect_quasimodo(pivots)})
        if CFG.ENABLE_HARMONIC_ABCD: patt.update({**patt, **detect_abcd(pivots)})
    # Harmonic patterns
    harmonics = detect_harmonic_patterns(pivots, float(c.iloc[-1])) if CFG.ENABLE_HARMONICS and CFG.ENABLE_ZIGZAG else {
        "gartley": 0.0, "bat": 0.0, "butterfly": 0.0, "crab": 0.0
    }
    
    # Elliott Wave
    elliott = detect_elliott_waves(df, pivots) if CFG.ENABLE_ELLIOTT and CFG.ENABLE_ZIGZAG else {
        "elliott_impulse": 0.0, "elliott_corrective": 0.0
    }
    
    # Cycle analysis
    cycle = detect_dominant_cycle(c) if CFG.ENABLE_CYCLES else {"period": 0, "strength": 0.0, "phase": 0.0}
    cycle_score = float(cycle["strength"] * np.sin(2 * np.pi * cycle["phase"]))
    hilbert_phase = hilbert_transform_phase(c) if CFG.ENABLE_CYCLES else 0.0
    
    # Seasonality
    seasonality = compute_intraday_seasonality(df, CFG.SEASONALITY_LOOKBACK_DAYS) if CFG.ENABLE_SEASONALITY else {
        "hourly_bias": {}, "current_hour_bias": 0.0
    }
    season_score = seasonality["current_hour_bias"]
    
    # Market Profile
    profile = compute_market_profile(df, CFG.PROFILE_PERIODS[0]) if CFG.ENABLE_MARKET_PROFILE else {
        "poc": c.iloc[-1], "vah": 0, "val": 0, "value_area_ratio": 0.5
    }
    poc_distance = abs(c.iloc[-1] - profile["poc"]) / max(atr, 1e-12)
    poc_score = float(-np.tanh(poc_distance))  # Negative when far from POC
    va_score = float(1.0 - 2.0*abs(profile["value_area_ratio"] - 0.5))  # Best at center of value area
    
    # Wyckoff
    wyckoff = detect_wyckoff_phase(df, CFG.WYCKOFF_LOOKBACK) if CFG.ENABLE_WYCKOFF else {
        "phase": "unknown", "strength": 0.0
    }
    wyckoff_score = wyckoff["strength"]
    
    # Liquidity
    liquidity = detect_liquidity_levels(df, lookback=200) if CFG.ENABLE_LIQUIDITY_ANALYSIS else {
        "levels": [], "recent_sweep": False
    }
    liquidity_score = 0.5 if liquidity["recent_sweep"] else 0.0
    
    # Pattern matching with DTW
    pattern_match = find_similar_patterns(c, CFG.DTW_TEMPLATE_SIZE, CFG.DTW_SIMILARITY_THRESHOLD) if CFG.ENABLE_DTW else {
        "matches": 0, "avg_future_return": 0.0, "confidence": 0.0
    }
    dtw_score = float(np.tanh(pattern_match["avg_future_return"] * 100) * pattern_match["confidence"])
    
    # Failed patterns
    failed = detect_failed_patterns(df, pivots)
    failed_score = failed["failed_breakout"] + failed["failed_pattern"]
    
    # STC, KST, FE
    stc_val = schaff_trend_cycle(c) if CFG.ENABLE_STC else 50.0
    stc_score = float((stc_val - 50.0)/50.0)
    kst_score = kst_oscillator(c) if CFG.ENABLE_KST else 0.0
    fe_score = fractal_energy(c) if CFG.ENABLE_FRACTAL_ENERGY else 0.0
    
    # SR zones bias
    sr_bias = 0.0
    if CFG.ENABLE_SR_ZONES and CFG.ENABLE_ZIGZAG:
        zones = sr_zones_from_swings(pivots, CFG.SR_TOL_PCT, CFG.SR_MIN_TOUCHES)
        sr_bias, _ = sr_near_bias(float(c.iloc[-1]), zones, CFG.SR_TOL_PCT)
    
    # Order blocks
    ob = detect_order_blocks(df, CFG.OB_LOOKBACK_BARS, CFG.OB_IMPULSE_ATR_MULT, CFG.OB_TOL_FRAC) if CFG.ENABLE_ORDER_BLOCKS else {"ob_bias":0.0}
    
    # Fibo confluence
    fibc = fibo_confluence_from_swings(pivots, float(c.iloc[-1]), CFG.FIB_TOL_PCT) if CFG.ENABLE_FIB_CONFLUENCE and CFG.ENABLE_ZIGZAG else {"fib_bias":0.0}
    
    # Turtle breakout
    turtle = 0.0
    if CFG.ENABLE_TURTLE:
        dc20u, dc20l = compute_donchian(h,l,20)
        dc55u, dc55l = compute_donchian(h,l,55)
        price = float(c.iloc[-1])
        if price >= dc20u or price >= dc55u: turtle += 0.35
        if price <= dc20l or price <= dc55l: turtle -= 0.35
    
    # Session pivots
    pivot_scores = {}
    if CFG.ENABLE_SESSION_PIVOTS and len(df) >= 86400:  # At least 1 day of data
        # Get yesterday's HLC (simplified)
        yesterday_h = h.iloc[-86400:-43200].max() if len(h) > 86400 else h.max()
        yesterday_l = l.iloc[-86400:-43200].min() if len(l) > 86400 else l.min()
        yesterday_c = c.iloc[-43200] if len(c) > 43200 else c.iloc[0]
        
        for ptype in CFG.PIVOT_TYPES:
            pivots_dict = compute_pivot_points(yesterday_h, yesterday_l, yesterday_c, ptype)
            # Score based on proximity to pivot levels
            min_dist = float('inf')
            for level in pivots_dict.values():
                dist = abs(c.iloc[-1] - level) / max(atr, 1e-12)
                min_dist = min(min_dist, dist)
            pivot_scores[f"pivot_{ptype}"] = float(-np.tanh(min_dist/2.0))
    
    # Aggregate all scores
    scores = {
        # Legacy core
        "rsi":rsi_score, "macd":macd_score, "stoch":stoch_score, "stoch_cross":st_x,
        "percent_b":percent_b_score, "bb_touch":bb_touch, "ema_cross":ema_cross_score,
        "trend_slope":trend_slope_score, "adx":adx_score, "williams_r":wr_score,
        "cci":cci_score, "roc":roc_score, "momentum":momentum_score, "zscore_reversion":zrev,
        "chop":chop_score, "supertrend":st_score, "keltner_pos":kc_pos, "donchian_break":dn_pos,
        "ha_trend":ha_tr,
        # Robust
        "percent_b_robust": pb_rob_score, "zscore_robust_reversion": zrob_rev, "quantile_pos": qpos,
        # Advanced
        "aroon": aroon_score, "sar": sar_score, "hma_slope": hma_slope, "kama_slope": kama_slope,
        "tsi": tsi_score, "stoch_rsi": stoch_rsi_score, "demarker": dem_score, "fisher": fisher_score,
        "ichimoku_trend": ich_trend, "ichimoku_tk_kj": ich_tk_kj, "ichimoku_cloud_pos": ich_cloud_pos,
        "fractal_break": fractal_break, "fdi_bias": fdi_bias,
        "starc_pos": starc_pos, "chandelier_break": chand_break, "connors_rsi": crsi_score,
        "bb_width_pct": bbw_pct_score, "efficiency_ratio": er_score,
        # Additional momentum
        "rvi": rvi_score, "cmo": cmo_score, "imi": imi_score, "vw_rsi": vw_rsi_score,
        # Volume
        "obv": obv_score, "mfi": mfi_score, "vwma_bias": vwma_bias, "vwap_pos": vwap_pos,
        # Volatility
        "vol_regime": vol_regime_score, "hurst_2d": hurst_bias,
        # Price-action (candles)
        "pa_engulf": pa["pa_engulf"], "pa_star": pa["pa_star"], "pa_pinbar": pa["pa_pinbar"],
        "pa_tweezer": pa["pa_tweezer"], "pa_maru": pa["pa_maru"], "pa_belthold": pa["pa_belthold"],
        "pa_kicker": pa["pa_kicker"], "pa_inside": pa["pa_inside"], "pa_outside": pa["pa_outside"],
        # Extra candles
        **{k:v for k,v in pa2.items()},
        # Divergences
        "div_rsi": divs["div_rsi"], "hid_rsi": divs["hid_rsi"],
        "div_macd": divs["div_macd"], "hid_macd": divs["hid_macd"],
        "div_stoch": divs["div_stoch"], "hid_stoch": divs["hid_stoch"],
        "macd_hist_div": divs["macd_hist_slope_div"],
        # Patterns
        "double": patt["double"], "triple": patt["triple"], "hs": patt["hs"],
        "triangle_break": patt["triangle_break"], "wedge_break": patt["wedge_break"], "flag": patt["flag"],
        "channel_dir": patt["channel_dir"], "wolfe": patt["wolfe"], "p123": patt["p123"], "qm": patt["qm"], "abcd": patt["abcd"],
        # Harmonics
        "gartley": harmonics["gartley"], "bat": harmonics["bat"], 
        "butterfly": harmonics["butterfly"], "crab": harmonics["crab"],
        # Elliott
        "elliott_impulse": elliott["elliott_impulse"], "elliott_corrective": elliott["elliott_corrective"],
        # Cycles
        "cycle": cycle_score, "hilbert_phase": float(np.tanh(hilbert_phase)),
        # Seasonality
        "season": season_score,
        # Market Profile
        "poc_distance": poc_score, "value_area": va_score,
        # Wyckoff
        "wyckoff": wyckoff_score,
        # Liquidity
        "liquidity_sweep": liquidity_score,
        # Pattern matching
        "dtw_pattern": dtw_score,
        # Failed patterns
        "failed_patterns": failed_score,
        # SR/OB/Fib/Turtle
        "sr_bias": sr_bias, "ob_bias": ob["ob_bias"], "fib_bias": fibc["fib_bias"], "turtle": turtle,
        # Ehlers/osc
        "stc": stc_score, "kst": kst_score, "fractal_energy": fe_score,
        # Pivots
        **pivot_scores
    }
    
    # Weights (expanded for all indicators)
    W = {
        # Legacy
        "rsi":1.0,"macd":1.2,"stoch":0.9,"stoch_cross":1.0,"percent_b":0.9,"bb_touch":0.8,
        "ema_cross":1.2,"trend_slope":1.2,"adx":1.2,"williams_r":0.8,"cci":0.9,"roc":0.8,
        "momentum":1.0,"zscore_reversion":0.9,"chop":0.7,"supertrend":1.2,"keltner_pos":1.0,
        "donchian_break":1.1,"ha_trend":1.0,
        # Robust
        "percent_b_robust":1.1,"zscore_robust_reversion":1.0,"quantile_pos":0.9,
        # Advanced
        "aroon":0.9,"sar":0.8,"hma_slope":1.0,"kama_slope":0.9,"tsi":0.8,"stoch_rsi":0.9,
        "demarker":0.8,"fisher":0.8,"ichimoku_trend":1.1,"ichimoku_tk_kj":0.8,"ichimoku_cloud_pos":0.8,
        "fractal_break":0.9,"fdi_bias":0.8,"starc_pos":0.8,"chandelier_break":0.9,"connors_rsi":0.9,
        "bb_width_pct":0.8,"efficiency_ratio":0.9,
        # Additional momentum
        "rvi":0.8,"cmo":0.8,"imi":0.7,"vw_rsi":0.9,
        # Volume
        "obv":1.0,"mfi":0.9,"vwma_bias":0.8,"vwap_pos":1.0,
        # Volatility
        "vol_regime":0.8,"hurst_2d":0.7,
        # PA weights
        "pa_engulf":1.2,"pa_star":1.0,"pa_pinbar":1.0,"pa_tweezer":0.7,"pa_maru":0.7,
        "pa_belthold":0.7,"pa_kicker":0.8,"pa_inside":0.6,"pa_outside":0.6,
        "three_inside":0.6,"three_outside":0.5,"rising_three":0.6,"falling_three":0.6,
        "abandoned_baby":0.6,"counterattack":0.5,"tasuki_up":0.4,"tasuki_down":0.4,"mat_hold":0.5,
        # Divergence weights
        "div_rsi":1.3,"hid_rsi":0.9,"div_macd":1.1,"hid_macd":0.8,"div_stoch":0.8,"hid_stoch":0.6,
        "macd_hist_div":0.6,
        # Patterns
        "double":1.1,"triple":1.0,"hs":1.3,"triangle_break":0.9,"wedge_break":0.8,"flag":0.7,
        "channel_dir":0.8,"wolfe":0.7,"p123":0.8,"qm":0.7,"abcd":0.6,
        # Harmonics
        "gartley":1.0,"bat":0.9,"butterfly":0.9,"crab":0.8,
        # Elliott
        "elliott_impulse":1.0,"elliott_corrective":0.8,
        # Cycles
        "cycle":0.8,"hilbert_phase":0.6,
        # Seasonality
        "season":0.7,
        # Market Profile
        "poc_distance":0.9,"value_area":0.8,
        # Wyckoff
        "wyckoff":1.1,
        # Liquidity
        "liquidity_sweep":1.0,
        # Pattern matching
    # Pattern matching
    "dtw_pattern":1.0,
    # Failed patterns
    "failed_patterns":0.9,
    # SR/OB/Fib/Turtle
    "sr_bias":1.0,"ob_bias":1.1,"fib_bias":0.9,"turtle":1.0,
    # Ehlers/osc
    "stc":1.0,"kst":0.9,"fractal_energy":0.8,
    # Pivots
    "pivot_traditional":0.8,"pivot_woodie":0.7,"pivot_camarilla":0.7,
    "pivot_fibonacci":0.8,"pivot_demark":0.7
    }
    
    # Calculate weighted contributions
    contributions = {}
    for k, v in scores.items():
        weight = W.get(k, 1.0)
        contributions[k] = weight * float(np.clip(v, -0.999, 0.999))
    
    # Sum positive and negative contributions
    pos = sum(max(0.0, v) for v in contributions.values())
    neg = sum(max(0.0, -v) for v in contributions.values())
    total = pos + neg + 1e-12
    
    # Final timeframe score
    tf_score = float(np.clip((pos - neg) / total, -1.0, 1.0))
    
    # Return score, contributions, and metadata
    return tf_score, contributions, {"adx": float(adx), "chop": float(chop)}
# =======================
# 2-minute cycle helpers + dynamic weights
# =======================
def cycle_progress(ts: float, period: int, offset: float = 0.0):
    return float(((ts + offset) % period) / period)

def bar_completion(ts: float, tf: int):
    bstart = (int(ts)//tf)*tf
    span = float(tf)
    return float(np.clip((ts - bstart)/span, 0.0, 1.0))

def dynamic_weights_with_micro(regime: str, ts: float, tps: float, H: float, squeeze_on: bool):
    w_f = CFG.W_BASE_FAST
    w_m = CFG.W_BASE_MID
    w_s = CFG.W_BASE_SLOW
    w_micro = CFG.W_BASE_MICRO
    w_anchor = CFG.W_BASE_ANCHOR
    
    # Bar completion adjustments
    cf = bar_completion(ts, CFG.TF_FAST)
    cm = bar_completion(ts, CFG.TF_MID)
    cs = bar_completion(ts, CFG.TF_SLOW)
    ca = bar_completion(ts, CFG.TF_ANCHOR)
    
    w_f *= (0.90 + 0.10*cf)
    w_m *= (0.85 + 0.35*cm)
    w_s *= (0.90 + 0.30*cs)
    w_anchor *= (0.85 + 0.25*ca)
    w_micro *= (1.10 - 0.40*cf)
    
    # 2-minute cycle adjustments
    phase2m = cycle_progress(ts, CFG.EXPIRY_SECONDS, CFG.EXPIRY_OFFSET_SEC)
    w_micro *= (1.10 - 0.65*phase2m)
    w_f *= (1.05 - 0.25*phase2m)
    w_m *= (0.95 + 0.35*phase2m)
    w_s *= (0.95 + 0.30*phase2m)
    w_anchor *= (0.90 + 0.40*phase2m)
    
    # Regime adjustments
    if regime == "trending":
        w_f *= 1.05
        w_s *= 1.08
        w_anchor *= 1.10
    elif regime == "mean_revert":
        w_m *= 1.08
        w_f *= 0.95
        w_s *= 0.95
        w_anchor *= 0.90
    elif regime == "drift":
        w_f *= 1.04
        w_m *= 1.02
        w_anchor *= 1.05
    elif regime == "accumulation":
        w_s *= 1.10
        w_anchor *= 1.15
        w_micro *= 0.90
    elif regime == "distribution":
        w_f *= 1.10
        w_micro *= 1.05
        w_anchor *= 0.85
    
    # Hurst adjustments
    if H > 0.55:
        w_f *= 1.05
        w_s *= 1.05
        w_anchor *= 1.08
    elif H < 0.45:
        w_m *= 1.05
        w_f *= 0.95
        w_micro *= 1.08
    
    # Squeeze adjustments
    if squeeze_on:
        w_s *= 1.06
        w_micro *= 1.04
        w_m *= 0.96
        w_anchor *= 1.08
    
    # Tick rate adjustments
    scale = float(np.clip(0.7 + 0.10*float(tps), 0.7, 1.25))
    w_micro *= scale
    
    # Normalize
    s = w_f + w_m + w_s + w_micro + w_anchor
    return {
        "fast": w_f/s,
        "mid": w_m/s,
        "slow": w_s/s,
        "micro": w_micro/s,
        "anchor": w_anchor/s
    }

# =======================
# Enhanced Regime Detection
# =======================
def detect_regime_adaptive(df1s: pd.DataFrame, tps: float):
    if df1s.empty or len(df1s) < 20:
        return "unknown", {"adx":0.0,"chop":50.0,"atr_pct":0.0,"efficiency":0.5}
    
    h, l, c = df1s["high"], df1s["low"], df1s["close"]
    
    # Multiple timeframe ADX
    adx120, _, _ = compute_adx(h, l, c, period=min(120, len(c)))
    adx60, _, _ = compute_adx(h, l, c, period=min(60, len(c)))
    adx30, _, _ = compute_adx(h, l, c, period=min(30, len(c)))
    
    # Choppiness
    chop = choppiness_index(h, l, c, n=min(120, len(c)))
    
    # ATR percentage
    n = min(60, len(c))
    atr = compute_atr(h.iloc[-n:], l.iloc[-n:], c.iloc[-n:], period=n)
    atr_pct = atr/max(float(c.iloc[-1]), 1e-12)
    
    # Efficiency ratio
    er = efficiency_ratio(c, period=min(20, len(c)))
    
    # Hurst exponent (simplified)
    if len(c) >= 100:
        log_returns = np.diff(np.log(c.iloc[-100:].values + 1e-12))
        if len(log_returns) >= 10:
            # Simple R/S statistic
            rs = (log_returns.max() - log_returns.min()) / (log_returns.std() + 1e-12)
            hurst_approx = np.log(rs) / np.log(len(log_returns))
        else:
            hurst_approx = 0.5
    else:
        hurst_approx = 0.5
    
    # Volume analysis (if available)
    if 'volume' in df1s.columns:
        v = df1s['volume']
        vol_ma = v.rolling(50).mean()
        vol_spikes = (v > vol_ma * 2.0).sum() / len(v) if len(v) > 0 else 0
    else:
        vol_spikes = 0
    
    # Dynamic thresholds based on market conditions
    adx_thr = 25.0 - (8.0 if atr_pct > 0.001 else 0.0) + (3.0 if tps < 3.0 else 0.0)
    chop_thr = 50.0 + (5.0 if tps < 3.0 else 0.0)
    
    # Regime classification with more nuanced categories
    if adx120 >= adx_thr and chop < chop_thr and er > 0.7:
        regime = "trending"
    elif adx120 < 20.0 and chop >= chop_thr and er < 0.3:
        regime = "mean_revert"
    elif 15.0 <= adx120 < adx_thr and chop < chop_thr:
        regime = "drift"
    elif vol_spikes > 0.1 and chop > 55 and atr_pct < 0.0005:
        # Low volatility with volume spikes suggests accumulation/distribution
        if c.iloc[-1] < c.iloc[-100:].mean():
            regime = "accumulation"
        else:
            regime = "distribution"
    elif hurst_approx < 0.4:
        regime = "mean_revert"  # Anti-persistent
    elif hurst_approx > 0.6:
        regime = "trending"  # Persistent
    else:
        regime = "choppy"
    
    return regime, {
        "adx": float(adx120),
        "chop": float(chop),
        "atr_pct": float(atr_pct),
        "efficiency": float(er),
        "hurst": float(hurst_approx),
        "vol_spikes": float(vol_spikes)
    }

# =======================
# Confidence aggregation
# =======================
def aggregate_confidence(base_conf: float,
                         smoothed_score: float,
                         raw_score: float,
                         tf_fast: float, tf_mid: float, tf_slow: float, tf_anchor: float,
                         micro_s: float,
                         adx: float, chop: float,
                         ts: float,
                         regime: str,
                         gate: float) -> float:
    sign = 1 if smoothed_score >= 0 else -1
    
    # Timeframe agreement
    tf_scores = [tf_fast, tf_mid, tf_slow, tf_anchor]
    tf_agree = sum(1 for tf in tf_scores if (tf >= 0) == (sign == 1))
    
    if tf_agree == 4:
        mod_tf = +0.08
    elif tf_agree == 3:
        mod_tf = +0.04
    elif tf_agree == 2:
        mod_tf = 0.0
    elif tf_agree == 1:
        mod_tf = -0.03
    else:
        mod_tf = -0.06
    
    # Micro alignment
    if micro_s == 0:
        mod_micro = 0.0
    elif (micro_s >= 0) == (sign == 1):
        mod_micro = +0.06 * min(abs(micro_s), 0.4)
    else:
        mod_micro = -0.08 * min(abs(micro_s), 0.4)
    
    # Regime confidence
    mod_regime = 0.0
    if regime == "trending" and adx >= 30:
        mod_regime += +0.04
    elif regime == "mean_revert" and chop > 60:
        mod_regime += +0.03
    elif regime == "choppy":
        mod_regime += -0.05
    
    if adx >= 25 and chop < 50:
        mod_regime += +0.03
    if adx < 12:
        mod_regime += -0.03
    if chop > 60:
        mod_regime += -0.05
    
    # Cycle timing
    prog2m = cycle_progress(ts, CFG.EXPIRY_SECONDS, CFG.EXPIRY_OFFSET_SEC)
    mod_cycle = np.clip((prog2m - 0.5)*0.04, -0.02, 0.02)
    
    # Raw vs smoothed synergy
    delta_mag = np.clip(abs(raw_score) - abs(smoothed_score), -0.2, 0.2)
    if (raw_score >= 0) == (sign == 1):
        mod_synergy = +0.03 * max(delta_mag, 0.0)
    else:
        mod_synergy = -0.03 * max(-delta_mag, 0.0)
    
    # Gate quality bonus
    mod_gate = 0.0
    if gate >= 1.1:
        mod_gate = +0.04
    elif gate >= 1.05:
        mod_gate = +0.02
    elif gate <= 0.9:
        mod_gate = -0.04
    elif gate <= 0.95:
        mod_gate = -0.02
    
    # Aggregate
    agg = base_conf + (mod_tf + mod_micro + mod_regime + mod_cycle + mod_synergy + mod_gate)
    
    return float(np.clip(agg, 0.30, 0.99))

# =======================
# Quality band
# =======================
def quality_band(conf: float, tf_agree: int, chop: float, regime: str) -> str:
    if conf >= 0.85 and tf_agree >= 3 and chop <= 60:
        return "HIGH"
    if conf >= 0.80 and tf_agree >= 3 and regime in ["trending", "drift"]:
        return "HIGH"
    if conf >= 0.75 and tf_agree >= 2:
        return "MED"
    return "LOW"
# =======================
# Setup–Trigger–Filter gating (rule-based)
# =======================
def compute_gate(ts: float,
                 regime: str,
                 raw_sign: int,
                 tf_fast: float, tf_mid: float, tf_slow: float, tf_anchor: float,
                 micro_s: float, micro_meta: dict, micro_vol_pctl: float,
                 df1s: pd.DataFrame, df5s: pd.DataFrame, df10s: pd.DataFrame, df60s: pd.DataFrame,
                 rate: float, rmeta: dict, squeeze_on: bool):
    gmod = 0.0
    c1, h1, l1 = df1s["close"], df1s["high"], df1s["low"]
    c5, h5, l5 = df5s["close"], df5s["high"], df5s["low"]
    c10, h10, l10 = df10s["close"], df10s["high"], df10s["low"]
    price = float(c5.iloc[-1])

    # Advanced momentum checks
    adx_slope, di_sep = adx_rising_and_di_sep(h5, l5, c5, period=14, lookback=10)
    st_dir5 = int(np.sign(compute_supertrend(h5, l5, c5, 10, 3.0)))
    ha_rl5, ha_sign5 = ha_runlen(df5s)
    ich5 = compute_ichimoku(h5, l5, c5, 9, 26, 52)
    aup, adn, aosc = compute_aroon(h5, l5, 25)

    # Trending setup
    trending_setup = (regime in ("trending","drift")) and (ha_sign5 == raw_sign) and (st_dir5 == raw_sign) and (adx_slope > 0) and (di_sep > 8.0)
    if (raw_sign==1 and ich5["above_cloud"]>0 and aosc>0) or (raw_sign==-1 and ich5["above_cloud"]<0 and aosc<0):
        trending_setup = True
    if trending_setup: gmod += 0.07
    else: gmod -= 0.02

    # Mean reversion setup
    meanrev_setup = (regime == "mean_revert" or rmeta["chop"] > 60.0)

    # Multi-timeframe momentum alignment
    if not df60s.empty:
        mtf_align = compute_mtf_momentum_alignment(df1s, df5s, df10s, df60s)
        if mtf_align["aligned"] == raw_sign and mtf_align["strength"] > 0.5:
            gmod += 0.05
        elif mtf_align["aligned"] == -raw_sign:
            gmod -= 0.04

    # RSI/MACD confirmation
    rsi_mid = compute_rsi(c5, 14)
    macd_mid, sig_mid, hist_mid = compute_macd(c5)
    if raw_sign==1 and rsi_mid > 55 and hist_mid > 0: gmod += 0.03
    if raw_sign==-1 and rsi_mid < 45 and hist_mid < 0: gmod += 0.03

    # NR7 / Inside bar on mid TF + break on fast TF
    is_nr7, is_inside = nr7_inside(df5s)
    du1, dl1 = compute_donchian(h1, l1, 20)
    last_price_fast = float(c1.iloc[-1])
    donch_break = (raw_sign==1 and last_price_fast >= du1) or (raw_sign==-1 and last_price_fast <= dl1)
    if is_nr7 and donch_break: gmod += 0.03
    if is_inside and donch_break: gmod += 0.02

    # Stochastic cross trigger for mean reversion
    st_cross_dir = stochastic_cross_dir(h1, l1, c1, 14, 3)
    if meanrev_setup and (st_cross_dir == raw_sign): gmod += 0.02

    # RSI divergence guard (mid TF)
    div_mid = rsi_divergence(h5, l5, c5, 14)
    if div_mid == -raw_sign: gmod -= 0.03
    elif div_mid == raw_sign: gmod += 0.02

    # ATR% band (fast)
    n = min(60, len(c1))
    atr60 = compute_atr(h1.iloc[-n:], l1.iloc[-n:], c1.iloc[-n:], period=n)
    atr_pct = float(atr60/max(last_price_fast,1e-12))
    if atr_pct < CFG.ATR_PCT_MIN or atr_pct > CFG.ATR_PCT_MAX: gmod -= 0.05

    # Micro alignment and turbulence
    if micro_meta is not None:
        micro_align = (np.sign(micro_s) == raw_sign) and (abs(micro_s) >= CFG.MICRO_ALIGN_MIN)
        if micro_align: gmod += 0.03
        else: gmod -= 0.03
        if micro_vol_pctl >= CFG.MICRO_VOL_PERC_CEIL: gmod -= 0.03

    # Rate extremes
    if rate < 0.7: gmod -= 0.02
    elif rate > 8.0: gmod -= 0.02

    # Squeeze gating + BB width percentile
    sq_on, bbkc_ratio = squeeze_state(h5, l5, c5, window=20, bb_k=CFG.SQUEEZE_BB_K, kc_mult=CFG.SQUEEZE_KC_MULT)
    if sq_on and not donch_break: gmod -= 0.03
    elif sq_on and donch_break: gmod += 0.03
    pr, _ = bb_width_percentile(c5, 20, 120)
    if pr < 10.0 and not donch_break: gmod -= 0.02
    if pr < 10.0 and donch_break: gmod += 0.02

    # STARCs / Chandelier confluence
    su, sl, sm = compute_starc(h5, l5, c5, 20, 20, 2.0)
    chand_l, chand_s = chandelier_exits(h5, l5, c5, 22, 3.0)
    if raw_sign==1 and price > max(su, chand_l): gmod += 0.02
    if raw_sign==-1 and price < min(sl, chand_s): gmod += 0.02

    # Structure/SMC gating (via ZigZag)
    pivots = zigzag_swings(h5, l5, c5, CFG.ZZ_PCT, CFG.ZZ_ATR_MULT, CFG.ZZ_MIN_BARS) if CFG.ENABLE_ZIGZAG else []
    if CFG.ENABLE_ZIGZAG and pivots:
        # BOS/CHOCH proxies using last HH/LL vs previous
        highs = [(i,p) for (i,p,k) in pivots if k=='H']
        lows = [(i,p) for (i,p,k) in pivots if k=='L']
        if len(highs) >= 2 and raw_sign==-1 and float(c5.iloc[-1]) < highs[-2][1]: gmod -= 0.02
        if len(lows)  >= 2 and raw_sign==1 and float(c5.iloc[-1]) > lows[-2][1]:  gmod += 0.02
        
        # All pattern checks
        if CFG.ENABLE_TRIANGLES or CFG.ENABLE_FLAGS:
            twf = detect_triangle_wedge(pivots)
            gmod += 0.03*twf["triangle_break"] + 0.02*twf["wedge_break"] + 0.02*twf["flag"]
        if CFG.ENABLE_CHANNELS:
            chn = detect_channel(h5,l5,c5)
            gmod += 0.02*chn["channel_dir"]*raw_sign
        if CFG.ENABLE_HEAD_SHOULDERS:
            hs = detect_head_shoulders(pivots)
            gmod += 0.04*hs["hs"]*raw_sign
        if CFG.ENABLE_DOUBLE_TRIPLE:
            dt = detect_double_triple(pivots)
            gmod += 0.02*(dt["double"]+dt["triple"])*raw_sign
        if CFG.ENABLE_WOLFE:
            wv = detect_wolfe_wave(pivots)
            gmod += 0.02*wv["wolfe"]*raw_sign
        if CFG.ENABLE_123_ROSS:
            p123 = detect_123_ross(pivots)
            gmod += 0.02*p123["p123"]*raw_sign
        if CFG.ENABLE_QM:
            qm = detect_quasimodo(pivots)
            gmod += 0.02*qm["qm"]*raw_sign
        if CFG.ENABLE_HARMONIC_ABCD:
            abcd = detect_abcd(pivots)
            gmod += 0.02*abcd["abcd"]*raw_sign

        # SR zones
        if CFG.ENABLE_SR_ZONES:
            zones = sr_zones_from_swings(pivots, CFG.SR_TOL_PCT, CFG.SR_MIN_TOUCHES)
            sbias, z = sr_near_bias(price, zones, CFG.SR_TOL_PCT)
            gmod += 0.03*sbias*raw_sign

        # Order blocks gating
        if CFG.ENABLE_ORDER_BLOCKS:
            ob = detect_order_blocks(df5s, CFG.OB_LOOKBACK_BARS, CFG.OB_IMPULSE_ATR_MULT, CFG.OB_TOL_FRAC)
            gmod += 0.03*ob["ob_bias"]*raw_sign

        # Fib confluence near swing retracement
        if CFG.ENABLE_FIB_CONFLUENCE:
            fibc = fibo_confluence_from_swings(pivots, price, CFG.FIB_TOL_PCT)
            gmod += 0.02*fibc["fib_bias"]*raw_sign

    # Advanced pattern gating
    if CFG.ENABLE_HARMONICS and pivots:
        harmonics = detect_harmonic_patterns(pivots, price)
        harm_sum = harmonics["gartley"] + harmonics["bat"] + harmonics["butterfly"] + harmonics["crab"]
        gmod += 0.03*harm_sum*raw_sign

    # Market Profile proximity
    if CFG.ENABLE_MARKET_PROFILE:
        profile = compute_market_profile(df5s, 300)
        poc_dist = abs(price - profile["poc"]) / max(atr60, 1e-12)
        if poc_dist < 0.5: gmod += 0.02  # Near POC is good
        if profile["value_area_ratio"] < 0.2 or profile["value_area_ratio"] > 0.8:
            gmod -= 0.02  # At extremes of value area

    # Wyckoff phase gating
    if CFG.ENABLE_WYCKOFF:
        wyckoff = detect_wyckoff_phase(df10s, CFG.WYCKOFF_LOOKBACK)
        if wyckoff["phase"] == "accumulation_spring" and raw_sign == 1:
            gmod += 0.05
        elif wyckoff["phase"] == "distribution_upthrust" and raw_sign == -1:
            gmod += 0.05

    # Liquidity sweep bonus
    if CFG.ENABLE_LIQUIDITY_ANALYSIS:
        liquidity = detect_liquidity_levels(df10s)
        if liquidity["recent_sweep"]:
            gmod += 0.03

    # Turtle breakout tilting
    if CFG.ENABLE_TURTLE:
        dc20u, dc20l = compute_donchian(h5,l5,20)
        dc55u, dc55l = compute_donchian(h5,l5,55)
        if raw_sign==1 and (price >= dc20u or price >= dc55u): gmod += 0.03
        if raw_sign==-1 and (price <= dc20l or price <= dc55l): gmod += 0.03

    # Time filters
    if CFG.ENABLE_TIME_FILTERS:
        if check_news_proximity(ts):
            gmod -= 0.05  # Avoid news times
        
        kz_active, kz_session = check_killzone_active(ts)
        if kz_active:
            gmod += CFG.KILLZONE_BOOST

    # Cycle timing
    phase2m = cycle_progress(ts, CFG.EXPIRY_SECONDS, CFG.EXPIRY_OFFSET_SEC)
    if phase2m < 0.02 or phase2m > 0.98: gmod -= 0.015

    g = float(np.clip(1.0 + gmod, 0.65, 1.25))
    
    return g, {
        "trending_setup": trending_setup, "meanrev_setup": meanrev_setup,
        "donch_break": donch_break, "st_cross_dir": st_cross_dir,
        "adx_slope": adx_slope, "di_sep": di_sep,
        "squeeze_on": sq_on, "atr_pct": atr_pct
    }

# Per-tick micro adjust to gate (lightweight)
def micro_gate_adjust(micro_s: float, raw_sign: int, micro_vol_pctl: float, 
                      renko_dir: int = 0, order_flow_imb: float = 0.0) -> float:
    gmod = 0.0
    align = (np.sign(micro_s) == raw_sign) and (abs(micro_s) >= CFG.MICRO_ALIGN_MIN)
    if align: gmod += 0.03
    else:     gmod -= 0.03
    
    if renko_dir != 0 and renko_dir == raw_sign:
        gmod += 0.02
    
    if micro_vol_pctl >= CFG.MICRO_VOL_PERC_CEIL: 
        gmod -= 0.03
    
    # Order flow imbalance
    if abs(order_flow_imb) > 0.3:
        if np.sign(order_flow_imb) == raw_sign:
            gmod += 0.02
        else:
            gmod -= 0.02
    
    return float(gmod)
# =======================
# Minimal print and CSV
# =======================
def minimal_print(ts, symbol, direction, confidence, qband, phase2m):
    ts_str = ts_to_str(ts)
    pct = int(phase2m*100)
    print(f"[{ts_str}] {symbol} | {direction.upper()} {confidence*100:5.1f}% ({qband}) | 2m:{pct:02d}%")

def ensure_csv(path, headers):
    dir_path = os.path.dirname(path)
    if dir_path:  # Only create if there's a directory path
        os.makedirs(dir_path, exist_ok=True)
    if not os.path.isfile(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(headers)

def append_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)

# Optional async CSV writer
async def csv_writer(path, headers, q: asyncio.Queue):
    ensure_csv(path, headers)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        while True:
            row = await q.get()
            if row is None:
                break
            writer.writerow(row)
            q.task_done()

# =======================
# Background heavy-calculation worker (1 Hz)
# =======================
async def heavy_calc_worker(q: asyncio.Queue, state: dict, state_lock: asyncio.Lock):
    # Expects items: (ts, df1s, df5s, df10s, df60s, ts_arr, pr_arr, rate)
    while True:
        item = await q.get()
        if item is None:
            break
        try:
            ts, df1s, df5s, df10s, df60s, ts_arr, pr_arr, rate = item

            # Regime (heavy)
            regime, rmeta = detect_regime_adaptive(df1s, rate)

            # Per-TF scores (heavy)
            tf_fast, contrib_fast, meta_fast = score_tf(df1s)
            tf_mid,  contrib_mid,  meta_mid = score_tf(df5s)
            tf_slow, contrib_slow, meta_slow = score_tf(df10s)
            tf_anchor, contrib_anchor, meta_anchor = score_tf(df60s) if not df60s.empty else (0.0, {}, {"adx": 0.0, "chop": 50.0})

            # Hurst + squeeze (heavy-ish)
            H = estimate_hurst(ts_arr, pr_arr, CFG.HURST_WINDOW_SEC)
            sq_on, _ = squeeze_state(df5s["high"], df5s["low"], df5s["close"], 
                                   window=20, bb_k=CFG.SQUEEZE_BB_K, kc_mult=CFG.SQUEEZE_KC_MULT)

            # Dynamic weights (rule-based)
            weights = dynamic_weights_with_micro(regime, ts, rate, H, squeeze_on=sq_on)

            # Base gate (no micro influence; micro added per tick)
            base_sign = 1 if (weights["fast"]*tf_fast + weights["mid"]*tf_mid + 
                             weights["slow"]*tf_slow + weights["anchor"]*tf_anchor) >= 0 else -1
            
            gate_base, gate_meta = compute_gate(
                ts=ts,
                regime=regime,
                raw_sign=base_sign,
                tf_fast=tf_fast, tf_mid=tf_mid, tf_slow=tf_slow, tf_anchor=tf_anchor,
                micro_s=0.0, micro_meta=None, micro_vol_pctl=50.0,
                df1s=df1s, df5s=df5s, df10s=df10s, df60s=df60s,
                rate=rate, rmeta=rmeta, squeeze_on=sq_on
            )

            # Additional heavy computations
            # Seasonality
            seasonality = compute_intraday_seasonality(df1s, CFG.SEASONALITY_LOOKBACK_DAYS) if CFG.ENABLE_SEASONALITY else {
                "hourly_bias": {}, "current_hour_bias": 0.0
            }
            
            # Market Profile
            profiles = {}
            if CFG.ENABLE_MARKET_PROFILE:
                for period in CFG.PROFILE_PERIODS:
                    profiles[f"profile_{period}"] = compute_market_profile(df1s, period)
            
            # Wyckoff
            wyckoff = detect_wyckoff_phase(df10s, CFG.WYCKOFF_LOOKBACK) if CFG.ENABLE_WYCKOFF else {
                "phase": "unknown", "strength": 0.0
            }
            
            # Liquidity
            liquidity = detect_liquidity_levels(df10s) if CFG.ENABLE_LIQUIDITY_ANALYSIS else {
                "levels": [], "recent_sweep": False
            }
            
            # Cycles
            cycle = detect_dominant_cycle(df5s["close"]) if CFG.ENABLE_CYCLES else {
                "period": 0, "strength": 0.0, "phase": 0.0
            }

            # Publish atomically
            new_state = {
                "ts": ts,
                "regime": regime, "rmeta": rmeta,
                "tf_fast": tf_fast, "tf_mid": tf_mid, "tf_slow": tf_slow, "tf_anchor": tf_anchor,
                "contrib_fast": contrib_fast, "contrib_mid": contrib_mid, 
                "contrib_slow": contrib_slow, "contrib_anchor": contrib_anchor,
                "meta_fast": meta_fast, "meta_mid": meta_mid, 
                "meta_slow": meta_slow, "meta_anchor": meta_anchor,
                "H": H, "squeeze_on": sq_on,
                "weights": weights,
                "gate_base": gate_base,
                "gate_meta": gate_meta,
                "seasonality": seasonality,
                "profiles": profiles,
                "wyckoff": wyckoff,
                "liquidity": liquidity,
                "cycle": cycle
            }
            async with state_lock:
                state.update(new_state)

        except Exception as e:
            print(f"Heavy calc error: {e}")
        finally:
            q.task_done()

# =======================
# Performance Tracking
# =======================
class PerformanceTracker:
    def __init__(self, window=1000):
        self.window = window
        self.pattern_hits = {}
        self.indicator_hits = {}
        self.regime_performance = {}
        self.time_performance = {}
        
    def record_signal(self, signal_data: dict, outcome: float):
        """Record signal and its outcome for performance tracking"""
        # Track pattern performance
        for pattern, score in signal_data.get("patterns", {}).items():
            if abs(score) > 0.1:
                if pattern not in self.pattern_hits:
                    self.pattern_hits[pattern] = deque(maxlen=self.window)
                self.pattern_hits[pattern].append((score, outcome))
        
        # Track indicator performance
        for indicator, score in signal_data.get("indicators", {}).items():
            if abs(score) > 0.1:
                if indicator not in self.indicator_hits:
                    self.indicator_hits[indicator] = deque(maxlen=self.window)
                self.indicator_hits[indicator].append((score, outcome))
        
        # Track regime performance
        regime = signal_data.get("regime", "unknown")
        if regime not in self.regime_performance:
            self.regime_performance[regime] = deque(maxlen=self.window)
        self.regime_performance[regime].append(outcome)
        
        # Track time-based performance
        hour = signal_data.get("hour", 0)
        if hour not in self.time_performance:
            self.time_performance[hour] = deque(maxlen=self.window)
        self.time_performance[hour].append(outcome)
    
    def get_performance_stats(self):
        """Get performance statistics for adaptive weighting"""
        stats = {}
        
        # Pattern stats
        stats["patterns"] = {}
        for pattern, hits in self.pattern_hits.items():
            if len(hits) >= 10:
                scores, outcomes = zip(*hits)
                correlation = np.corrcoef(scores, outcomes)[0, 1]
                win_rate = sum(1 for o in outcomes if o > 0) / len(outcomes)
                stats["patterns"][pattern] = {
                    "correlation": float(correlation),
                    "win_rate": float(win_rate),
                    "samples": len(hits)
                }
        
        # Indicator stats
        stats["indicators"] = {}
        for indicator, hits in self.indicator_hits.items():
            if len(hits) >= 10:
                scores, outcomes = zip(*hits)
                correlation = np.corrcoef(scores, outcomes)[0, 1]
                win_rate = sum(1 for o in outcomes if o > 0) / len(outcomes)
                stats["indicators"][indicator] = {
                    "correlation": float(correlation),
                    "win_rate": float(win_rate),
                    "samples": len(hits)
                }
        
        # Regime stats
        stats["regimes"] = {}
        for regime, outcomes in self.regime_performance.items():
            if len(outcomes) >= 5:
                win_rate = sum(1 for o in outcomes if o > 0) / len(outcomes)
                avg_return = np.mean(outcomes)
                stats["regimes"][regime] = {
                    "win_rate": float(win_rate),
                    "avg_return": float(avg_return),
                    "samples": len(outcomes)
                }
        
        # Time stats
        stats["hours"] = {}
        for hour, outcomes in self.time_performance.items():
            if len(outcomes) >= 5:
                win_rate = sum(1 for o in outcomes if o > 0) / len(outcomes)
                avg_return = np.mean(outcomes)
                stats["hours"][hour] = {
                    "win_rate": float(win_rate),
                    "avg_return": float(avg_return),
                    "samples": len(outcomes)
                }
        
        return stats
# =======================
# Main
# =======================
async def main(ssid: str, cfg: Config = CFG):
    try:
        import importlib.metadata as md
        print("BinaryOptionsToolsV2 version:", md.version("BinaryOptionsToolsV2"))
    except Exception:
        pass

    api = PocketOptionAsync(ssid)
    await asyncio.sleep(3)
    stream = await subscribe_with_bootstrap(api, cfg.SYMBOL)

    ring = EnhancedSecondBarRing(window_seconds=cfg.WINDOW_SECONDS)
    ts_buf = deque(maxlen=cfg.MAX_TICKS)
    pr_buf = deque(maxlen=cfg.MAX_TICKS)

    smoothed_score = 0.0
    prev_dir = None
    current_session = None

    last_print_conf = None
    last_print_dir = None
    last_print_time = 0.0
    last_print_sec = None
    last_calc_sec = None

    last_flip_ts = None
    last_flip_strength = 0.0

    micro_vol_hist = deque(maxlen=CFG.MICRO_VOL_HISTORY)

    # Performance tracking
    perf_tracker = PerformanceTracker() if CFG.TRACK_PATTERN_PERFORMANCE else None

    # Shared heavy state and worker
    heavy_state = {
        "ts": 0.0, "regime": "unknown", "rmeta": {"adx":0.0,"chop":50.0},
        "tf_fast": 0.0, "tf_mid": 0.0, "tf_slow": 0.0, "tf_anchor": 0.0,
        "contrib_fast": {}, "contrib_mid": {}, "contrib_slow": {}, "contrib_anchor": {},
        "meta_fast": {}, "meta_mid": {}, "meta_slow": {}, "meta_anchor": {},
        "H": 0.5, "squeeze_on": False,
        "weights": {"fast":cfg.W_BASE_FAST, "mid":cfg.W_BASE_MID, 
                   "slow":cfg.W_BASE_SLOW, "micro":cfg.W_BASE_MICRO, "anchor":cfg.W_BASE_ANCHOR},
        "gate_base": 1.0,
        "gate_meta": {},
        "seasonality": {"hourly_bias": {}, "current_hour_bias": 0.0},
        "profiles": {},
        "wyckoff": {"phase": "unknown", "strength": 0.0},
        "liquidity": {"levels": [], "recent_sweep": False},
        "cycle": {"period": 0, "strength": 0.0, "phase": 0.0}
    }
    state_lock = asyncio.Lock()
    snap_q = asyncio.Queue(maxsize=1)
    worker_task = asyncio.create_task(heavy_calc_worker(snap_q, heavy_state, state_lock))

    # Optional async CSV writer
    log_q = None
    writer_task = None
    if CFG.ASYNC_CSV_WRITER and CFG.LOG_DETAILED_CSV:
        log_q = asyncio.Queue(maxsize=1000)
        writer_task = asyncio.create_task(csv_writer(
            os.path.join(CFG.LOG_DIR, CFG.LOG_FILE),
            ["timestamp","iso","symbol","session","direction",
             "conf_agg","conf_base","quality",
             "score_smoothed","score_raw","margin",
             "tf_fast","tf_mid","tf_slow","tf_anchor","micro_s",
             "regime","adx","chop","hurst","efficiency",
             "w_fast","w_mid","w_slow","w_anchor","w_micro",
             "phase2m","gate",
             "micro_vel","micro_imb","micro_run","micro_vol",
             "order_flow_imb","renko_dir",
             "wyckoff_phase","liquidity_sweep","cycle_period","cycle_phase",
             "seasonality_bias","poc_distance",
             "contrib_fast_json","contrib_mid_json","contrib_slow_json","contrib_anchor_json"],
            log_q
        ))

    loop = asyncio.get_running_loop()
    last_signal_ts = None  # cooldown

    async for event in stream:
        ts, price = parse_tick(event)
        if ts is None or price is None:
            continue

        ring.update(ts, price)
        ts_buf.append(ts)
        pr_buf.append(price)

        # Tick-rate (fast)
        ts_arr = np.array(ts_buf, dtype=float)
        pr_arr = np.array(pr_buf, dtype=float)
        cutoff = ts_arr[-1] - CFG.TICKRATE_WINDOW_SEC
        idx = np.searchsorted(ts_arr, cutoff, side='left')
        rate = (len(ts_arr) - idx) / max(CFG.TICKRATE_WINDOW_SEC, 1)

        # New second: build bars & push snapshot to worker (latest only)
        sec_now = int(ts)
        if last_calc_sec != sec_now:
            last_calc_sec = sec_now
            df1s = ring.dataframe()
            df5s = aggregate_scale(df1s, CFG.TF_MID)
            df10s = aggregate_scale(df1s, CFG.TF_SLOW)
            df60s = aggregate_scale(df1s, CFG.TF_ANCHOR)
            
            # Drop stale snapshot if queue is full
            if snap_q.full():
                try: 
                    _ = snap_q.get_nowait()
                    snap_q.task_done()
                except: 
                    pass
            await snap_q.put((ts, df1s, df5s, df10s, df60s, ts_arr.copy(), pr_arr.copy(), rate))

        # Micro every tick (denoised)
        micro_s, micro_meta = micro_score(ts_arr, pr_arr, CFG.MICRO_WINDOW_TICKS, 1.0)
        micro_vol_hist.append(micro_meta["vol"])
        mv_arr = np.array(micro_vol_hist, dtype=float)
        micro_vol_pctl = float((np.sum(mv_arr <= micro_meta["vol"]) / mv_arr.size) * 100.0) if mv_arr.size > 10 else 50.0

        # Order flow imbalance
        order_flow_imb = ring.get_order_flow_imbalance(CFG.ORDER_FLOW_IMBALANCE_WINDOW)

        # Optional Renko bias
        renko_dir = 0
        if CFG.ENABLE_RENKO_MICRO:
            # brick size from 1s ATR of last 120s if available, fallback to pct
            df1s_tmp = ring.dataframe()
            if len(df1s_tmp) >= 30:
                atr1s = compute_atr(df1s_tmp["high"], df1s_tmp["low"], df1s_tmp["close"], 
                                  period=min(30,len(df1s_tmp)-1))
                brick = max(atr1s*CFG.RENKO_ATR_MULT, price*0.00005)  # 0.005% floor
                renko_dir = renko_direction_from_prices(pr_arr[-300:], brick)

        # Snapshot heavy state atomically
        async with state_lock:
            st = heavy_state.copy()
        
        tf_fast = st["tf_fast"]
        tf_mid = st["tf_mid"]
        tf_slow = st["tf_slow"]
        tf_anchor = st["tf_anchor"]
        weights = st["weights"]
        regime = st["regime"]
        rmeta = st["rmeta"]
        gate_base = st["gate_base"]

        # Combine TFs + micro (use gate_base + micro adjust per tick)
        raw_score_no_micro = (weights["fast"]*tf_fast +
                              weights["mid"]*tf_mid +
                              weights["slow"]*tf_slow +
                              weights["anchor"]*tf_anchor)
        raw_score_tick = raw_score_no_micro + weights["micro"]*micro_s
        raw_sign = 1 if raw_score_tick >= 0 else -1

        g = float(np.clip(gate_base + micro_gate_adjust(micro_s, raw_sign, micro_vol_pctl, 
                                                        renko_dir, order_flow_imb), 0.65, 1.25))
        raw_score = float(np.clip(raw_score_tick * g, -1.0, 1.0))

        # Smoothing + hysteresis
        smoothed_score = CFG.SCORE_EMA_ALPHA*raw_score + (1.0-CFG.SCORE_EMA_ALPHA)*smoothed_score

        base_margin = CFG.HYST_BASE_MARGIN + (CFG.HYST_MAX_MARGIN-CFG.HYST_BASE_MARGIN)*float(
            np.clip((rmeta["chop"]-30.0)/40.0,0,1))
        if micro_s != 0:
            if (micro_s>=0)==(smoothed_score>=0):
                base_margin = max(0.0, base_margin*(1.0 - 0.25*min(abs(micro_s),1.0)))
            else:
                base_margin = base_margin*(1.0 + 0.50*min(abs(micro_s),1.0))
        prog2m = cycle_progress(ts, CFG.EXPIRY_SECONDS, CFG.EXPIRY_OFFSET_SEC)
        margin = base_margin*(1.15 - 0.30*prog2m)

        proposed_dir = "buy" if smoothed_score >= 0 else "sell"
        direction = proposed_dir
        if prev_dir is not None and proposed_dir != prev_dir and abs(smoothed_score) < margin:
            direction = prev_dir

        if prev_dir is not None and direction != prev_dir:
            if last_flip_ts is None:
                last_flip_ts = ts
                last_flip_strength = abs(smoothed_score)
            else:
                dwell = ts - last_flip_ts
                overshoot = abs(smoothed_score) > (last_flip_strength + CFG.FLIP_OVERSHOOT_MARGIN)
                if dwell < CFG.DIRECTION_MIN_DWELL_SECS and not overshoot:
                    direction = prev_dir
                else:
                    last_flip_ts = ts
                    last_flip_strength = abs(smoothed_score)
        prev_dir = direction

        # Confidence + quality
        base_conf = 0.5 + 0.5*abs(smoothed_score)
        agg_conf = aggregate_confidence(
            base_conf=base_conf,
            smoothed_score=smoothed_score,
            raw_score=raw_score,
            tf_fast=tf_fast, tf_mid=tf_mid, tf_slow=tf_slow, tf_anchor=tf_anchor,
            micro_s=micro_s,
            adx=rmeta["adx"], chop=rmeta["chop"],
            ts=ts,
            regime=regime,
            gate=g
        )
        sign_dir = 1 if smoothed_score >= 0 else -1
        tf_agree = sum(1 for tf in [tf_fast, tf_mid, tf_slow, tf_anchor] if (tf >= 0) == (sign_dir == 1))
        qband = quality_band(agg_conf, tf_agree, rmeta["chop"], regime)

        # Session
        hr = (datetime.fromtimestamp(ts).hour if CFG.USE_LOCAL_TIME else datetime.utcfromtimestamp(ts).hour)
        sess = 1 if 6<=hr<14 else 2 if 14<=hr<21 else 3
        if current_session is None or sess != current_session:
            current_session = sess
        # Print exactly once per second
        should_print = True
        if CFG.PRINT_ONE_PER_SECOND:
            should_print = (last_print_sec != sec_now)
        if should_print:
            minimal_print(ts, CFG.SYMBOL, direction, agg_conf, qband, prog2m)
            last_print_dir = direction
            last_print_conf = agg_conf
            last_print_time = loop.time()
            last_print_sec = sec_now

        # Logging (async or direct)
        if CFG.LOG_DETAILED_CSV:
            row = [
                int(ts), ts_to_str(ts), CFG.SYMBOL, current_session, direction,
                round(agg_conf, 6), round(base_conf, 6), qband,
                round(smoothed_score, 6), round(raw_score, 6), round(margin, 6),
                round(tf_fast, 6), round(tf_mid, 6), round(tf_slow, 6), round(tf_anchor, 6), round(micro_s, 6),
                regime, round(rmeta["adx"], 6), round(rmeta["chop"], 6), 
                round(rmeta.get("hurst", 0.5), 6), round(rmeta.get("efficiency", 0.5), 6),
                round(weights["fast"], 6), round(weights["mid"], 6), round(weights["slow"], 6), 
                round(weights["anchor"], 6), round(weights["micro"], 6),
                round(prog2m, 6), round(g, 6),
                round(micro_meta["vel"], 6), round(micro_meta["imb"], 6), 
                round(micro_meta["run"], 6), round(micro_meta["vol"], 6),
                round(order_flow_imb, 6), renko_dir,
                st.get("wyckoff", {}).get("phase", "unknown"), 
                int(st.get("liquidity", {}).get("recent_sweep", False)),
                st.get("cycle", {}).get("period", 0), 
                round(st.get("cycle", {}).get("phase", 0.0), 6),
                round(st.get("seasonality", {}).get("current_hour_bias", 0.0), 6),
                round(st.get("profiles", {}).get("profile_120", {}).get("poc", price) - price, 6),
                json.dumps(st.get("contrib_fast", {})), 
                json.dumps(st.get("contrib_mid", {})), 
                json.dumps(st.get("contrib_slow", {})),
                json.dumps(st.get("contrib_anchor", {}))
            ]
            if CFG.ASYNC_CSV_WRITER and log_q:
                await log_q.put(row)
            else:
                append_csv(os.path.join(CFG.LOG_DIR, CFG.LOG_FILE), row)

        # ---------- Signal emitter (CALL/PUT) ----------
        if CFG.EMIT_SIGNALS:
            ok_conf = agg_conf >= CFG.SIGNAL_CONF_THRESHOLD
            ok_gate = g >= CFG.SIGNAL_G_MIN
            ok_tfa  = tf_agree >= CFG.SIGNAL_TF_AGREE_MIN
            now = ts
            cooldown_ok = (last_signal_ts is None) or ((now - last_signal_ts) >= CFG.SIGNAL_COOLDOWN_SEC)
            
            if ok_conf and ok_gate and ok_tfa and cooldown_ok:
                callput = "CALL" if direction == "buy" else "PUT"
                expiry = CFG.EXPIRY_SECONDS

                # Reasons: top-K contributors across TFs + gate_meta + advanced features
                contrib = []
                for key, val in st.get("contrib_fast", {}).items():
                    contrib.append(("fast:"+key, weights["fast"]*val))
                for key, val in st.get("contrib_mid", {}).items():
                    contrib.append(("mid:"+key,  weights["mid"]*val))
                for key, val in st.get("contrib_slow", {}).items():
                    contrib.append(("slow:"+key, weights["slow"]*val))
                for key, val in st.get("contrib_anchor", {}).items():
                    contrib.append(("anchor:"+key, weights["anchor"]*val))
                contrib.sort(key=lambda kv: abs(kv[1]), reverse=True)
                top = [f"{k}={v:+.2f}" for k,v in contrib[:CFG.REASONS_TOP_K]]

                gm = st.get("gate_meta", {})
                meta_reasons = []
                if gm.get("donch_break"): meta_reasons.append("DonchianBreak")
                if gm.get("squeeze_on"):  meta_reasons.append("Squeeze")
                if (np.sign(micro_s) == (1 if direction == "buy" else -1)) and abs(micro_s) >= CFG.MICRO_ALIGN_MIN:
                    meta_reasons.append("MicroAlign")
                if st.get("wyckoff", {}).get("phase", "").startswith("accumulation") and direction == "buy":
                    meta_reasons.append("WyckoffAccum")
                if st.get("wyckoff", {}).get("phase", "").startswith("distribution") and direction == "sell":
                    meta_reasons.append("WyckoffDist")
                if st.get("liquidity", {}).get("recent_sweep", False):
                    meta_reasons.append("LiquiditySweep")
                if abs(order_flow_imb) > 0.3 and np.sign(order_flow_imb) == (1 if direction == "buy" else -1):
                    meta_reasons.append("OrderFlowAlign")
                
                reasons = meta_reasons + top

                # Print signal
                ts_str = ts_to_str(ts)
                print(f"\n[SIGNAL] {ts_str} {CFG.SYMBOL} {callput} conf={agg_conf*100:.1f}% gate={g:.2f} tfAgree={tf_agree}/4 expiry={expiry}s")
                print(f"         Regime: {regime} | ADX: {rmeta['adx']:.1f} | Chop: {rmeta['chop']:.1f}")
                print(f"         Reasons: {'; '.join(reasons[:CFG.REASONS_TOP_K])}\n")

                # Log to signals.csv
                if CFG.LOG_SIGNALS:
                    ensure_csv(os.path.join(CFG.LOG_DIR, CFG.SIGNALS_FILE),
                               ["timestamp","iso","symbol","direction","expiry_s","conf","gate","tf_agree",
                                "tf_fast","tf_mid","tf_slow","tf_anchor","micro_s",
                                "regime","adx","chop","hurst","efficiency",
                                "wyckoff_phase","liquidity_sweep","cycle_period",
                                "order_flow_imb","renko_dir","reasons"])
                    append_csv(os.path.join(CFG.LOG_DIR, CFG.SIGNALS_FILE), [
                        int(ts), ts_str, CFG.SYMBOL, callput, expiry,
                        round(agg_conf,6), round(g,6), tf_agree,
                        round(tf_fast,6), round(tf_mid,6), round(tf_slow,6), 
                        round(tf_anchor,6), round(micro_s,6),
                        regime, round(rmeta["adx"],6), round(rmeta["chop"],6),
                        round(rmeta.get("hurst", 0.5),6), round(rmeta.get("efficiency", 0.5),6),
                        st.get("wyckoff", {}).get("phase", "unknown"),
                        int(st.get("liquidity", {}).get("recent_sweep", False)),
                        st.get("cycle", {}).get("period", 0),
                        round(order_flow_imb,6), renko_dir,
                        json.dumps(reasons[:CFG.REASONS_TOP_K])
                    ])

                # Track performance if enabled
                if perf_tracker:
                    signal_data = {
                        "patterns": {k:v for k,v in st.get("contrib_mid", {}).items() 
                                   if k in ["double","triple","hs","triangle_break","wedge_break",
                                           "gartley","bat","butterfly","crab"]},
                        "indicators": {k:v for k,v in st.get("contrib_mid", {}).items() 
                                     if k in ["rsi","macd","stoch","adx","cci"]},
                        "regime": regime,
                        "hour": hr
                    }
                    # Note: outcome would need to be tracked separately in production
                    # perf_tracker.record_signal(signal_data, outcome)

                last_signal_ts = now

    # Graceful shutdown (if stream ends)
    try:
        await snap_q.put(None)
    except Exception:
        pass
    
    if worker_task:
        await worker_task
    
    if writer_task and log_q:
        try:
            await log_q.put(None)
            await writer_task
        except Exception:
            pass

if __name__ == '__main__':
    ssid = input('Please enter your ssid: ')
    asyncio.run(main(ssid, CFG))