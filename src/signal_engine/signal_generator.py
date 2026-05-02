# src/signal_engine/signal_generator.py

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum


class Signal(Enum):
    STRONG_BUY = "STRONG BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG SELL"


class RiskLevel(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VERY_HIGH = "VERY HIGH"


@dataclass
class TradeRecommendation:
    """Complete trade recommendation with all parameters"""
    signal: Signal
    confidence: float                  # 0-100%
    risk_level: RiskLevel
    current_price: float
    entry_price: float
    stop_loss: float
    target_1: float                    # Conservative target
    target_2: float                    # Moderate target
    target_3: float                    # Aggressive target
    risk_reward_ratio: float
    max_position_size_pct: float      # % of portfolio to allocate
    reasoning: List[str]              # List of reasons
    warnings: List[str]               # Risk warnings
    indicator_scores: Dict            # Individual indicator scores
    timeframe: str                    # Recommended holding period


class SignalGenerator:
    """
    Multi-factor signal generation engine
    
    Combines:
    1. Technical indicator signals (40% weight)
    2. Candlestick pattern signals (20% weight)
    3. Trend analysis signals (20% weight)
    4. Volume confirmation (10% weight)
    5. ML prediction signals (10% weight)
    
    All signals are normalized to a score between 0-100
    where 0 = Strong Sell, 50 = Hold, 100 = Strong Buy
    """
    
    # Weight allocation for each signal component
    WEIGHTS = {
        'trend': 0.25,
        'momentum': 0.25,
        'pattern': 0.20,
        'volume': 0.15,
        'ml_prediction': 0.15,
    }
    
    def __init__(self, df: pd.DataFrame, stock_info: dict = None):
        self.df = df
        self.latest = df.iloc[-1]
        self.stock_info = stock_info or {}
    
    def generate_signal(
        self,
        ml_prediction: dict = None,
        pattern_result: dict = None,
        sr_levels: dict = None
    ) -> TradeRecommendation:
        """
        Generate comprehensive buy/sell/hold recommendation
        
        Args:
            ml_prediction: Dict from LSTM/Prophet model
            pattern_result: Dict from CandlestickPatterns
            sr_levels: Dict from SupportResistance
        """
        scores = {}
        reasoning = []
        warnings = []
        
        # ── 1. Trend Analysis Score ────────────────────────────────────
        trend_score, trend_reasons = self._calculate_trend_score()
        scores['trend'] = trend_score
        reasoning.extend(trend_reasons)
        
        # ── 2. Momentum Score (RSI, MACD, Stochastic) ─────────────────
        momentum_score, momentum_reasons = self._calculate_momentum_score()
        scores['momentum'] = momentum_score
        reasoning.extend(momentum_reasons)
        
        # ── 3. Pattern Score ───────────────────────────────────────────
        pattern_score, pattern_reasons = self._calculate_pattern_score(pattern_result)
        scores['pattern'] = pattern_score
        reasoning.extend(pattern_reasons)
        
        # ── 4. Volume Confirmation Score ───────────────────────────────
        volume_score, volume_reasons = self._calculate_volume_score()
        scores['volume'] = volume_score
        reasoning.extend(volume_reasons)
        
        # ── 5. ML Prediction Score ─────────────────────────────────────
        ml_score, ml_reasons = self._calculate_ml_score(ml_prediction)
        scores['ml_prediction'] = ml_score
        reasoning.extend(ml_reasons)
        
        # ── Weighted Composite Score ───────────────────────────────────
        composite_score = sum(
            scores[key] * self.WEIGHTS[key] 
            for key in scores
        )
        
        # ── Determine Signal ───────────────────────────────────────────
        signal = self._score_to_signal(composite_score)
        
        # ── Risk Assessment ────────────────────────────────────────────
        risk_level = self._assess_risk(warnings)
        
        # ── Entry/Exit Price Calculation ───────────────────────────────
        trade_params = self._calculate_trade_parameters(
            signal, sr_levels
        )
        
        # ── Position Sizing ────────────────────────────────────────────
        position_size = self._calculate_position_size(
            trade_params['stop_loss'],
            risk_level
        )
        
        # ── Confidence Score ───────────────────────────────────────────
        confidence = self._calculate_confidence(scores, composite_score)
        
        return TradeRecommendation(
            signal=signal,
            confidence=round(confidence, 1),
            risk_level=risk_level,
            current_price=float(self.latest['close']),
            entry_price=trade_params['entry_price'],
            stop_loss=trade_params['stop_loss'],
            target_1=trade_params['target_1'],
            target_2=trade_params['target_2'],
            target_3=trade_params['target_3'],
            risk_reward_ratio=trade_params['rr_ratio'],
            max_position_size_pct=position_size,
            reasoning=reasoning,
            warnings=warnings,
            indicator_scores=scores,
            timeframe=self._determine_timeframe(signal, scores)
        )
    
    def _calculate_trend_score(self) -> tuple:
        """Analyze trend indicators (score: 0-100)"""
        score = 50  # Start neutral
        reasons = []
        row = self.latest
        
        # ── Moving Average Analysis ────────────────────────────────────
        close = row['close']
        
        # Price vs key MAs
        if 'sma_200' in row and not pd.isna(row['sma_200']):
            if close > row['sma_200']:
                score += 10
                reasons.append("✅ Price above 200-day SMA (long-term bullish)")
            else:
                score -= 10
                reasons.append("⚠️ Price below 200-day SMA (long-term bearish)")
        
        if 'sma_50' in row and not pd.isna(row['sma_50']):
            if close > row['sma_50']:
                score += 8
                reasons.append("✅ Price above 50-day SMA")
            else:
                score -= 8
                reasons.append("⚠️ Price below 50-day SMA")
        
        if 'sma_20' in row and not pd.isna(row['sma_20']):
            if close > row['sma_20']:
                score += 5
                reasons.append("✅ Price above 20-day SMA")
            else:
                score -= 5
                reasons.append("⚠️ Price below 20-day SMA")
        
        # Golden/Death Cross
        if row.get('golden_cross', False):
            score += 15
            reasons.append("🌟 Golden Cross detected (50 SMA crossed above 200 SMA)")
        
        if row.get('death_cross', False):
            score -= 15
            reasons.append("💀 Death Cross detected (50 SMA crossed below 200 SMA)")
        
        # ADX Trend Strength
        if 'adx' in row and not pd.isna(row['adx']):
            if row.get('trending_up', 0):
                score += 10
                reasons.append(f"📈 Strong uptrend (ADX: {row['adx']:.1f})")
            elif row.get('trending_down', 0):
                score -= 10
                reasons.append(f"📉 Strong downtrend (ADX: {row['adx']:.1f})")
            elif row['adx'] < 20:
                reasons.append(f"↔️ Weak trend (ADX: {row['adx']:.1f}, sideways market)")
        
        # Ichimoku Cloud
        if 'above_cloud' in row:
            if row['above_cloud']:
                score += 8
                reasons.append("☁️ Price above Ichimoku cloud (bullish)")
            elif row['below_cloud']:
                score -= 8
                reasons.append("☁️ Price below Ichimoku cloud (bearish)")
        
        return np.clip(score, 0, 100), reasons
    
    def _calculate_momentum_score(self) -> tuple:
        """Analyze momentum indicators"""
        score = 50
        reasons = []
        row = self.latest
        
        # ── RSI Analysis ──────────────────────────────────────────────
        if 'rsi_14' in row and not pd.isna(row['rsi_14']):
            rsi = row['rsi_14']
            
            if rsi < 30:
                score += 15
                reasons.append(f"📉 RSI oversold ({rsi:.1f}) - Potential bounce")
            elif rsi < 40:
                score += 8
                reasons.append(f"📊 RSI approaching oversold ({rsi:.1f})")
            elif rsi > 70:
                score -= 15
                reasons.append(f"📈 RSI overbought ({rsi:.1f}) - Potential pullback")
            elif rsi > 60:
                score -= 5
                reasons.append(f"📊 RSI approaching overbought ({rsi:.1f})")
            else:
                reasons.append(f"📊 RSI neutral ({rsi:.1f})")
            
            # RSI divergence
            if row.get('rsi_bullish_div', 0):
                score += 12
                reasons.append("🔄 Bullish RSI divergence detected")
            elif row.get('rsi_bearish_div', 0):
                score -= 12
                reasons.append("🔄 Bearish RSI divergence detected")
        
        # ── MACD Analysis ─────────────────────────────────────────────
        if 'macd_line' in row and not pd.isna(row['macd_line']):
            if row.get('macd_bullish_cross', 0):
                score += 15
                reasons.append("🎯 MACD bullish crossover signal")
            elif row.get('macd_bearish_cross', 0):
                score -= 15
                reasons.append("🎯 MACD bearish crossover signal")
            
            if row.get('macd_above_zero', 0):
                score += 5
                reasons.append("✅ MACD above zero line (bullish momentum)")
            else:
                score -= 5
                reasons.append("⚠️ MACD below zero line (bearish momentum)")
            
            if row.get('macd_hist_increasing', 0):
                score += 5
                reasons.append("📈 MACD histogram increasing (strengthening momentum)")
        
        # ── Stochastic Analysis ────────────────────────────────────────
        if 'stoch_k' in row and not pd.isna(row['stoch_k']):
            stoch_k = row['stoch_k']
            
            if stoch_k < 20:
                score += 10
                reasons.append(f"📉 Stochastic oversold ({stoch_k:.1f})")
            elif stoch_k > 80:
                score -= 10
                reasons.append(f"📈 Stochastic overbought ({stoch_k:.1f})")
            
            if row.get('stoch_bullish_cross', 0):
                score += 10
                reasons.append("🎯 Stochastic bullish crossover in oversold zone")
        
        # ── Bollinger Bands ────────────────────────────────────────────
        if 'bb_percent' in row and not pd.isna(row['bb_percent']):
            bb_pct = row['bb_percent']
            
            if row.get('price_at_lower_band', 0):
                score += 10
                reasons.append("📊 Price at lower Bollinger Band (oversold)")
            elif row.get('price_at_upper_band', 0):
                score -= 10
                reasons.append("📊 Price at upper Bollinger Band (overbought)")
            
            if row.get('bb_squeeze', 0):
                reasons.append("⚡ Bollinger Band squeeze - Volatility breakout imminent")
        
        return np.clip(score, 0, 100), reasons
    
    def _calculate_pattern_score(self, pattern_result: dict = None) -> tuple:
        """Score based on candlestick patterns"""
        score = 50
        reasons = []
        
        if not pattern_result:
            return score, reasons
        
        pattern_score = pattern_result.get('pattern_score', 0)
        patterns = pattern_result.get('patterns', {})
        
        # Normalize pattern score to 0-100 range
        # pattern_score ranges from about -6 to +6
        score = 50 + (pattern_score / 6) * 30
        
        for pattern_name, info in patterns.items():
            direction = info.get('direction', 'NEUTRAL')
            if direction == 'BULLISH':
                reasons.append(f"🕯️ Bullish {pattern_name.replace('_', ' ').title()} detected")
            elif direction == 'BEARISH':
                reasons.append(f"🕯️ Bearish {pattern_name.replace('_', ' ').title()} detected")
        
        return np.clip(score, 0, 100), reasons
    
    def _calculate_volume_score(self) -> tuple:
        """Score based on volume confirmation"""
        score = 50
        reasons = []
        row = self.latest
        
        if 'volume_ratio' in row and not pd.isna(row['volume_ratio']):
            vol_ratio = row['volume_ratio']
            
            if vol_ratio > 2.0:
                if row.get('volume_price_confirm', 0):
                    score += 20
                    reasons.append(
                        f"📊 Very high volume ({vol_ratio:.1f}x avg) with price rise - Strong confirmation"
                    )
                else:
                    score -= 10
                    reasons.append(
                        f"⚠️ High volume ({vol_ratio:.1f}x avg) with price drop - Distribution"
                    )
            elif vol_ratio > 1.5:
                score += 10
                reasons.append(f"📊 Above average volume ({vol_ratio:.1f}x) - Good confirmation")
            elif vol_ratio < 0.7:
                score -= 5
                reasons.append(f"⚠️ Low volume ({vol_ratio:.1f}x avg) - Weak conviction")
        
        # OBV trend
        if 'obv' in self.df.columns:
            obv_trend = self.df['obv'].tail(10).is_monotonic_increasing
            if obv_trend:
                score += 10
                reasons.append("📈 OBV trending up - Accumulation phase")
        
        # Money Flow
        if 'mfi' in row and not pd.isna(row['mfi']):
            mfi = row['mfi']
            if mfi > 80:
                score -= 10
                reasons.append(f"⚠️ Money Flow Index overbought ({mfi:.1f})")
            elif mfi < 20:
                score += 10
                reasons.append(f"✅ Money Flow Index oversold ({mfi:.1f})")
        
        return np.clip(score, 0, 100), reasons
    
    def _calculate_ml_score(self, ml_prediction: dict = None) -> tuple:
        """Score based on ML model predictions"""
        score = 50
        reasons = []
        
        if not ml_prediction:
            return score, ["ℹ️ ML prediction not available"]
        
        price_change_pct = ml_prediction.get('price_change_pct', 0)
        confidence = ml_prediction.get('confidence', 0.5)
        
        # Convert price change to score
        if price_change_pct > 5:
            score = 80
            reasons.append(
                f"🤖 AI predicts +{price_change_pct:.1f}% price increase "
                f"(confidence: {confidence*100:.0f}%)"
            )
        elif price_change_pct > 2:
            score = 65
            reasons.append(
                f"🤖 AI predicts +{price_change_pct:.1f}% moderate increase"
            )
        elif price_change_pct > 0:
            score = 55
            reasons.append(
                f"🤖 AI predicts slight increase of +{price_change_pct:.1f}%"
            )
        elif price_change_pct > -2:
            score = 45
            reasons.append(
                f"🤖 AI predicts slight decrease of {price_change_pct:.1f}%"
            )
        elif price_change_pct > -5:
            score = 35
            reasons.append(
                f"🤖 AI predicts -{abs(price_change_pct):.1f}% decrease"
            )
        else:
            score = 20
            reasons.append(
                f"🤖 AI predicts significant drop of {price_change_pct:.1f}%"
            )
        
        return np.clip(score, 0, 100), reasons
    
    def _score_to_signal(self, score: float) -> Signal:
        """Convert composite score to signal"""
        if score >= 75:
            return Signal.STRONG_BUY
        elif score >= 60:
            return Signal.BUY
        elif score >= 40:
            return Signal.HOLD
        elif score >= 25:
            return Signal.SELL
        else:
            return Signal.STRONG_SELL
    
    def _assess_risk(self, warnings: list) -> RiskLevel:
        """Assess overall risk level"""
        row = self.latest
        risk_score = 0
        
        # Volatility risk
        if 'atr_pct' in row and not pd.isna(row['atr_pct']):
            if row['atr_pct'] > 5:
                risk_score += 3
                warnings.append(
                    f"⚠️ High volatility: ATR is {row['atr_pct']:.1f}% of price"
                )
            elif row['atr_pct'] > 3:
                risk_score += 2
            else:
                risk_score += 1
        
        # Trend risk
        if row.get('strong_trend', 0) == 0:
            risk_score += 1
            warnings.append("⚠️ No clear trend - choppy market conditions")
        
        # Volume risk
        if 'volume_ratio' in row and row.get('volume_ratio', 1) < 0.5:
            risk_score += 1
            warnings.append("⚠️ Very low volume - liquidity risk")
        
        # RSI extremes
        rsi = row.get('rsi_14', 50)
        if not pd.isna(rsi):
            if rsi > 80 or rsi < 20:
                risk_score += 2
                warnings.append(f"⚠️ RSI at extreme ({rsi:.1f}) - mean reversion risk")
        
        if risk_score <= 2:
            return RiskLevel.LOW
        elif risk_score <= 4:
            return RiskLevel.MEDIUM
        elif risk_score <= 6:
            return RiskLevel.HIGH
        else:
            return RiskLevel.VERY_HIGH
    
    def _calculate_trade_parameters(
        self, 
        signal: Signal, 
        sr_levels: dict = None
    ) -> dict:
        """Calculate entry, stop loss, and targets"""
        close = float(self.latest['close'])
        atr = float(self.latest.get('atr_14', close * 0.02))
        
        # Entry price (slight buffer from current price)
        if signal in [Signal.BUY, Signal.STRONG_BUY]:
            entry_price = close * 1.001  # 0.1% above current for breakout
            stop_loss = close - (2 * atr)  # 2 ATR below entry
            
            # Use support level if available
            if sr_levels and sr_levels.get('nearest_support'):
                sr_stop = sr_levels['nearest_support'] * 0.995
                stop_loss = max(stop_loss, sr_stop)  # More conservative
            
            risk = entry_price - stop_loss
            
            target_1 = entry_price + (1.5 * risk)  # 1.5:1 RR
            target_2 = entry_price + (3.0 * risk)  # 3:1 RR
            target_3 = entry_price + (5.0 * risk)  # 5:1 RR
            
            # Cap targets at nearest resistance
            if sr_levels and sr_levels.get('resistance'):
                for i, resistance in enumerate(sr_levels['resistance'][:3]):
                    if i == 0 and resistance < target_1:
                        target_1 = resistance * 0.995
                    elif i == 1 and resistance < target_2:
                        target_2 = resistance * 0.995
        
        elif signal in [Signal.SELL, Signal.STRONG_SELL]:
            entry_price = close * 0.999  # For short selling
            stop_loss = close + (2 * atr)
            risk = stop_loss - entry_price
            
            target_1 = entry_price - (1.5 * risk)
            target_2 = entry_price - (3.0 * risk)
            target_3 = entry_price - (5.0 * risk)
        
        else:  # HOLD
            entry_price = close
            stop_loss = close - (3 * atr)
            risk = entry_price - stop_loss
            target_1 = close + (1.5 * risk)
            target_2 = close + (2.5 * risk)
            target_3 = close + (4 * risk)
        
        rr_ratio = ((target_2 - entry_price) / risk) if risk > 0 else 0
        
        return {
            'entry_price': round(entry_price, 2),
            'stop_loss': round(stop_loss, 2),
            'target_1': round(target_1, 2),
            'target_2': round(target_2, 2),
            'target_3': round(target_3, 2),
            'rr_ratio': round(rr_ratio, 2),
        }
    
    def _calculate_position_size(
        self, 
        stop_loss: float, 
        risk_level: RiskLevel
    ) -> float:
        """
        Calculate position size based on risk management
        Uses the 2% rule: never risk more than 2% of portfolio on one trade
        """
        risk_per_trade = {
            RiskLevel.LOW: 2.0,
            RiskLevel.MEDIUM: 1.5,
            RiskLevel.HIGH: 1.0,
            RiskLevel.VERY_HIGH: 0.5,
        }
        
        max_risk_pct = risk_per_trade.get(risk_level, 1.0)
        
        current_price = float(self.latest['close'])
        stop_distance_pct = abs(current_price - stop_loss) / current_price * 100
        
        if stop_distance_pct > 0:
            position_size = (max_risk_pct / stop_distance_pct) * 100
        else:
            position_size = max_risk_pct
        
        return round(min(position_size, 25), 1)  # Cap at 25% of portfolio
    
    def _calculate_confidence(self, scores: dict, composite: float) -> float:
        """Calculate confidence based on signal agreement"""
        values = list(scores.values())
        
        # Confidence increases when all indicators agree
        std_dev = np.std(values)
        
        # Low std dev = high agreement = high confidence
        agreement_factor = max(0, 1 - (std_dev / 25))
        
        # Extreme composite scores are more confident
        extreme_factor = abs(composite - 50) / 50
        
        confidence = 40 + (agreement_factor * 35) + (extreme_factor * 25)
        return np.clip(confidence, 10, 95)  # Never say 100% confident!
    
    def _determine_timeframe(self, signal: Signal, scores: dict) -> str:
        """Suggest appropriate holding timeframe"""
        row = self.latest
        adx = row.get('adx', 20)
        
        if signal in [Signal.STRONG_BUY, Signal.STRONG_SELL]:
            if not pd.isna(adx) and adx > 35:
                return "Medium-term (1-4 weeks)"
            else:
                return "Short-term (3-7 days)"
        elif signal in [Signal.BUY, Signal.SELL]:
            return "Short to Medium-term (1-2 weeks)"
        else:
            return "Wait for clearer signal"