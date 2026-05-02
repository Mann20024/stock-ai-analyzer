# src/visualization/chart_builder.py

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Optional, Dict, List


class StockChartBuilder:
    """
    Creates interactive Plotly charts for the dashboard
    Professional-grade charts with all indicators and signals
    """
    
    # Color scheme (dark theme)
    COLORS = {
        'bullish': '#26a69a',
        'bearish': '#ef5350',
        'neutral': '#7B8CDE',
        'background': '#131722',
        'text': '#D9D9D9',
        'grid': '#2a2e39',
        'buy_signal': '#00ff88',
        'sell_signal': '#ff4444',
        'hold_signal': '#ffaa00',
        'sma_20': '#ff9800',
        'sma_50': '#2196F3',
        'sma_200': '#9C27B0',
        'ema_21': '#00BCD4',
        'bb_fill': 'rgba(21, 101, 192, 0.1)',
        'cloud_bullish': 'rgba(38, 166, 154, 0.15)',
        'cloud_bearish': 'rgba(239, 83, 80, 0.15)',
    }
    
    def create_main_chart(
        self,
        df: pd.DataFrame,
        symbol: str,
        signals: Optional[Dict] = None,
        ml_prediction: Optional[Dict] = None,
        sr_levels: Optional[Dict] = None,
        show_indicators: List[str] = None
    ) -> go.Figure:
        """
        Create main stock chart with all indicators
        
        Layout:
        - Row 1 (60%): Candlestick + MAs + BB + Volume + S&R + ML prediction
        - Row 2 (15%): MACD
        - Row 3 (12%): RSI
        - Row 4 (13%): Volume
        """
        
        show_indicators = show_indicators or [
            'sma', 'ema', 'bollinger', 'ichimoku'
        ]
        
        # Create subplot layout
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[0.55, 0.15, 0.15, 0.15],
            subplot_titles=(
                f'{symbol} Price Chart',
                'MACD',
                'RSI',
                'Volume'
            )
        )
        
        # ── Row 1: Main Price Chart ────────────────────────────────────
        # Candlestick
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df['open'],
                high=df['high'],
                low=df['low'],
                close=df['close'],
                name='OHLC',
                increasing_line_color=self.COLORS['bullish'],
                decreasing_line_color=self.COLORS['bearish'],
                increasing_fillcolor=self.COLORS['bullish'],
                decreasing_fillcolor=self.COLORS['bearish'],
            ),
            row=1, col=1
        )
        
        # Moving Averages
        if 'sma' in show_indicators:
            for period, color in [(20, '#ff9800'), (50, '#2196F3'), (200, '#9C27B0')]:
                col_name = f'sma_{period}'
                if col_name in df.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=df.index,
                            y=df[col_name],
                            name=f'SMA {period}',
                            line=dict(color=color, width=1.5),
                            opacity=0.8,
                        ),
                        row=1, col=1
                    )
        
        # EMA
        if 'ema' in show_indicators:
            for period, color in [(21, '#00BCD4'), (55, '#FF5722')]:
                col_name = f'ema_{period}'
                if col_name in df.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=df.index,
                            y=df[col_name],
                            name=f'EMA {period}',
                            line=dict(color=color, width=1.5, dash='dot'),
                            opacity=0.8,
                        ),
                        row=1, col=1
                    )
        
        # Bollinger Bands
        if 'bollinger' in show_indicators and 'bb_upper' in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df['bb_upper'],
                    name='BB Upper', line=dict(color='#1565C0', width=1),
                    opacity=0.7,
                ),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df['bb_lower'],
                    name='BB Lower',
                    line=dict(color='#1565C0', width=1),
                    fill='tonexty',
                    fillcolor=self.COLORS['bb_fill'],
                    opacity=0.7,
                ),
                row=1, col=1
            )
        
        # Support & Resistance Levels
        if sr_levels:
            for level in sr_levels.get('support', [])[:3]:
                fig.add_hline(
                    y=level,
                    line_dash='dash',
                    line_color='#4CAF50',
                    opacity=0.6,
                    annotation_text=f'S: ₹{level:.2f}',
                    annotation_position='right',
                    row=1, col=1
                )
            
            for level in sr_levels.get('resistance', [])[:3]:
                fig.add_hline(
                    y=level,
                    line_dash='dash',
                    line_color='#F44336',
                    opacity=0.6,
                    annotation_text=f'R: ₹{level:.2f}',
                    annotation_position='right',
                    row=1, col=1
                )
        
        # ML Prediction
        if ml_prediction and 'predicted_prices' in ml_prediction:
            self._add_ml_prediction(fig, ml_prediction)
        
        # Buy/Sell Signal Markers
        if signals:
            self._add_signal_markers(fig, df, signals)
        
        # ── Row 2: MACD ───────────────────────────────────────────────
        if 'macd_line' in df.columns:
            # MACD histogram
            colors = [
                self.COLORS['bullish'] if v >= 0 else self.COLORS['bearish']
                for v in df['macd_histogram'].fillna(0)
            ]
            
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df['macd_histogram'],
                    name='MACD Histogram',
                    marker_color=colors,
                    opacity=0.7,
                ),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df['macd_line'],
                    name='MACD', line=dict(color='#2196F3', width=1.5),
                ),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df['macd_signal'],
                    name='Signal', line=dict(color='#FF9800', width=1.5),
                ),
                row=2, col=1
            )
        
        # ── Row 3: RSI ────────────────────────────────────────────────
        if 'rsi_14' in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df['rsi_14'],
                    name='RSI (14)',
                    line=dict(color='#E91E63', width=1.5),
                    fill='tozeroy',
                    fillcolor='rgba(233, 30, 99, 0.1)',
                ),
                row=3, col=1
            )
            
            # Overbought/Oversold lines
            fig.add_hline(y=70, line_dash='dash', line_color='red', opacity=0.5, row=3, col=1)
            fig.add_hline(y=30, line_dash='dash', line_color='green', opacity=0.5, row=3, col=1)
            fig.add_hline(y=50, line_dash='dot', line_color='white', opacity=0.3, row=3, col=1)
        
        # ── Row 4: Volume ─────────────────────────────────────────────
        volume_colors = [
            self.COLORS['bullish'] if c >= o else self.COLORS['bearish']
            for c, o in zip(df['close'], df['open'])
        ]
        
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df['volume'],
                name='Volume',
                marker_color=volume_colors,
                opacity=0.7,
            ),
            row=4, col=1
        )
        
        # Volume MA
        if 'volume_sma_20' in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df['volume_sma_20'],
                    name='Vol MA(20)',
                    line=dict(color='#FF9800', width=1.5),
                ),
                row=4, col=1
            )
        
        # ── Layout Styling ────────────────────────────────────────────
        fig.update_layout(
            title=dict(
                text=f'<b>{symbol} - Technical Analysis Dashboard</b>',
                font=dict(size=18, color=self.COLORS['text'])
            ),
            template='plotly_dark',
            paper_bgcolor=self.COLORS['background'],
            plot_bgcolor=self.COLORS['background'],
            font=dict(color=self.COLORS['text'], size=12),
            height=900,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1,
                bgcolor='rgba(19, 23, 34, 0.8)',
                bordercolor='#2a2e39',
            ),
            xaxis_rangeslider_visible=False,
            hovermode='x unified',
            margin=dict(l=60, r=60, t=80, b=40),
        )
        
        # Grid styling
        for i in range(1, 5):
            fig.update_xaxes(
                gridcolor=self.COLORS['grid'],
                zerolinecolor=self.COLORS['grid'],
                row=i, col=1
            )
            fig.update_yaxes(
                gridcolor=self.COLORS['grid'],
                zerolinecolor=self.COLORS['grid'],
                row=i, col=1
            )
        
        # RSI Y-axis range
        fig.update_yaxes(range=[0, 100], row=3, col=1)
        
        return fig
    
    def _add_ml_prediction(self, fig: go.Figure, ml_prediction: dict):
        """Add ML prediction with confidence interval to chart"""
        dates = ml_prediction['dates']
        prices = ml_prediction['predicted_prices']
        upper = ml_prediction.get('upper_ci', prices * 1.02)
        lower = ml_prediction.get('lower_ci', prices * 0.98)
        
        direction = ml_prediction.get('direction', 'UP')
        pred_color = '#00ff88' if direction == 'UP' else '#ff4444'
        
        # Confidence interval
        fig.add_trace(
            go.Scatter(
                x=list(dates) + list(dates[::-1]),
                y=list(upper) + list(lower[::-1]),
                fill='toself',
                fillcolor=f'rgba(123, 140, 222, 0.15)',
                line=dict(color='rgba(255,255,255,0)'),
                name='95% Confidence',
                showlegend=True,
            ),
            row=1, col=1
        )
        
        # Prediction line
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                name=f'AI Prediction ({direction})',
                line=dict(color=pred_color, width=2, dash='dash'),
                mode='lines+markers',
                marker=dict(size=4),
            ),
            row=1, col=1
        )
    
    def _add_signal_markers(
        self, 
        fig: go.Figure, 
        df: pd.DataFrame, 
        signals: Dict
    ):
        """Add buy/sell signal markers to chart"""
        buy_dates = []
        buy_prices = []
        sell_dates = []
        sell_prices = []
        
        # Check MACD crossovers
        if 'macd_bullish_cross' in df.columns:
            buy_mask = df['macd_bullish_cross'] == 1
            buy_dates.extend(df.index[buy_mask].tolist())
            buy_prices.extend(df['low'][buy_mask].values.tolist())
        
        if 'macd_bearish_cross' in df.columns:
            sell_mask = df['macd_bearish_cross'] == 1
            sell_dates.extend(df.index[sell_mask].tolist())
            sell_prices.extend(df['high'][sell_mask].values.tolist())
        
        # Buy signals
        if buy_dates:
            fig.add_trace(
                go.Scatter(
                    x=buy_dates,
                    y=[p * 0.98 for p in buy_prices],  # Below candle
                    mode='markers+text',
                    name='Buy Signal',
                    marker=dict(
                        symbol='triangle-up',
                        size=12,
                        color=self.COLORS['buy_signal'],
                        line=dict(color='white', width=1)
                    ),
                    text=['BUY'] * len(buy_dates),
                    textposition='bottom center',
                    textfont=dict(color=self.COLORS['buy_signal'], size=9),
                ),
                row=1, col=1
            )
        
        # Sell signals
        if sell_dates:
            fig.add_trace(
                go.Scatter(
                    x=sell_dates,
                    y=[p * 1.02 for p in sell_prices],  # Above candle
                    mode='markers+text',
                    name='Sell Signal',
                    marker=dict(
                        symbol='triangle-down',
                        size=12,
                        color=self.COLORS['sell_signal'],
                        line=dict(color='white', width=1)
                    ),
                    text=['SELL'] * len(sell_dates),
                    textposition='top center',
                    textfont=dict(color=self.COLORS['sell_signal'], size=9),
                ),
                row=1, col=1
            )
    
    def create_gauge_chart(
        self, 
        value: float, 
        title: str, 
        min_val: float = 0,
        max_val: float = 100
    ) -> go.Figure:
        """Create a gauge chart for signal strength"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=value,
            title={'text': title, 'font': {'size': 14}},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [min_val, max_val]},
                'bar': {'color': '#7B8CDE'},
                'steps': [
                    {'range': [0, 25], 'color': '#ef5350'},
                    {'range': [25, 40], 'color': '#ff7043'},
                    {'range': [40, 60], 'color': '#ffee58'},
                    {'range': [60, 75], 'color': '#66bb6a'},
                    {'range': [75, 100], 'color': '#26a69a'},
                ],
                'threshold': {
                    'line': {'color': 'white', 'width': 2},
                    'thickness': 0.8,
                    'value': value
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor=self.COLORS['background'],
            font=dict(color=self.COLORS['text']),
            height=200,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        
        return fig
    
    def create_indicator_heatmap(self, scores: dict) -> go.Figure:
        """Create heatmap of indicator scores"""
        labels = list(scores.keys())
        values = list(scores.values())
        
        colors = []
        for v in values:
            if v >= 65:
                colors.append(self.COLORS['bullish'])
            elif v <= 35:
                colors.append(self.COLORS['bearish'])
            else:
                colors.append('#ffaa00')
        
        fig = go.Figure(go.Bar(
            x=values,
            y=labels,
            orientation='h',
            marker_color=colors,
            text=[f'{v:.0f}/100' for v in values],
            textposition='outside',
        ))
        
        fig.update_layout(
            title='Indicator Scores',
            template='plotly_dark',
            paper_bgcolor=self.COLORS['background'],
            plot_bgcolor=self.COLORS['background'],
            font=dict(color=self.COLORS['text']),
            xaxis=dict(range=[0, 110]),
            height=250,
            margin=dict(l=100, r=80, t=40, b=20),
        )
        
        fig.add_vline(x=50, line_dash='dash', line_color='white', opacity=0.5)
        
        return fig