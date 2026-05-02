# src/signal_engine/backtester.py

import pandas as pd
import numpy as np
from typing import Dict, List
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class Backtester:
    """
    Simple backtesting engine to evaluate strategy performance
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = 100000,  # ₹1 Lakh
        risk_per_trade: float = 0.02,     # 2% risk per trade
    ):
        self.df = df.copy()
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
    
    def run_macd_strategy(self) -> Dict:
        """Backtest MACD crossover strategy"""
        
        df = self.df.copy()
        
        if 'macd_bullish_cross' not in df.columns:
            raise ValueError("Run TechnicalIndicators.calculate_all() first")
        
        # Initialize portfolio
        capital = self.initial_capital
        position = 0          # Shares held
        entry_price = 0
        trades = []
        portfolio_values = []
        
        for i in range(len(df)):
            row = df.iloc[i]
            current_price = row['close']
            date = df.index[i]
            
            # Entry signal (buy)
            if row.get('macd_bullish_cross', 0) == 1 and position == 0:
                atr = row.get('atr_14', current_price * 0.02)
                stop_loss = current_price - (2 * atr)
                
                # Position sizing
                risk_amount = capital * self.risk_per_trade
                shares = int(risk_amount / (current_price - stop_loss))
                
                if shares > 0 and capital >= shares * current_price:
                    position = shares
                    entry_price = current_price
                    capital -= shares * current_price
                    
                    trades.append({
                        'date': date,
                        'type': 'BUY',
                        'price': current_price,
                        'shares': shares,
                        'capital_after': capital,
                        'stop_loss': stop_loss
                    })
            
            # Exit signal (sell)
            elif row.get('macd_bearish_cross', 0) == 1 and position > 0:
                sell_value = position * current_price
                pnl = sell_value - (position * entry_price)
                capital += sell_value
                
                trades.append({
                    'date': date,
                    'type': 'SELL',
                    'price': current_price,
                    'shares': position,
                    'pnl': pnl,
                    'pnl_pct': (pnl / (position * entry_price)) * 100,
                    'capital_after': capital
                })
                
                position = 0
                entry_price = 0
            
            # Record portfolio value
            portfolio_value = capital + (position * current_price)
            portfolio_values.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'returns': (portfolio_value - self.initial_capital) / self.initial_capital * 100
            })
        
        # Calculate metrics
        trades_df = pd.DataFrame(trades)
        portfolio_df = pd.DataFrame(portfolio_values)
        
        sell_trades = trades_df[trades_df['type'] == 'SELL'] if not trades_df.empty else pd.DataFrame()
        
        if not sell_trades.empty and 'pnl' in sell_trades.columns:
            winning_trades = sell_trades[sell_trades['pnl'] > 0]
            losing_trades = sell_trades[sell_trades['pnl'] < 0]
            
            total_return = (
                (portfolio_df['portfolio_value'].iloc[-1] - self.initial_capital) / 
                self.initial_capital * 100
            )
            
            metrics = {
                'initial_capital': self.initial_capital,
                'final_capital': portfolio_df['portfolio_value'].iloc[-1],
                'total_return_pct': round(total_return, 2),
                'total_trades': len(sell_trades),
                'winning_trades': len(winning_trades),
                'losing_trades': len(losing_trades),
                'win_rate': round(len(winning_trades) / len(sell_trades) * 100, 2) if len(sell_trades) > 0 else 0,
                'avg_profit_pct': round(winning_trades['pnl_pct'].mean(), 2) if len(winning_trades) > 0 else 0,
                'avg_loss_pct': round(losing_trades['pnl_pct'].mean(), 2) if len(losing_trades) > 0 else 0,
                'max_drawdown_pct': self._calculate_max_drawdown(portfolio_df['portfolio_value']),
                'sharpe_ratio': self._calculate_sharpe(portfolio_df['portfolio_value']),
                'best_trade_pct': round(sell_trades['pnl_pct'].max(), 2) if not sell_trades.empty else 0,
                'worst_trade_pct': round(sell_trades['pnl_pct'].min(), 2) if not sell_trades.empty else 0,
            }
        else:
            metrics = {
                'message': 'No completed trades in the period',
                'initial_capital': self.initial_capital,
            }
        
        return {
            'metrics': metrics,
            'trades': trades_df,
            'portfolio': portfolio_df,
        }
    
    def _calculate_max_drawdown(self, portfolio_values: pd.Series) -> float:
        """Calculate maximum drawdown"""
        rolling_max = portfolio_values.expanding().max()
        drawdowns = (portfolio_values - rolling_max) / rolling_max * 100
        return round(abs(drawdowns.min()), 2)
    
    def _calculate_sharpe(
        self, 
        portfolio_values: pd.Series, 
        risk_free_rate: float = 0.065
    ) -> float:
        """Calculate Sharpe Ratio (assuming 6.5% risk-free rate for India)"""
        returns = portfolio_values.pct_change().dropna()
        
        if len(returns) == 0:
            return 0
        
        excess_returns = returns - (risk_free_rate / 252)
        
        if excess_returns.std() == 0:
            return 0
        
        sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
        return round(sharpe, 2)
    
    def plot_backtest_results(self, results: dict) -> go.Figure:
        """Plot backtesting results"""
        portfolio_df = results['portfolio']
        trades_df = results.get('trades', pd.DataFrame())
        
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            subplot_titles=('Portfolio Value (₹)', 'Returns (%)'),
            vertical_spacing=0.05,
            row_heights=[0.6, 0.4]
        )
        
        # Portfolio value
        fig.add_trace(
            go.Scatter(
                x=portfolio_df['date'],
                y=portfolio_df['portfolio_value'],
                name='Portfolio Value',
                line=dict(color='#7B8CDE', width=2),
                fill='tozeroy',
                fillcolor='rgba(123, 140, 222, 0.1)',
            ),
            row=1, col=1
        )
        
        # Initial capital line
        fig.add_hline(
            y=self.initial_capital,
            line_dash='dash',
            line_color='white',
            opacity=0.5,
            annotation_text=f'Initial: ₹{self.initial_capital:,.0f}',
            row=1, col=1
        )
        
        # Add trade markers
        if not trades_df.empty:
            buy_trades = trades_df[trades_df['type'] == 'BUY']
            sell_trades = trades_df[trades_df['type'] == 'SELL']
            
            # Buy markers
            buy_vals = [
                portfolio_df[portfolio_df['date'] == d]['portfolio_value'].values[0]
                if len(portfolio_df[portfolio_df['date'] == d]) > 0
                else self.initial_capital
                for d in buy_trades['date']
            ]
            
            fig.add_trace(
                go.Scatter(
                    x=buy_trades['date'],
                    y=buy_vals,
                    mode='markers',
                    name='Buy',
                    marker=dict(
                        symbol='triangle-up', size=10,
                        color='#26a69a', line=dict(color='white', width=1)
                    ),
                ),
                row=1, col=1
            )
        
        # Returns
        fig.add_trace(
            go.Scatter(
                x=portfolio_df['date'],
                y=portfolio_df['returns'],
                name='Returns %',
                line=dict(color='#FF9800', width=2),
                fill='tozeroy',
                fillcolor='rgba(255, 152, 0, 0.1)',
            ),
            row=2, col=1
        )
        
        fig.add_hline(y=0, line_color='white', opacity=0.3, row=2, col=1)
        
        fig.update_layout(
            title='Backtesting Results - MACD Crossover Strategy',
            template='plotly_dark',
            paper_bgcolor='#131722',
            plot_bgcolor='#131722',
            font=dict(color='#D9D9D9'),
            height=600,
            showlegend=True,
        )
        
        return fig