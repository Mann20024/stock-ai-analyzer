# src/ml_engine/lstm_model.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Bidirectional, 
    BatchNormalization, Attention
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam
import joblib
import os
import logging

logger = logging.getLogger(__name__)


class LSTMStockPredictor:
    """
    Bidirectional LSTM model for stock price forecasting
    
    Architecture rationale:
    - Bidirectional LSTM: Learns patterns from both past and future context
    - Multiple LSTM layers: Captures complex temporal dependencies
    - Dropout: Prevents overfitting on limited stock data
    - BatchNormalization: Stabilizes training
    
    Features used:
    - Price data (OHLCV)
    - Technical indicators (RSI, MACD, BB, etc.)
    - Time-series features (day of week, month, etc.)
    """
    
    def __init__(
        self,
        lookback_window: int = 60,
        forecast_days: int = 30,
        features: list = None
    ):
        self.lookback_window = lookback_window
        self.forecast_days = forecast_days
        self.price_scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.history = None
        
        # Default features for LSTM input
        self.feature_columns = features or [
            'close', 'open', 'high', 'low', 'volume',
            'rsi_14', 'macd_line', 'macd_signal', 'macd_histogram',
            'bb_upper', 'bb_lower', 'bb_percent',
            'sma_20', 'sma_50', 'ema_21',
            'atr_14', 'adx', 'obv', 'volume_ratio',
            'returns', 'price_above_sma50'
        ]
    
    def prepare_data(
        self, df: pd.DataFrame
    ) -> tuple:
        """
        Prepare sequences for LSTM training
        
        Returns:
            X_train, X_test, y_train, y_test, dates_test
        """
        # Select available features
        available_features = [
            col for col in self.feature_columns 
            if col in df.columns
        ]
        
        if not available_features:
            raise ValueError("No feature columns found in dataframe")
        
        # Drop rows with NaN
        data = df[available_features + ['close']].dropna()
        
        # Scale features
        scaled_features = self.feature_scaler.fit_transform(
            data[available_features]
        )
        scaled_close = self.price_scaler.fit_transform(
            data[['close']]
        )
        
        # Create sequences
        X, y = [], []
        for i in range(self.lookback_window, len(scaled_features) - self.forecast_days):
            X.append(scaled_features[i - self.lookback_window:i])
            y.append(scaled_close[i:i + self.forecast_days, 0])
        
        X = np.array(X)
        y = np.array(y)
        
        # Train/test split (time-series aware - no shuffling!)
        split_idx = int(len(X) * 0.8)
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Store test dates for plotting
        dates = data.index[
            self.lookback_window + split_idx:
            len(data) - self.forecast_days
        ]
        
        self.available_features = available_features
        self.n_features = len(available_features)
        
        logger.info(
            f"Data prepared: X_train={X_train.shape}, "
            f"X_test={X_test.shape}, Features={self.n_features}"
        )
        
        return X_train, X_test, y_train, y_test, dates
    
    def build_model(self) -> Sequential:
        """
        Build Bidirectional LSTM architecture
        
        Architecture:
        Input → BiLSTM(128) → Dropout → BiLSTM(64) → 
        Dropout → Dense(64) → Dense(forecast_days)
        """
        model = Sequential([
            # Layer 1: Bidirectional LSTM
            Bidirectional(
                LSTM(
                    128,
                    return_sequences=True,
                    input_shape=(self.lookback_window, self.n_features),
                    kernel_regularizer=tf.keras.regularizers.l2(0.01)
                )
            ),
            BatchNormalization(),
            Dropout(0.3),
            
            # Layer 2: Bidirectional LSTM
            Bidirectional(
                LSTM(
                    64,
                    return_sequences=True,
                    kernel_regularizer=tf.keras.regularizers.l2(0.01)
                )
            ),
            BatchNormalization(),
            Dropout(0.2),
            
            # Layer 3: LSTM
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            # Dense layers
            Dense(64, activation='relu'),
            Dropout(0.1),
            Dense(32, activation='relu'),
            
            # Output layer: forecast_days predictions
            Dense(self.forecast_days, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='huber',           # Robust to outliers
            metrics=['mae', 'mse']
        )
        
        self.model = model
        logger.info(f"Model built: {model.count_params():,} parameters")
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        save_path: str = "data/models/lstm_model.h5"
    ) -> dict:
        """Train the LSTM model with callbacks"""
        
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=1
            ),
            ModelCheckpoint(
                save_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            )
        ]
        
        logger.info("🚀 Starting LSTM training...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        train_loss = self.history.history['loss'][-1]
        val_loss = self.history.history['val_loss'][-1]
        
        logger.info(f"✅ Training complete | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        return {
            'train_loss': train_loss,
            'val_loss': val_loss,
            'epochs_trained': len(self.history.history['loss'])
        }
    
    def predict(
        self, 
        df: pd.DataFrame, 
        n_days: int = None
    ) -> dict:
        """
        Generate price predictions for next n days
        
        Returns:
            Dictionary with predictions and confidence intervals
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        n_days = n_days or self.forecast_days
        
        # Prepare latest sequence
        available_features = [
            col for col in self.feature_columns 
            if col in df.columns
        ]
        
        data = df[available_features].dropna()
        
        if len(data) < self.lookback_window:
            raise ValueError(
                f"Insufficient data. Need {self.lookback_window} rows, "
                f"got {len(data)}"
            )
        
        # Get last lookback_window rows
        last_sequence = data.iloc[-self.lookback_window:].values
        scaled_sequence = self.feature_scaler.transform(last_sequence)
        
        # Reshape for LSTM input
        X = scaled_sequence.reshape(1, self.lookback_window, len(available_features))
        
        # Monte Carlo Dropout for uncertainty estimation
        predictions_mc = []
        
        # Run multiple forward passes with dropout enabled
        for _ in range(100):
            pred = self.model(X, training=True)  # training=True keeps dropout active
            predictions_mc.append(pred.numpy())
        
        predictions_mc = np.array(predictions_mc)  # (100, 1, forecast_days)
        predictions_mc = predictions_mc.squeeze()    # (100, forecast_days)
        
        # Inverse transform
        mean_pred_scaled = predictions_mc.mean(axis=0).reshape(-1, 1)
        std_pred_scaled = predictions_mc.std(axis=0).reshape(-1, 1)
        
        mean_pred = self.price_scaler.inverse_transform(
            mean_pred_scaled
        ).flatten()
        
        # Confidence intervals (approximation)
        upper_scaled = (predictions_mc.mean(axis=0) + 1.96 * predictions_mc.std(axis=0)).reshape(-1, 1)
        lower_scaled = (predictions_mc.mean(axis=0) - 1.96 * predictions_mc.std(axis=0)).reshape(-1, 1)
        
        upper_ci = self.price_scaler.inverse_transform(upper_scaled).flatten()
        lower_ci = self.price_scaler.inverse_transform(lower_scaled).flatten()
        
        # Generate prediction dates
        last_date = df.index[-1]
        pred_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=n_days,
            freq='B'  # Business days
        )[:n_days]
        
        current_price = float(df['close'].iloc[-1])
        predicted_price = float(mean_pred[-1])
        price_change_pct = ((predicted_price - current_price) / current_price) * 100
        
        return {
            'dates': pred_dates,
            'predicted_prices': mean_pred[:n_days],
            'upper_ci': upper_ci[:n_days],
            'lower_ci': lower_ci[:n_days],
            'current_price': current_price,
            'predicted_price_final': predicted_price,
            'price_change_pct': price_change_pct,
            'direction': 'UP' if price_change_pct > 0 else 'DOWN',
            'confidence': float(1 - std_pred_scaled.mean()),  # Simplified
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Evaluate model on test data"""
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        
        # Inverse transform (for 1-day ahead)
        y_pred = self.price_scaler.inverse_transform(
            y_pred_scaled[:, 0].reshape(-1, 1)
        ).flatten()
        y_true = self.price_scaler.inverse_transform(
            y_test[:, 0].reshape(-1, 1)
        ).flatten()
        
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100
        
        return {
            'rmse': round(rmse, 2),
            'mape': round(mape, 2),
            'direction_accuracy': self._direction_accuracy(y_true, y_pred)
        }
    
    def _direction_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate directional accuracy (up/down prediction)"""
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        return float(np.mean(true_direction == pred_direction) * 100)
    
    def save_model(self, path: str = "data/models/"):
        """Save model and scalers"""
        os.makedirs(path, exist_ok=True)
        self.model.save(f"{path}lstm_model.h5")
        joblib.dump(self.price_scaler, f"{path}price_scaler.pkl")
        joblib.dump(self.feature_scaler, f"{path}feature_scaler.pkl")
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str = "data/models/"):
        """Load saved model and scalers"""
        self.model = load_model(f"{path}lstm_model.h5")
        self.price_scaler = joblib.load(f"{path}price_scaler.pkl")
        self.feature_scaler = joblib.load(f"{path}feature_scaler.pkl")
        logger.info("Model loaded successfully")


# ── Prophet Model ─────────────────────────────────────────────────────────────
class ProphetStockForecaster:
    """
    Facebook Prophet for stock price forecasting
    
    Advantages:
    - Handles seasonality (weekly, monthly patterns)
    - Robust to missing data
    - No deep learning required
    - Interpretable components
    
    Best for: Longer-term trend forecasting (weeks to months)
    """
    
    def __init__(self):
        from prophet import Prophet
        self.model = None
        self.Prophet = Prophet
    
    def train_and_predict(
        self,
        df: pd.DataFrame,
        forecast_days: int = 30,
        include_indicators: bool = True
    ) -> dict:
        """
        Train Prophet and generate forecasts
        
        Args:
            df: Stock dataframe with OHLCV and indicators
            forecast_days: Days to forecast ahead
            include_indicators: Whether to add external regressors
        """
        # Prophet requires 'ds' (date) and 'y' (target) columns
        prophet_df = pd.DataFrame({
            'ds': df.index,
            'y': df['close'].values,
        })
        
        # Initialize model with Indian market seasonality
        model = self.Prophet(
            changepoint_prior_scale=0.15,    # Flexibility of trend changes
            seasonality_prior_scale=10,      # Flexibility of seasonality
            seasonality_mode='multiplicative',
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=True,
            interval_width=0.95              # 95% confidence interval
        )
        
        # Add custom seasonalities
        model.add_seasonality(
            name='quarterly',
            period=91.25,
            fourier_order=8,
            prior_scale=10
        )
        
        # Add technical indicators as regressors
        if include_indicators:
            regressor_cols = []
            
            for col in ['rsi_14', 'volume_ratio', 'bb_percent']:
                if col in df.columns:
                    clean_col = df[col].fillna(method='ffill').fillna(0)
                    prophet_df[col] = clean_col.values
                    model.add_regressor(col)
                    regressor_cols.append(col)
        
        # Fit the model
        model.fit(prophet_df)
        self.model = model
        
        # Create future dataframe
        future = model.make_future_dataframe(
            periods=forecast_days,
            freq='B'  # Business days
        )
        
        # Add regressor values for future (use last known value)
        if include_indicators:
            for col in regressor_cols:
                if col in prophet_df.columns:
                    last_val = prophet_df[col].iloc[-1]
                    # For historical: use actual values
                    future[col] = list(prophet_df[col]) + [last_val] * forecast_days
                    future[col] = future[col][:len(future)]
        
        # Generate forecast
        forecast = model.predict(future)
        
        # Extract predictions
        future_forecast = forecast.iloc[-forecast_days:]
        current_price = float(df['close'].iloc[-1])
        predicted_price = float(future_forecast['yhat'].iloc[-1])
        
        return {
            'forecast_df': forecast,
            'future_dates': future_forecast['ds'].values,
            'predicted_prices': future_forecast['yhat'].values,
            'upper_ci': future_forecast['yhat_upper'].values,
            'lower_ci': future_forecast['yhat_lower'].values,
            'trend': future_forecast['trend'].values,
            'current_price': current_price,
            'predicted_price_final': predicted_price,
            'price_change_pct': (
                (predicted_price - current_price) / current_price * 100
            ),
            'model_components': {
                'trend': forecast['trend'].iloc[-1],
                'weekly': forecast.get('weekly', pd.Series([0])).iloc[-1],
                'yearly': forecast.get('yearly', pd.Series([0])).iloc[-1],
            }
        }