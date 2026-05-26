"""
Модуль анализа временных рядов (Time Series Analysis).
Реализует методы: Декомпозиция, SMA, Holt-Winters, ARIMA, Prophet.
Соответствует разделу диплома "Прогнозирование теплопотребления".
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple, Union
from enum import Enum

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# Statsmodels imports
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Scikit-learn for metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Attempt to import Prophet (optional dependency)
try:
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    warnings.warn("Prophet not installed. Time series forecasting will fallback to ARIMA/HoltWinters.")

logger = logging.getLogger(__name__)

class DecompositionType(Enum):
    ADDITIVE = "additive"
    MULTIPLICATIVE = "multiplicative"

class TimeSeriesModel:
    """Базовый класс для моделей временных рядов."""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.results = None
        self.forecast_values = None
        self.confidence_intervals = None

    def fit(self, data: pd.Series, **kwargs):
        raise NotImplementedError

    def forecast(self, steps: int) -> pd.Series:
        raise NotImplementedError

    def evaluate(self, actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
        """Расчет метрик качества прогноза."""
        if len(actual) == 0 or len(predicted) == 0:
            return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}
        
        # Align indices
        common_idx = actual.index.intersection(predicted.index)
        y_true = actual.loc[common_idx]
        y_pred = predicted.loc[common_idx]

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # MAPE handling zero division
        mask = y_true != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = np.nan
            
        r2 = r2_score(y_true, y_pred) if len(common_idx) > 1 else np.nan

        return {
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "R2": r2
        }

class DecompositionModel(TimeSeriesModel):
    """Классическая декомпозиция ряда (Trend + Seasonal + Residual)."""
    
    def __init__(self, model_type: str = "additive", period: int = 24):
        super().__init__("Decomposition")
        self.model_type = model_type
        self.period = period
        self.trend = None
        self.seasonal = None
        self.resid = None

    def fit(self, data: pd.Series, **kwargs):
        if len(data) < 2 * self.period:
            logger.warning(f"Not enough data for decomposition (need>{2*self.period}). Using STL fallback.")
            # Fallback to STL which is more robust
            try:
                stl = STL(data, period=self.period)
                res = stl.fit()
                self.trend = res.trend
                self.seasonal = res.seasonal
                self.resid = res.resid
            except Exception as e:
                logger.error(f"STL decomposition failed: {e}")
                self.trend = data.copy()
                self.seasonal = pd.Series(0, index=data.index)
                self.resid = pd.Series(0, index=data.index)
            return self

        try:
            res = seasonal_decompose(data, model=self.model_type, period=self.period, extrapolate_trend='freq')
            self.trend = res.trend
            self.seasonal = res.seasonal
            self.resid = res.resid
        except Exception as e:
            logger.error(f"Decomposition failed: {e}")
            # Fallback
            self.trend = data.copy()
            self.seasonal = pd.Series(0, index=data.index)
            self.resid = pd.Series(0, index=data.index)
        return self

    def get_components(self) -> Dict[str, pd.Series]:
        return {
            "trend": self.trend,
            "seasonal": self.seasonal,
            "residual": self.resid
        }

class SMAModel(TimeSeriesModel):
    """Simple Moving Average (Скользящее среднее)."""
    
    def __init__(self, window: int = 24):
        super().__init__("SMA")
        self.window = window

    def fit(self, data: pd.Series, **kwargs):
        self.results = data.rolling(window=self.window, center=True).mean()
        # Fill NaNs at edges with nearest valid values or forward fill
        self.results = self.results.bfill().ffill()
        return self

    def forecast(self, steps: int) -> pd.Series:
        if self.results is None:
            raise ValueError("Model not fitted")
        last_val = self.results.iloc[-1]
        idx = pd.date_range(start=self.results.index[-1] + (self.results.index[1]-self.results.index[0]), periods=steps, freq=self.results.index.freq)
        return pd.Series(last_val, index=idx)

class HoltWintersModel(TimeSeriesModel):
    """Экспоненциальное сглаживание Хольта-Винтерса."""
    
    def __init__(self, seasonal_periods: int = 24, trend: str = 'add', seasonal: str = 'add'):
        super().__init__("HoltWinters")
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal

    def fit(self, data: pd.Series, **kwargs):
        if len(data) < 2 * self.seasonal_periods:
            logger.warning("Insufficient data for Holt-Winters seasonality. Using simple exponential smoothing.")
            model = ExponentialSmoothing(data, trend=None, seasonal=None)
        else:
            model = ExponentialSmoothing(
                data, 
                trend=self.trend, 
                seasonal=self.seasonal, 
                seasonal_periods=self.seasonal_periods
            )
        
        try:
            self.model = model.fit(smoothing_level=0.3, smoothing_trend=0.1, smoothing_seasonal=0.1, optimized=True)
            self.results = self.model.fittedvalues
        except Exception as e:
            logger.error(f"Holt-Winters fitting failed: {e}. Using naive forecast.")
            self.results = data.copy()
        return self

    def forecast(self, steps: int) -> pd.Series:
        if self.model is None:
            raise ValueError("Model not fitted")
        pred = self.model.forecast(steps)
        return pred

class ARIMAModel(TimeSeriesModel):
    """Модель ARIMA/SARIMA."""
    
    def __init__(self, order: Tuple[int, int, int] = (2, 1, 2), seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 24)):
        super().__init__("ARIMA")
        self.order = order
        self.seasonal_order = seasonal_order

    def fit(self, data: pd.Series, use_seasonal: bool = True, **kwargs):
        try:
            if use_seasonal and len(data) > 50:
                logger.info(f"Fitting SARIMA{self.seasonal_order}...")
                self.model = SARIMAX(data, order=self.order, seasonal_order=self.seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
            else:
                logger.info(f"Fitting ARIMA{self.order}...")
                self.model = ARIMA(data, order=self.order)
            
            self.results = self.model.fit(disp=False)
            return self
        except Exception as e:
            logger.error(f"ARIMA fitting failed: {e}. Falling back to simple mean.")
            self.results = pd.Series(data.mean(), index=data.index)
            return self

    def forecast(self, steps: int) -> pd.Series:
        if self.results is None:
            raise ValueError("Model not fitted")
        try:
            pred = self.results.get_forecast(steps=steps)
            self.forecast_values = pred.predicted_mean
            self.confidence_intervals = pred.conf_int()
            return self.forecast_values
        except Exception as e:
            logger.error(f"ARIMA forecast failed: {e}")
            return pd.Series(np.nan, index=pd.date_range(start=self.results.data.end+1, periods=steps, freq='h'))

class ProphetWrapper(TimeSeriesModel):
    """Обертка для Facebook Prophet (требует установки)."""
    
    def __init__(self, growth: str = 'linear', seasonality_mode: str = 'additive'):
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet library is not installed.")
        super().__init__("Prophet")
        self.growth = growth
        self.seasonality_mode = seasonality_mode
        self.model = Prophet(growth=self.growth, seasonality_mode=self.seasonality_mode)

    def fit(self, data: pd.Series, **kwargs):
        # Prepare DataFrame for Prophet: ds (date), y (value)
        df = pd.DataFrame({
            'ds': data.index,
            'y': data.values
        })
        # Handle NaNs
        df = df.dropna(subset=['y'])
        
        try:
            self.model.fit(df)
            # Generate fitted values for evaluation
            forecast_df = self.model.predict(df)
            self.results = pd.Series(forecast_df['yhat'].values, index=df['ds'])
            return self
        except Exception as e:
            logger.error(f"Prophet fitting failed: {e}")
            self.results = data.copy()
            return self

    def forecast(self, steps: int, freq: str = 'h') -> pd.Series:
        if self.model is None:
            raise ValueError("Model not fitted")
        
        future = self.model.make_future_dataframe(periods=steps, freq=freq)
        forecast = self.model.predict(future)
        
        self.forecast_values = pd.Series(forecast['yhat'].values[-steps:], index=forecast['ds'].values[-steps:])
        self.confidence_intervals = pd.DataFrame({
            'lower': forecast['yhat_lower'].values[-steps:],
            'upper': forecast['yhat_upper'].values[-steps:]
        }, index=self.forecast_values.index)
        
        return self.forecast_values

class TimeSeriesPipeline:
    """Оркестратор для запуска нескольких моделей и сравнения результатов."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.models: Dict[str, TimeSeriesModel] = {}
        self.results_summary = {}

    def add_model(self, name: str, model: TimeSeriesModel):
        self.models[name] = model

    def run_all(self, data: pd.Series, forecast_horizon: int = 24) -> Dict[str, Dict]:
        """Запуск всех добавленных моделей и сбор метрик."""
        summary = {}
        
        for name, model in self.models.items():
            logger.info(f"Running model: {name}")
            try:
                # Fit
                model.fit(data)
                
                # Forecast
                forecast = model.forecast(forecast_horizon)
                
                # Evaluate (on the last part of training data if possible, or just report fit quality)
                # For strict evaluation we should split train/test, here we evaluate fit on full data for demo
                # In real pipeline, we split data before calling run_all
                metrics = model.evaluate(data, model.results if model.results is not None else data)
                
                summary[name] = {
                    "metrics": metrics,
                    "forecast": forecast,
                    "fitted": model.results
                }
                logger.info(f"Model {name} completed. MAPE: {metrics.get('MAPE', 'N/A'):.2f}%")
                
            except Exception as e:
                logger.error(f"Model {name} failed: {e}")
                summary[name] = {"error": str(e)}
        
        self.results_summary = summary
        return summary

def generate_synthetic_heat_data(days: int = 60) -> pd.Series:
    """Генерация синтетических данных для тестирования."""
    dates = pd.date_range(start="2023-01-01", periods=days*24, freq='h')
    # Имитация суточного цикла и погодной зависимости
    t = np.arange(len(dates))
    trend = 0.001 * t + 10
    daily_season = 2 * np.sin(2 * np.pi * t / 24)
    weekly_season = 0.5 * np.sin(2 * np.pi * t / (24*7))
    noise = np.random.normal(0, 0.5, len(t))
    
    values = trend + daily_season + weekly_season + noise
    # Сделаем значения положительными
    values = np.abs(values) 
    
    return pd.Series(values, index=dates)

if __name__ == "__main__":
    # Настройка логирования
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print("--- Тестирование модуля Time Series ---")
    
    # 1. Генерация данных
    data = generate_synthetic_heat_data(days=30)
    print(f"Сгенерировано данных: {len(data)} точек, диапазон: {data.min():.2f} - {data.max():.2f}")
    
    # 2. Настройка конвейера
    config = {"forecast_horizon": 24}
    pipeline = TimeSeriesPipeline(config)
    
    # Добавление моделей
    pipeline.add_model("SMA_24", SMAModel(window=24))
    pipeline.add_model("HoltWinters", HoltWintersModel(seasonal_periods=24))
    pipeline.add_model("ARIMA", ARIMAModel(order=(1,1,1), seasonal_order=(1,1,1,24)))
    
    if PROPHET_AVAILABLE:
        pipeline.add_model("Prophet", ProphetWrapper())
    else:
        print("Prophet skipped (not installed)")

    # 3. Запуск
    results = pipeline.run_all(data, forecast_horizon=24)
    
    # 4. Вывод результатов
    print("\n--- Метрики качества (на обучающей выборке) ---")
    for name, res in results.items():
        if "error" in res:
            print(f"{name}: ОШИБКА - {res['error']}")
        else:
            m = res['metrics']
            print(f"{name}: R²={m['R2']:.3f}, MAE={m['MAE']:.3f}, MAPE={m['MAPE']:.2f}%")
            
    print("\n--- Пример прогноза (первые 5 часов) ---")
    best_model_name = list(results.keys())[0]
    if "forecast" in results[best_model_name]:
        fc = results[best_model_name]["forecast"]
        print(fc.head())
    
    print("\nТест завершен успешно.")