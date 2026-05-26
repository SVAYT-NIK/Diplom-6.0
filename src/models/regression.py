"""
Модуль регрессионного анализа теплопотребления.
Реализует методы: OLS, Ridge, Lasso, Huber (Robust), Quantile, GAM.
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple, Union, Any
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor, QuantileRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from scipy import stats

# Попытка импорта GAM (опционально)
try:
    from pygam import LinearGAM, s
    GAM_AVAILABLE = True
except ImportError:
    GAM_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Игнорирование предупреждений о сходимости для чистоты логов
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class RegressionModel(ABC):
    """Базовый класс для регрессионных моделей."""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False
        self.metrics: Dict[str, float] = {}
        self.coefficients: Optional[np.ndarray] = None
        self.intercept: Optional[float] = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Расчет метрик качества модели."""
        if len(y_true) == 0 or len(y_pred) == 0:
            return {}
        
        # Защита от деления на ноль в MAPE
        mask = y_true != 0
        if not np.any(mask):
            mape = 0.0
        else:
            mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100

        self.metrics = {
            'R2': r2_score(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAPE': mape,
            'N': len(y_true)
        }
        return self.metrics

    def get_summary(self) -> str:
        """Возвращает краткую сводку по модели."""
        return f"{self.name}: R²={self.metrics.get('R2', 0):.3f}, MAE={self.metrics.get('MAE', 0):.4f}"


class OLSModel(RegressionModel):
    """Метод наименьших квадратов (Ordinary Least Squares)."""
    
    def __init__(self):
        super().__init__("OLS")
        self.model = LinearRegression()
        self.p_values: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_fitted = True
        self.coefficients = self.model.coef_
        self.intercept = self.model.intercept_
        
        # Расчет p-значений (упрощенно)
        # Для полноценного статистического вывода лучше использовать statsmodels, 
        # но здесь мы делаем эвристику на основе t-статистики
        y_pred = self.predict(X)
        n = X.shape[0]
        p = X.shape[1]
        mse = np.sum((y - y_pred) ** 2) / (n - p - 1)
        var_coef = mse * np.linalg.inv(X.T @ X).diagonal()
        se_coef = np.sqrt(var_coef)
        t_stats = self.coefficients / se_coef
        self.p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - p - 1))
        
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(X)


class RidgeModel(RegressionModel):
    """Гребневая регрессия (L2 регуляризация)."""
    
    def __init__(self, alpha: float = 1.0):
        super().__init__("Ridge")
        self.alpha = alpha
        self.model = Ridge(alpha=self.alpha)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_fitted = True
        self.coefficients = self.model.coef_
        self.intercept = self.model.intercept_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(X)


class LassoModel(RegressionModel):
    """Лассо регрессия (L1 регуляризация)."""
    
    def __init__(self, alpha: float = 0.1):
        super().__init__("Lasso")
        self.alpha = alpha
        self.model = Lasso(alpha=self.alpha, max_iter=10000)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_fitted = True
        self.coefficients = self.model.coef_
        self.intercept = self.model.intercept_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(X)


class HuberModel(RegressionModel):
    """Робастная регрессия Huber (устойчива к выбросам)."""
    
    def __init__(self, epsilon: float = 1.35, alpha: float = 0.0001):
        super().__init__("Huber")
        self.epsilon = epsilon
        self.alpha = alpha
        self.model = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha, max_iter=1000)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_fitted = True
        self.coefficients = self.model.coef_
        self.intercept = self.model.intercept_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(X)


class QuantileModel(RegressionModel):
    """Квантильная регрессия (для оценки интервалов)."""
    
    def __init__(self, quantile: float = 0.5):
        super().__init__(f"Quantile({quantile})")
        self.quantile = quantile
        # solver='highs' требует scipy >= 1.6, fallback на 'interior-point'
        try:
            self.model = QuantileRegressor(quantile=self.quantile, alpha=0.0, solver='highs')
        except ValueError:
            self.model = QuantileRegressor(quantile=self.quantile, alpha=0.0, solver='interior-point')

    def fit(self, X: np.ndarray, y: np.ndarray):
        try:
            self.model.fit(X, y)
            self.is_fitted = True
            self.coefficients = self.model.coef_
            self.intercept = self.model.intercept_
        except Exception as e:
            logger.error(f"Quantile regression failed: {e}")
            raise
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(X)


class GAMModel(RegressionModel):
    """Обобщенная аддитивная модель (GAM) с сплайнами."""
    
    def __init__(self, spline_terms: int = 10):
        super().__init__("GAM")
        self.spline_terms = spline_terms
        self.model = None
        if not GAM_AVAILABLE:
            logger.warning("pygam is not installed. GAM model will be unavailable.")

    def fit(self, X: np.ndarray, y: np.ndarray):
        if not GAM_AVAILABLE:
            raise ImportError("pygam library is required for GAM model.")
        
        # GAM в pygam работает только с 2D массивами, строим аддитивно по колонкам
        # Для простоты предполагаем, что X имеет несколько признаков, строим сплайн для каждого
        n_features = X.shape[1]
        terms = []
        for i in range(n_features):
            terms.append(s(i, n_splines=self.spline_terms))
        
        self.model = LinearGAM(terms)
        self.model.fit(X, y)
        self.is_fitted = True
        # Коэффициенты в GAM не линейны в обычном смысле, но можно получить влияние
        self.coefficients = None 
        self.intercept = self.model.intercept_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(X)


class RegressionEnsemble:
    """Управляющий класс для запуска набора моделей."""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.models: Dict[str, RegressionModel] = {}
        self.results: Dict[str, Dict] = {}
        self._init_models()

    def _init_models(self):
        enabled = self.config.get('enabled', ['OLS', 'Ridge', 'Huber'])
        
        if 'OLS' in enabled:
            self.models['OLS'] = OLSModel()
        if 'Ridge' in enabled:
            self.models['Ridge'] = RidgeModel(alpha=self.config.get('alpha', 1.0))
        if 'Lasso' in enabled:
            self.models['Lasso'] = LassoModel(alpha=self.config.get('alpha', 0.1))
        if 'Huber' in enabled:
            self.models['Huber'] = HuberModel()
        if 'Quantile' in enabled:
            self.models['Quantile_Low'] = QuantileModel(quantile=0.1)
            self.models['Quantile_Med'] = QuantileModel(quantile=0.5)
            self.models['Quantile_High'] = QuantileModel(quantile=0.9)
        if 'GAM' in enabled and GAM_AVAILABLE:
            self.models['GAM'] = GAMModel()

    def run(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Запуск всех активных моделей и сбор результатов."""
        results = {}
        
        for name, model in self.models.items():
            try:
                logger.info(f"Training model: {name}")
                model.fit(X, y)
                y_pred = model.predict(X)
                metrics = model.calculate_metrics(y, y_pred)
                
                results[name] = {
                    'metrics': metrics,
                    'coefficients': model.coefficients.tolist() if model.coefficients is not None else None,
                    'intercept': float(model.intercept) if model.intercept is not None else None,
                    'predictions': y_pred.tolist()
                }
                
                if hasattr(model, 'p_values') and model.p_values is not None:
                    results[name]['p_values'] = model.p_values.tolist()
                    
                logger.info(f"Model {name} completed. R²: {metrics['R2']:.3f}")
                
            except Exception as e:
                logger.error(f"Error training model {name}: {e}")
                results[name] = {'error': str(e)}
        
        self.results = results
        return results

    def get_best_model(self, metric: str = 'R2') -> Optional[str]:
        """Возвращает имя лучшей модели по указанной метрике."""
        best_name = None
        best_val = -np.inf if metric == 'R2' else np.inf
        
        for name, res in self.results.items():
            if 'error' in res:
                continue
            val = res['metrics'].get(metric, -np.inf if metric == 'R2' else np.inf)
            
            if metric == 'R2':
                if val > best_val:
                    best_val = val
                    best_name = name
            else: # MAE, RMSE, MAPE (чем меньше, тем лучше)
                if val < best_val:
                    best_val = val
                    best_name = name
                    
        return best_name


if __name__ == "__main__":
    # Тестирование на синтетических данных
    print("=== Тестирование модуля регрессии ===")
    
    # Генерация данных: Q = 0.5 + 0.05 * T_out + шум
    np.random.seed(42)
    n = 100
    T_out = np.random.uniform(-20, 10, n).reshape(-1, 1)
    noise = np.random.normal(0, 0.5, n)
    Q = 0.5 + 0.05 * T_out.flatten() + noise
    
    # Добавим выбросы для теста Huber
    Q[90:95] += 5.0 
    
    X = T_out
    y = Q
    
    config = {
        'enabled': ['OLS', 'Ridge', 'Huber', 'Quantile'],
        'alpha': 0.5
    }
    
    ensemble = RegressionEnsemble(config)
    results = ensemble.run(X, y, feature_names=['T_out'])
    
    print("\nРезультаты:")
    for name, data in results.items():
        if 'error' not in data:
            print(f"{name}: R²={data['metrics']['R2']:.4f}, MAE={data['metrics']['MAE']:.4f}")
            if data['coefficients']:
                print(f"  Coef: {data['coefficients']}")
    
    best = ensemble.get_best_model('R2')
    print(f"\nЛучшая модель по R²: {best}")