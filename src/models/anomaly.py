"""
Модуль детекции аномалий в теплопотреблении.
Реализует статистические тесты (Греббса, Диксона), контрольные карты (EWMA),
алгоритмы ML (Isolation Forest, LOF) и байесовскую смену точек.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import warnings

# Игнорируем предупреждения о делении на ноль в статистике
warnings.filterwarnings("ignore", category=RuntimeWarning)


class AnomalyDetector:
    """
    Класс для обнаружения аномалий во временных рядах теплопотребления.
    
    Атрибуты:
        config (dict): Конфигурация методов детекции.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            'ewma_span': 24,
            'contamination': 0.05,
            'grubbs_alpha': 0.05,
            'dixon_alpha': 0.05
        }

    def ewma_control_chart(self, data: pd.Series, span: int = 24) -> pd.Series:
        """
        Контрольная карта экспоненциально взвешенного скользящего среднего (EWMA).
        
        Args:
            data: Временной ряд данных.
            span: Период полураспада для EWMA.
            
        Returns:
            Series с булевыми флагами аномалий (True = аномалия).
        """
        if len(data) < 2:
            return pd.Series([False] * len(data), index=data.index)
            
        ewma = data.ewm(span=span, adjust=False).mean()
        ewma_std = data.ewm(span=span, adjust=False).std()
        
        # Границы контроля (3 сигмы)
        upper_limit = ewma + 3 * ewma_std
        lower_limit = ewma - 3 * ewma_std
        
        anomalies = (data > upper_limit) | (data < lower_limit)
        return anomalies.fillna(False)

    def grubbs_test(self, data: pd.Series, alpha: float = 0.05) -> pd.Series:
        """
        Тест Греббса для обнаружения единичных выбросов.
        
        Args:
            data: Временной ряд данных.
            alpha: Уровень значимости.
            
        Returns:
            Series с булевыми флагами аномалий.
        """
        if len(data) < 3:
            return pd.Series([False] * len(data), index=data.index)
            
        mean = data.mean()
        std = data.std()
        if std == 0:
            return pd.Series([False] * len(data), index=data.index)
            
        z_scores = np.abs((data - mean) / std)
        
        # Критическое значение для теста Греббса
        n = len(data)
        t_crit = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        g_crit = ((n - 1) / np.sqrt(n)) * np.sqrt(t_crit**2 / (n - 2 + t_crit**2))
        
        anomalies = z_scores > g_crit
        return anomalies

    def dixon_q_test(self, data: pd.Series, alpha: float = 0.05) -> pd.Series:
        """
        Упрощенный тест Диксона для малых выборок (скользящее окно).
        Применяется локально, так как полный тест для всего ряда некорректен.
        
        Args:
            data: Временной ряд данных.
            alpha: Уровень значимости.
            
        Returns:
            Series с булевыми флагами аномалий.
        """
        anomalies = pd.Series([False] * len(data), index=data.index)
        window_size = 10
        
        if len(data) < window_size:
            return anomalies
            
        # Скользящее окно для проверки локальных выбросов
        for i in range(len(data) - window_size + 1):
            window = data.iloc[i:i+window_size]
            sorted_win = np.sort(window.values)
            range_val = sorted_win[-1] - sorted_win[0]
            
            if range_val == 0:
                continue
                
            q_calc_max = (sorted_win[-1] - sorted_win[-2]) / range_val
            q_calc_min = (sorted_win[1] - sorted_win[0]) / range_val
            
            # Критические значения Q для N=10 (приблизительно)
            q_crit = 0.412 
            
            if q_calc_max > q_crit:
                idx_max = window[window == sorted_win[-1]].index[0]
                anomalies.loc[idx_max] = True
            if q_calc_min > q_crit:
                idx_min = window[window == sorted_win[0]].index[0]
                anomalies.loc[idx_min] = True
                
        return anomalies

    def isolation_forest(self, data: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
        """
        Детекция аномалий через алгоритм Isolation Forest.
        
        Args:
            data: DataFrame с признаками.
            contamination: Ожидаемая доля аномалий.
            
        Returns:
            Series с булевыми флагами аномалий.
        """
        if data.empty or data.shape[0] < 10:
            return pd.Series([False] * len(data), index=data.index)
            
        # Обработка пропусков (исправлено для pandas 2.0+)
        data_filled = data.ffill().bfill().fillna(0)
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data_filled)
        
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        # predict возвращает 1 для нормы, -1 для аномалии
        preds = model.fit_predict(scaled_data)
        
        return pd.Series(preds == -1, index=data.index)

    def lof_detector(self, data: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
        """
        Детекция аномалий через Local Outlier Factor.
        
        Args:
            data: DataFrame с признаками.
            contamination: Ожидаемая доля аномалий.
            
        Returns:
            Series с булевыми флагами аномалий.
        """
        if data.empty or data.shape[0] < 20:
            return pd.Series([False] * len(data), index=data.index)
            
        data_filled = data.ffill().bfill().fillna(0)
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data_filled)
        
        # LOF требует novelty=False для обучения на данных
        model = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=False
        )
        preds = model.fit_predict(scaled_data)
        
        return pd.Series(preds == -1, index=data.index)

    def bayesian_change_point(self, data: pd.Series, threshold: float = 2.0) -> pd.Series:
        """
        Простая эвристика байесовской смены режима (CUSUM-like).
        Обнаруживает сдвиги среднего уровня.
        
        Args:
            data: Временной ряд.
            threshold: Порог срабатывания.
            
        Returns:
            Series с флагами точек смены режима.
        """
        if len(data) < 10:
            return pd.Series([False] * len(data), index=data.index)
            
        mean = data.mean()
        std = data.std()
        if std == 0:
            return pd.Series([False] * len(data), index=data.index)
            
        cusum = np.zeros(len(data))
        anomalies = np.zeros(len(data), dtype=bool)
        
        for i in range(1, len(data)):
            z = (data.iloc[i] - mean) / std
            cusum[i] = max(0, cusum[i-1] + z - 0.5)
            if cusum[i] > threshold:
                anomalies[i] = True
                cusum[i] = 0 # Сброс после детекции
                
        return pd.Series(anomalies, index=data.index)

    def detect_all(self, df: pd.DataFrame, target_col: str, feature_cols: List[str]) -> pd.DataFrame:
        """
        Запуск всех методов детекции и формирование сводной таблицы.
        
        Args:
            df: Исходный DataFrame.
            target_col: Имя колонки целевой переменной (Q).
            feature_cols: Список колонок для многомерных методов.
            
        Returns:
            DataFrame с исходными данными и колонками аномалий.
        """
        result_df = df.copy()
        data = df[target_col].dropna()
        
        if len(data) == 0:
            # Возвращаем пустые колонки если данных нет
            for col in ['anomaly_ewma', 'anomaly_grubbs', 'anomaly_dixon', 
                        'anomaly_iforest', 'anomaly_lof', 'anomaly_bayesian', 'anomaly_consensus']:
                result_df[col] = False
            return result_df

        # 1. Одномерные методы
        result_df['anomaly_ewma'] = False
        result_df.loc[data.index, 'anomaly_ewma'] = self.ewma_control_chart(
            data, span=self.config.get('ewma_span', 24)
        )
        
        result_df['anomaly_grubbs'] = False
        result_df.loc[data.index, 'anomaly_grubbs'] = self.grubbs_test(
            data, alpha=self.config.get('grubbs_alpha', 0.05)
        )
        
        result_df['anomaly_dixon'] = False
        result_df.loc[data.index, 'anomaly_dixon'] = self.dixon_q_test(
            data, alpha=self.config.get('dixon_alpha', 0.05)
        )
        
        result_df['anomaly_bayesian'] = False
        result_df.loc[data.index, 'anomaly_bayesian'] = self.bayesian_change_point(data)

        # 2. Многомерные методы (требуют наличия признаков)
        ml_data = df[feature_cols].copy()
        if not ml_data.empty and len(ml_data) > 20:
            result_df['anomaly_iforest'] = False
            result_df.loc[ml_data.index, 'anomaly_iforest'] = self.isolation_forest(
                ml_data, contamination=self.config.get('contamination', 0.05)
            )
            
            result_df['anomaly_lof'] = False
            result_df.loc[ml_data.index, 'anomaly_lof'] = self.lof_detector(
                ml_data, contamination=self.config.get('contamination', 0.05)
            )
        else:
            result_df['anomaly_iforest'] = False
            result_df['anomaly_lof'] = False

        # 3. Консенсус (аномалия, если найдена >= 2 методами)
        anomaly_cols = [c for c in result_df.columns if c.startswith('anomaly_') and c != 'anomaly_consensus']
        vote_sum = result_df[anomaly_cols].sum(axis=1)
        result_df['anomaly_consensus'] = vote_sum >= 2
        
        return result_df


if __name__ == "__main__":
    print("Запуск тестов модуля anomaly.py...")
    
    # Генерация тестовых данных
    np.random.seed(42)
    dates = pd.date_range(start="2023-01-01", periods=200, freq='h')
    base_signal = 1.5 + 0.5 * np.sin(np.linspace(0, 10, 200))
    noise = np.random.normal(0, 0.1, 200)
    q_values = base_signal + noise
    
    # Добавление явных выбросов
    q_values[50] = 5.0   # Резкий скачок
    q_values[100] = -1.0 # Отрицательное значение (физически невозможно)
    q_values[150:155] = 3.5 # Сдвиг режима
    
    df_test = pd.DataFrame({
        'timestamp': dates,
        'Q': q_values,
        'T_out': np.random.uniform(-10, 5, 200)
    })
    df_test.set_index('timestamp', inplace=True)
    
    detector = AnomalyDetector()
    results_df = detector.detect_all(df_test, target_col='Q', feature_cols=['Q', 'T_out'])
    
    print("\nСтатистика аномалий:")
    for col in results_df.columns:
        if col.startswith('anomaly_'):
            count = results_df[col].sum()
            print(f"{col}: {count} шт.")
            
    print("\nПримеры найденных аномалий (Consensus):")
    anomalies = results_df[results_df['anomaly_consensus']]
    print(anomalies[['Q', 'T_out']].head())
    
    print("\nТест завершен успешно.")