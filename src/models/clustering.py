"""
Модуль кластеризации многоквартирных домов.
Реализует методы: K-Means++, Hierarchical (Ward), GMM, DBSCAN.
Включает метрики качества и определение оптимального числа кластеров.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.exceptions import ConvergenceWarning
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# Игнорируем предупреждения о конвергенции
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class BuildingClusterer:
    """
    Класс для сегментации зданий по признакам энергопотребления.
    
    Атрибуты:
        config (dict): Конфигурация методов кластеризации.
        scaler (StandardScaler): Объект для нормализации данных.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            'max_clusters': 6,
            'min_samples': 5,
            'random_state': 42
        }
        self.scaler = StandardScaler()
        self.last_labels_ = None

    def _prepare_data(self, df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """
        Подготовка данных: удаление пропусков и масштабирование.
        
        Args:
            df: Исходный DataFrame.
            feature_cols: Список колонок для кластеризации.
            
        Returns:
            Масштабированный numpy массив.
        """
        data = df[feature_cols].copy()
        data = data.dropna()
        
        if data.empty:
            raise ValueError("Нет данных для кластеризации после удаления пропусков.")
            
        scaled_data = self.scaler.fit_transform(data)
        return scaled_data

    def kmeans(self, data: np.ndarray, n_clusters: int = 3) -> np.ndarray:
        """
        Кластеризация методом K-Means++.
        
        Args:
            data: Масштабированные данные.
            n_clusters: Количество кластеров.
            
        Returns:
            Массив меток кластеров.
        """
        model = KMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=10,
            random_state=self.config.get('random_state', 42),
            max_iter=300
        )
        labels = model.fit_predict(data)
        self.last_labels_ = labels
        return labels

    def hierarchical(self, data: np.ndarray, n_clusters: int = 3) -> np.ndarray:
        """
        Иерархическая кластеризация (Ward linkage).
        
        Args:
            data: Масштабированные данные.
            n_clusters: Количество кластеров.
            
        Returns:
            Массив меток кластеров.
        """
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage='ward'
        )
        labels = model.fit_predict(data)
        self.last_labels_ = labels
        return labels

    def gmm(self, data: np.ndarray, n_clusters: int = 3) -> np.ndarray:
        """
        Кластеризация через Gaussian Mixture Models.
        
        Args:
            data: Масштабированные данные.
            n_clusters: Количество компонент.
            
        Returns:
            Массив меток кластеров.
        """
        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type='full',
            random_state=self.config.get('random_state', 42),
            n_init=5
        )
        labels = model.fit_predict(data)
        self.last_labels_ = labels
        return labels

    def dbscan(self, data: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> np.ndarray:
        """
        Кластеризация методом DBSCAN (плотностная).
        
        Args:
            data: Масштабированные данные.
            eps: Радиус окрестности.
            min_samples: Минимальное число точек для кластера.
            
        Returns:
            Массив меток кластеров (-1 для шума).
        """
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )
        labels = model.fit_predict(data)
        self.last_labels_ = labels
        return labels

    def calculate_metrics(self, data: np.ndarray, labels: np.ndarray, method: str = '') -> Dict:
        """
        Расчет метрик качества кластеризации.
        
        Args:
            data: Масштабированные данные.
            labels: Метки кластеров.
            method: Название метода (для логов).
            
        Returns:
            Словарь с метриками.
        """
        # Убираем шум (-1) для метрик, если они не поддерживают его
        mask = labels != -1
        data_clean = data[mask]
        labels_clean = labels[mask]
        
        if len(np.unique(labels_clean)) < 2:
            return {
                'silhouette': 0.0,
                'davies_bouldin': 999.0,
                'calinski_harabasz': 0.0,
                'n_clusters': len(np.unique(labels)),
                'noise_count': int(np.sum(labels == -1))
            }
            
        sil = silhouette_score(data_clean, labels_clean)
        db = davies_bouldin_score(data_clean, labels_clean)
        ch = calinski_harabasz_score(data_clean, labels_clean)
        
        return {
            'silhouette': sil,
            'davies_bouldin': db,
            'calinski_harabasz': ch,
            'n_clusters': len(np.unique(labels)),
            'noise_count': int(np.sum(labels == -1))
        }

    def find_optimal_k(self, df: pd.DataFrame, feature_cols: List[str], method: str = 'kmeans') -> Dict:
        """
        Поиск оптимального числа кластеров методом локтя или силуэта.
        
        Args:
            df: Исходный DataFrame.
            feature_cols: Признаки.
            method: Метод кластеризации ('kmeans', 'gmm').
            
        Returns:
            Словарь с лучшим K и метриками.
        """
        data = self._prepare_data(df, feature_cols)
        max_k = min(self.config.get('max_clusters', 6), len(data) // 2)
        if max_k < 2:
            return {'best_k': 1, 'scores': []}
            
        scores = []
        for k in range(2, max_k + 1):
            if method == 'kmeans':
                labels = self.kmeans(data, k)
            elif method == 'gmm':
                labels = self.gmm(data, k)
            else:
                continue
                
            metrics = self.calculate_metrics(data, labels)
            scores.append({
                'k': k,
                'silhouette': metrics['silhouette']
            })
            
        best = max(scores, key=lambda x: x['silhouette'])
        return {
            'best_k': best['k'],
            'scores': scores
        }

    def cluster_buildings(self, df: pd.DataFrame, feature_cols: List[str], 
                          method: str = 'kmeans', n_clusters: int = 3, **kwargs) -> pd.DataFrame:
        """
        Основной метод кластеризации зданий.
        
        Args:
            df: Исходный DataFrame с данными зданий.
            feature_cols: Список колонок-признаков.
            method: Тип алгоритма ('kmeans', 'hierarchical', 'gmm', 'dbscan').
            n_clusters: Желаемое число кластеров (игнорируется для DBSCAN).
            **kwargs: Дополнительные параметры для алгоритмов (eps, min_samples и т.д.).
            
        Returns:
            DataFrame с добавленной колонкой 'cluster'.
        """
        result_df = df.copy()
        
        # Проверка на достаточность данных
        valid_data = result_df[feature_cols].dropna()
        if len(valid_data) < 2:
            result_df['cluster'] = -1
            return result_df
            
        try:
            data_scaled = self._prepare_data(result_df, feature_cols)
        except ValueError as e:
            print(f"Предупреждение: {e}")
            result_df['cluster'] = -1
            return result_df

        labels = None
        
        if method == 'kmeans':
            labels = self.kmeans(data_scaled, n_clusters)
        elif method == 'hierarchical':
            labels = self.hierarchical(data_scaled, n_clusters)
        elif method == 'gmm':
            labels = self.gmm(data_scaled, n_clusters)
        elif method == 'dbscan':
            eps = kwargs.get('eps', 0.5)
            min_samples = kwargs.get('min_samples', self.config.get('min_samples', 5))
            labels = self.dbscan(data_scaled, eps=eps, min_samples=min_samples)
        else:
            raise ValueError(f"Неизвестный метод кластеризации: {method}")

        # Маппинг меток обратно в исходный индекс
        # Так как _prepare_data удалял NaN, нужно быть осторожным.
        # Но в данном случае мы масштабируем результат dropna(), поэтому индексы совпадают с valid_data
        # Создаем серию с метками для валидных строк
        cluster_series = pd.Series(labels, index=valid_data.index, name='cluster')
        
        # Объединяем с оригинальным фреймом
        result_df = result_df.join(cluster_series, how='left')
        result_df['cluster'] = result_df['cluster'].fillna(-1).astype(int)
        
        return result_df


if __name__ == "__main__":
    print("Запуск тестов модуля clustering.py...")
    
    # Генерация синтетических данных для 3 групп домов
    np.random.seed(42)
    n_buildings = 60
    
    # Группа 1: Энергоэффективные (низкое Q)
    q1 = np.random.normal(1.2, 0.1, 20)
    t1 = np.random.normal(-5, 2, 20)
    
    # Группа 2: Норма
    q2 = np.random.normal(1.8, 0.15, 25)
    t2 = np.random.normal(-5, 2, 25)
    
    # Группа 3: Высокое потребление (проблемные)
    q3 = np.random.normal(2.5, 0.2, 15)
    t3 = np.random.normal(-5, 2, 15)
    
    df_test = pd.DataFrame({
        'building_id': range(1, n_buildings + 1),
        'Q_avg': np.concatenate([q1, q2, q3]),
        'T_avg': np.concatenate([t1, t2, t3]),
        'Variance': np.random.uniform(0.05, 0.3, n_buildings)
    })
    
    clusterer = BuildingClusterer()
    
    # Тест 1: K-Means
    print("\n--- Тест K-Means ---")
    opt_k = clusterer.find_optimal_k(df_test, ['Q_avg', 'T_avg'], method='kmeans')
    print(f"Оптимальное K (по силуэту): {opt_k['best_k']}")
    
    result_kmeans = clusterer.cluster_buildings(df_test, ['Q_avg', 'T_avg'], method='kmeans', n_clusters=opt_k['best_k'])
    counts = result_kmeans['cluster'].value_counts().sort_index()
    print(f"Распределение: \n{counts}")
    
    # Тест 2: DBSCAN (с передачей eps через kwargs)
    print("\n--- Тест DBSCAN ---")
    try:
        result_dbscan = clusterer.cluster_buildings(
            df_test, 
            ['Q_avg', 'T_avg'], 
            method='dbscan', 
            eps=0.8,       # Передача специфичного параметра
            min_samples=3  # Передача специфичного параметра
        )
        counts_db = result_dbscan['cluster'].value_counts().sort_index()
        print(f"Распределение DBSCAN: \n{counts_db}")
        noise_count = (result_dbscan['cluster'] == -1).sum()
        print(f"Шумовых точек: {noise_count}")
    except Exception as e:
        print(f"Ошибка DBSCAN: {e}")

    # Тест 3: GMM
    print("\n--- Тест GMM ---")
    result_gmm = clusterer.cluster_buildings(df_test, ['Q_avg', 'T_avg'], method='gmm', n_clusters=3)
    print(f"Распределение GMM:\n{result_gmm['cluster'].value_counts().sort_index()}")
    
    print("\nТест кластеризации завершен успешно.")