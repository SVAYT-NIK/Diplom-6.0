"""
Модуль предобработки данных: синхронизация временных рядов, 
расчет ГСОП, создание лаговых признаков, интерполяция.
"""

import logging
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List
from datetime import timedelta

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Класс для предобработки данных перед моделированием."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.preprocessing_cfg = config.get('preprocessing', {})
        
        # Настройки
        self.interpolation_method = self.preprocessing_cfg.get('interpolation_method', 'time')
        self.max_gap_days = self.preprocessing_cfg.get('max_gap_days', 3)
        self.lag_features = self.preprocessing_cfg.get('lag_features', [1, 7])
        
        # Нормализация имени целевой колонки (приводим к нижнему регистру)
        target = self.preprocessing_cfg.get('target_col', 'q')
        self.target_col = target.lower() if isinstance(target, str) else 'q'
        
        # Базовая температура для ГСОП
        self.base_temp = 18.0 

    def sync_time_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Приведение индекса к типу DatetimeIndex и сортировка."""
        df_proc = df.copy()
        
        # Нормализация имен колонок (на случай если где-то проскочили заглавные)
        # Но лучше полагаться на парсер. Здесь только проверка.
        if 'timestamp' not in df_proc.columns:
            if 'date' in df_proc.columns:
                df_proc.rename(columns={'date': 'timestamp'}, inplace=True)
            elif 'Timestamp' in df_proc.columns:
                df_proc.rename(columns={'Timestamp': 'timestamp'}, inplace=True)
            else:
                raise ValueError("Колонка 'timestamp' отсутствует в данных.")
        
        # Установка индекса
        if not isinstance(df_proc.index, pd.DatetimeIndex):
            # Если колонка timestamp есть в колонках, делаем её индексом
            if 'timestamp' in df_proc.columns:
                df_proc.set_index('timestamp', inplace=True)
        else:
            # Если индекс уже datetime, убираем дублирующуюся колонку, если она есть
            if 'timestamp' in df_proc.columns:
                df_proc.drop(columns=['timestamp'], inplace=True)

        df_proc.sort_index(inplace=True)
        
        if df_proc.index.duplicated().any():
            logger.warning("Обнаружены дубликаты дат. Агрегация по первому значению.")
            df_proc = df_proc[~df_proc.index.duplicated(keep='first')]
            
        return df_proc

    def interpolate_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Интерполяция пропусков во временном ряду."""
        df_proc = df.copy()
        
        full_range = pd.date_range(start=df_proc.index.min(), end=df_proc.index.max(), freq='D')
        if len(full_range) > len(df_proc):
            logger.info(f"Обнаружены пропуски в датах. Расширение ряда.")
            df_proc = df_proc.reindex(full_range)
            df_proc.index.name = 'timestamp'
            df_proc['is_interpolated'] = df_proc[self.target_col].isna() if self.target_col in df_proc.columns else False
        else:
            df_proc['is_interpolated'] = False

        numeric_cols = df_proc.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col == 'is_interpolated':
                continue
            df_proc[col] = df_proc[col].interpolate(method=self.interpolation_method, limit=self.max_gap_days)
            
        return df_proc

    def calculate_gsop(self, df: pd.DataFrame, t_out_col: str = 't_out') -> pd.DataFrame:
        """Расчет градусо-суток отопления (ГСОП)."""
        df_proc = df.copy()
        
        if t_out_col not in df_proc.columns:
            df_proc['gsop'] = np.nan
            return df_proc

        delta_t = self.base_temp - df_proc[t_out_col]
        df_proc['gsop'] = delta_t.apply(lambda x: max(0, x))
        return df_proc

    def create_lag_features(self, df: pd.DataFrame, target: str = 'q') -> pd.DataFrame:
        """Создание лаговых признаков."""
        df_proc = df.copy()
        
        # Проверка существования целевой колонки
        if target not in df_proc.columns:
            logger.error(f"Целевая колонка '{target}' не найдена для создания лагов. Доступны: {list(df_proc.columns)}")
            # Пытаемся найти похожую
            possible_targets = [c for c in df_proc.columns if c.lower() == target.lower()]
            if possible_targets:
                logger.warning(f"Используем альтернативную колонку: {possible_targets[0]}")
                target = possible_targets[0]
            else:
                return df_proc # Не создаем лаги, если нет цели

        for lag in self.lag_features:
            col_name = f"{target}_lag_{lag}"
            df_proc[col_name] = df_proc[target].shift(lag)
            
            if 't_out' in df_proc.columns:
                df_proc[f"t_out_lag_{lag}"] = df_proc['t_out'].shift(lag)
                
        return df_proc

    def normalize_consumption(self, df: pd.DataFrame) -> pd.DataFrame:
        """Нормализация потребления."""
        df_proc = df.copy()
        if 'q' in df_proc.columns:
            df_proc['q_norm'] = df_proc['q'] 
        elif 'Q' in df_proc.columns:
            df_proc['q_norm'] = df_proc['Q']
        return df_proc

    def full_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Полный конвейер предобработки."""
        logger.info("Запуск конвейера предобработки...")
        
        try:
            df_proc = self.sync_time_index(df)
            df_proc = self.interpolate_gaps(df_proc)
            
            t_out_candidates = ['t_out', 't_street', 'to']
            t_out_col = next((c for c in t_out_candidates if c in df_proc.columns), None)
            
            if t_out_col:
                df_proc = self.calculate_gsop(df_proc, t_out_col=t_out_col)
            else:
                logger.info("Уличная температура не найдена. Пропускаем расчет ГСОП.")
                df_proc['gsop'] = np.nan
            
            # Передаем нормализованное имя целевой колонки
            df_proc = self.create_lag_features(df_proc, target=self.target_col)
            df_proc = self.normalize_consumption(df_proc)
            
            df_proc.reset_index(inplace=True)
            
            logger.info(f"Предобработка завершена. Строк: {len(df_proc)}")
            return df_proc
            
        except Exception as e:
            logger.error(f"Ошибка предобработки: {e}", exc_info=True)
            raise