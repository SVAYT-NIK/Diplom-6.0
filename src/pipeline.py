"""
Главный конвейер анализа (Pipeline).
Координирует работу парсера, предобработчика, моделей и БД.
"""

import logging
import os
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

from src.parser import DataParser
from src.preprocess import DataPreprocessor
from src.db import DatabaseManager

# Проверка наличия модуля моделей
try:
    from src.models.regression import RegressionEnsemble
    HAS_MODELS = True
except ImportError:
    HAS_MODELS = False
    logging.warning("Модуль регрессии не найден. Анализ будет выполнен без ML-моделей.")

logger = logging.getLogger("HeatAnalyticsPipeline")

class HeatAnalyticsPipeline:
    """Основной класс конвейера анализа."""
    
    def __init__(self, config: Dict[str, Any], db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        
        # ИСПРАВЛЕНИЕ: Передаем ВЕСЬ конфиг в DataParser.
        # Внутри DataParser мы берем нужные ключи (temp_min и т.д.) из переданного словаря.
        # Если ключей нет, там стоят значения по умолчанию.
        self.parser = DataParser(config)
        
        self.preprocessor = DataPreprocessor(config)
        
        if HAS_MODELS:
            regression_cfg = config.get('models', {}).get('regression', {})
            self.regression_engine = RegressionEnsemble(regression_cfg)
        else:
            self.regression_engine = None
        
        logger.info(f"Конвейер инициализирован. Конфиг: {config.get('app', {}).get('name', 'Unknown')}")

    def run_analysis(self, building_id: str, file_path: str) -> Dict[str, Any]:
        results = {
            'status': 'success',
            'building_id': building_id,
            'file_path': file_path,
            'metrics': {},
            'errors': [],
            'warnings': []
        }
        
        logger.info(f"Начало анализа для дома {building_id}, файл: {file_path}")
        
        raw_df = None
        clean_df = None
        
        try:
            # --- ЭТАП 1: Парсинг и валидация ---
            logger.info("Этап 1: Парсинг и валидация данных")
            raw_df, errors = self.parser.process_file(file_path)
            
            if raw_df is None or raw_df.empty:
                raise ValueError("Пустой DataFrame после парсинга")
            
            if errors:
                results['warnings'].extend(errors)
                logger.warning(f"Ошибки парсинга: {len(errors)}")
            
            self.db_manager.save_raw_data(raw_df, building_id)
            logger.info(f"Сырые данные сохранены: {len(raw_df)} записей")
            
            # --- ЭТАП 2: Предобработка ---
            logger.info("Этап 2: Предобработка (синхронизация, ГСОП, лаги)")
            try:
                clean_df = self.preprocessor.full_pipeline(raw_df)
            except Exception as prep_err:
                logger.error(f"Ошибка предобработки: {prep_err}")
                logger.warning("Откат к базовой обработке сырых данных...")
                clean_df = raw_df.copy()
                if 'timestamp' in clean_df.columns:
                    clean_df.set_index('timestamp', inplace=True)
                    clean_df.reset_index(inplace=True)
                for col in ['gsop', 'q_lag_1', 't_out_lag_1']:
                    if col not in clean_df.columns:
                        clean_df[col] = np.nan
            
            if clean_df is not None and not clean_df.empty:
                self.db_manager.save_cleaned_data(clean_df, building_id)
                logger.info(f"Очищенные данные сохранены: {len(clean_df)} записей")
            else:
                raise ValueError("Нет данных после предобработки")
            
            # --- ЭТАП 3: Регрессионный анализ ---
            logger.info("Этап 3: Обучение регрессионных моделей")
            
            if not HAS_MODELS or self.regression_engine is None:
                logger.warning("ML модели недоступны. Пропускаем этап регрессии.")
                results['warnings'].append("ML модели недоступны.")
            else:
                model_cols = ['q', 't1', 't2']
                extra_cols = [c for c in clean_df.columns if 'lag' in c or 'gsop' in c]
                model_cols.extend(extra_cols)
                
                existing_cols = [c for c in model_cols if c in clean_df.columns]
                df_model = clean_df.dropna(subset=existing_cols).copy()
                
                if len(df_model) < 10:
                    logger.warning("Недостаточно данных для обучения моделей (<10 записей).")
                    results['warnings'].append("Недостаточно данных для анализа (<10 строк).")
                else:
                    y = df_model['q'].values
                    exclude = ['q', 'timestamp', 'building_id', 'is_aggregated', 'is_interpolated', 
                               'ns_code', 'ns_duration', 'source_row', 'id', 'q_norm']
                    X_cols = [c for c in df_model.columns if c not in exclude]
                    
                    if not X_cols:
                        X_cols = [c for c in ['t1', 't2'] if c in df_model.columns]
                    
                    X = df_model[X_cols].values
                    
                    regression_results = self.regression_engine.run(X, y, feature_names=X_cols)
                    
                    best_model = self.regression_engine.get_best_model(metric='R2')
                    if best_model:
                        best_r2 = regression_results[best_model]['metrics']['R2']
                        results['metrics']['best_regression_r2'] = best_r2
                        results['metrics']['best_model_name'] = best_model
                        logger.info(f"Лучшая модель: {best_model}, R²={best_r2:.3f}")

            # --- ЭТАП 4: Оценка энергоэффективности ---
            avg_q = clean_df['q'].mean() if 'q' in clean_df.columns else 0.0
            results['metrics']['avg_heat_consumption'] = avg_q
            results['metrics']['anomalies_count'] = 0
            
            if avg_q > 10.0:
                status = "Критический"
            elif avg_q > 5.0:
                status = "Нормативный"
            else:
                status = "Эффективный"
                
            results['efficiency'] = {
                'status': status,
                'specific_consumption': avg_q,
                'details': results['warnings']
            }
            
            self.db_manager.update_building_status(building_id, {
                'status': status,
                'specific_consumption': avg_q,
                'deviation_percent': 0.0,
                'diagnostic_code': 'OK'
            })
            
        except Exception as e:
            logger.error(f"Критическая ошибка в конвейере: {e}", exc_info=True)
            results['status'] = 'failed'
            results['errors'].append(str(e))
            
        return results

def run_analysis(building_id: str, file_path: str, config: Dict[str, Any] = None, db_path: str = None) -> Dict[str, Any]:
    if config is None:
        import yaml
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(root_dir, 'config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            
    if db_path is None:
        db_path = config.get('app', {}).get('db_path', 'data/heat_analytics.db')
        if not os.path.isabs(db_path):
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            db_path = os.path.join(root_dir, db_path)
        
    db_manager = DatabaseManager(db_path)
    # Передаем config в конструктор пайплайна
    pipeline = HeatAnalyticsPipeline(config, db_manager)
    
    return pipeline.run_analysis(building_id, file_path)