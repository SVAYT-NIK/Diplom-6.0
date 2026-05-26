"""
Модуль парсинга и первичной обработки данных тепловычислителей.
Поддержка форматов Excel, агрегация по суткам, валидация диапазонов.
"""

import os
import logging
from typing import Optional, Tuple, List, Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class DataParser:
    """Класс для парсинга отчетов тепловычислителей."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Инициализация парсера.
        :param config: Словарь конфигурации (секция data_validation).
        """
        self.config = config if config else {}
        self.temp_min = self.config.get('temp_min', 40.0)
        self.temp_max = self.config.get('temp_max', 120.0)
        self.heat_min = self.config.get('heat_min', 0.0)
        
        self.column_mapping = {
            'Дата': 'date', 'Date': 'date', 'ДАТА': 'date',
            'Время': 'time', 'Time': 'time', 'ВРЕМЯ': 'time',
            'T1': 't1', 'Т1': 't1', 't1': 't1', 'Подача T1': 't1',
            'T2': 't2', 'Т2': 't2', 't2': 't2', 'Обратка T2': 't2',
            'P1': 'p1', 'Р1': 'p1', 'p1': 'p1', 'Давление P1': 'p1',
            'P2': 'p2', 'Р2': 'p2', 'p2': 'p2', 'Давление P2': 'p2',
            'V1': 'v1', 'V1': 'v1', 'v1': 'v1', 'Объем V1': 'v1',
            'V2': 'v2', 'V2': 'v2', 'v2': 'v2', 'Объем V2': 'v2',
            'M1': 'm1', 'M1': 'm1', 'm1': 'm1', 'Масса M1': 'm1',
            'M2': 'm2', 'M2': 'm2', 'm2': 'm2', 'Масса M2': 'm2',
            'Q': 'q', 'q': 'q', 'Тепло Q': 'q', 'Q(Гкал)': 'q',
            'Состояние': 'ns_code', 'НС': 'ns_code', 'Статус': 'ns_code',
            'Время НС': 'ns_duration', 'Длит. НС': 'ns_duration'
        }

    def _safe_parse_datetime(self, date_val, time_val=None) -> Optional[pd.Timestamp]:
        """Безопасный парсинг даты и времени."""
        try:
            if isinstance(date_val, pd.Timestamp):
                ts = date_val
            elif isinstance(date_val, datetime):
                ts = pd.Timestamp(date_val)
            elif isinstance(date_val, str):
                date_val = date_val.strip()
                if not date_val:
                    return None
                for fmt in ['%d.%m.%Y', '%Y-%m-%d', '%d/%m/%Y', '%Y/%m/%d']:
                    try:
                        ts = pd.Timestamp(datetime.strptime(date_val, fmt))
                        break
                    except ValueError:
                        continue
                else:
                    try:
                        ts = pd.to_datetime(date_val, dayfirst=True)
                    except Exception:
                        return None
            elif isinstance(date_val, (int, float)):
                try:
                    base = pd.Timestamp('1899-12-30')
                    ts = base + timedelta(days=int(date_val))
                except Exception:
                    return None
            else:
                return None
            
            if time_val is not None:
                if isinstance(time_val, str):
                    time_val = time_val.strip()
                    if time_val:
                        try:
                            t_obj = datetime.strptime(time_val, '%H:%M:%S').time()
                        except ValueError:
                            try:
                                t_obj = datetime.strptime(time_val, '%H:%M').time()
                            except ValueError:
                                t_obj = None
                        if t_obj:
                            ts = ts.replace(hour=t_obj.hour, minute=t_obj.minute, second=t_obj.second)
                elif isinstance(time_val, datetime):
                    ts = ts.replace(hour=time_val.hour, minute=time_val.minute, second=time_val.second)
            
            return ts
            
        except Exception as e:
            logger.debug(f"Ошибка парсинга даты {date_val} {time_val}: {e}")
            return None

    def _convert_to_numeric(self, val):
        """Преобразование значения в число."""
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return val
        if isinstance(val, str):
            val = val.replace(',', '.').strip()
            val = ''.join(c for c in val if c.isdigit() or c == '.')
            try:
                return float(val)
            except ValueError:
                return np.nan
        return np.nan

    def process_file(self, file_path: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
        """Основной метод обработки файла."""
        errors = []
        logger.info(f"Начало обработки файла: {file_path}")
        
        if not os.path.exists(file_path):
            return None, ["Файл не найден"]

        try:
            df_raw = pd.read_excel(file_path, sheet_name=0, header=None)
            
            header_idx = -1
            for idx, row in df_raw.iterrows():
                row_str = ' '.join([str(x) for x in row.values if pd.notna(x)])
                if 'Дата' in row_str or 'Q' in row_str or 't1' in row_str.lower():
                    header_idx = idx
                    break
            
            if header_idx == -1:
                header_idx = 0
                logger.warning("Заголовок не найден явно, используется первая строка.")
            
            df = pd.read_excel(file_path, sheet_name=0, header=header_idx)
            logger.info(f"Загружено строк: {len(df)}")
            
            if df.empty:
                return None, ["Пустой файл"]

            rename_map = {}
            for col in df.columns:
                if col in self.column_mapping:
                    rename_map[col] = self.column_mapping[col]
                elif str(col).strip() in self.column_mapping:
                    rename_map[col] = self.column_mapping[str(col).strip()]
            
            df.rename(columns=rename_map, inplace=True)
            logger.info(f"Переименованы колонки: {rename_map}")

            required = ['date', 'q']
            missing = [c for c in required if c not in df.columns]
            if missing:
                return None, [f"Отсутствуют обязательные колонки: {missing}"]

            logger.info("Парсинг дат...")
            timestamps = []
            valid_indices = []
            
            for idx, row in df.iterrows():
                date_val = row.get('date')
                time_val = row.get('time') if 'time' in df.columns else None
                
                ts = self._safe_parse_datetime(date_val, time_val)
                timestamps.append(ts)
                if ts is not None:
                    valid_indices.append(idx)
            
            df['timestamp'] = timestamps
            
            invalid_count = len(df) - len(valid_indices)
            if invalid_count > 0:
                logger.info(f"Отфильтровано {invalid_count} строк с некорректной датой")
                df = df.loc[valid_indices].copy()
            
            if df.empty:
                return None, ["Нет валидных дат в файле"]

            numeric_cols = ['t1', 't2', 'p1', 'p2', 'v1', 'v2', 'm1', 'm2', 'q']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = df[col].apply(self._convert_to_numeric)

            df['source_row'] = range(len(df))

            if 't1' in df.columns:
                mask_t1 = (df['t1'] < self.temp_min) | (df['t1'] > self.temp_max)
                if mask_t1.any():
                    errors.append(f"T1 вне диапазона: найдено {mask_t1.sum()} записей")
            
            if 'q' in df.columns:
                mask_q = df['q'] < self.heat_min
                if mask_q.any():
                    errors.append(f"Q < 0: найдено {mask_q.sum()} записей")

            logger.info("Агрегация данных по суткам...")
            final_df = self.aggregate_to_daily(df)
            
            if final_df.empty:
                return None, ["Пустой DataFrame после агрегации"]

            logger.info(f"Обработка завершена успешно. Строк: {len(final_df)}")
            return final_df, errors

        except Exception as e:
            logger.error(f"Критическая ошибка обработки: {e}", exc_info=True)
            return None, [str(e)]

    def aggregate_to_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        """Агрегация почасовых данных до суточных."""
        if df.empty:
            return df

        df['date_only'] = df['timestamp'].dt.date
        
        agg_dict = {
            'q': 'sum',
            'timestamp': 'first'
        }
        
        mean_cols = ['t1', 't2', 'p1', 'p2', 'v1', 'v2', 'm1', 'm2']
        for col in mean_cols:
            if col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    agg_dict[col] = 'mean'
                else:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    agg_dict[col] = 'mean'
        
        first_cols = ['ns_code', 'ns_duration', 'source_row']
        for col in first_cols:
            if col in df.columns:
                agg_dict[col] = 'first'
        
        try:
            daily_df = df.groupby('date_only').agg(agg_dict).reset_index()
        except Exception as e:
            logger.error(f"Ошибка при группировке: {e}")
            safe_cols = [c for c in agg_dict.keys() if c in df.columns]
            safe_agg = {c: agg_dict[c] for c in safe_cols}
            daily_df = df.groupby('date_only').agg(safe_agg).reset_index()

        daily_df['timestamp'] = pd.to_datetime(daily_df['date_only'])
        daily_df.drop(columns=['date_only'], inplace=True)
        
        daily_df.sort_values('timestamp', inplace=True)
        daily_df.set_index('timestamp', inplace=True, drop=False)
        
        daily_df['is_aggregated'] = True
        
        return daily_df