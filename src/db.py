"""
Модуль работы с базой данных SQLite.
Схемы, коннектор, миграции и методы сохранения/чтения данных.
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey
from sqlalchemy.orm import sessionmaker, declarative_base, relationship
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)

Base = declarative_base()

class BuildingMetadata(Base):
    """Таблица с метаданными зданий."""
    __tablename__ = 'building_metadata'
    
    id = Column(Integer, primary_key=True)
    building_id = Column(String(100), unique=True, nullable=False, index=True)
    address = Column(String(255))
    area = Column(Float)
    region = Column(String(100))
    created_at = Column(DateTime, default=datetime.now)
    
    raw_data = relationship("RawData", back_populates="building", cascade="all, delete-orphan")
    cleaned_data = relationship("CleanedData", back_populates="building", cascade="all, delete-orphan")

class RawData(Base):
    """Сырые данные из отчетов тепловычислителей."""
    __tablename__ = 'raw_data'
    
    id = Column(Integer, primary_key=True)
    building_id = Column(String(100), ForeignKey('building_metadata.building_id'), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    t1 = Column(Float)
    t2 = Column(Float)
    p1 = Column(Float)
    p2 = Column(Float)
    v1 = Column(Float)
    v2 = Column(Float)
    m1 = Column(Float)
    m2 = Column(Float)
    q = Column(Float)
    
    ns_code = Column(String(100))
    ns_duration = Column(Integer)
    
    source_row = Column(Integer)
    is_aggregated = Column(Boolean, default=False)
    
    building = relationship("BuildingMetadata", back_populates="raw_data")

class CleanedData(Base):
    """Очищенные и предобработанные данные."""
    __tablename__ = 'cleaned_data'
    
    id = Column(Integer, primary_key=True)
    building_id = Column(String(100), ForeignKey('building_metadata.building_id'), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    q = Column(Float)
    t_out = Column(Float)
    t1 = Column(Float)
    t2 = Column(Float)
    gsop = Column(Float)
    q_norm = Column(Float)
    q_lag_1 = Column(Float)
    t_out_lag_1 = Column(Float)
    is_interpolated = Column(Boolean, default=False)
    anomaly_score = Column(Float)
    
    building = relationship("BuildingMetadata", back_populates="cleaned_data")

class ModelResults(Base):
    """Результаты работы моделей."""
    __tablename__ = 'model_results'
    
    id = Column(Integer, primary_key=True)
    building_id = Column(String(100), nullable=False, index=True)
    model_type = Column(String(50))
    model_name = Column(String(50))
    metrics_json = Column(Text)
    coefficients_json = Column(Text)
    predictions = Column(Text)
    created_at = Column(DateTime, default=datetime.now)

class BuildingStatus(Base):
    """Статус энергоэффективности здания."""
    __tablename__ = 'building_status'
    
    id = Column(Integer, primary_key=True)
    building_id = Column(String(100), unique=True, nullable=False, index=True)
    status = Column(String(50))
    specific_consumption = Column(Float)
    deviation_percent = Column(Float)
    diagnostic_code = Column(String(50))
    last_updated = Column(DateTime, default=datetime.now, onupdate=datetime.now)


class DatabaseManager:
    """Управление подключением и операциями с БД."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        dir_name = os.path.dirname(db_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=False
        )
        
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine)
        logger.info(f"База данных инициализирована: {db_path}")

    def get_session(self):
        return self.SessionLocal()

    def save_raw_data(self, df: pd.DataFrame, building_id: str):
        """Сохранение сырых данных с строгой валидацией схемы."""
        if df.empty:
            logger.warning("Пустой DataFrame для сохранения в raw_data")
            return
            
        session = self.get_session()
        try:
            # 1. Метаданные здания
            meta = session.query(BuildingMetadata).filter_by(building_id=building_id).first()
            if not meta:
                meta = BuildingMetadata(building_id=building_id)
                session.add(meta)
                session.commit()
            
            # 2. Очистка старых данных
            session.query(RawData).filter_by(building_id=building_id).delete()
            session.commit()
            
            # 3. Подготовка DataFrame
            df_copy = df.copy()
            
            # Сброс индекса, чтобы он не стал колонкой
            df_copy = df_copy.reset_index(drop=True)
            
            # Добавляем building_id
            df_copy['building_id'] = building_id
            
            # Полный список колонок согласно ORM модели
            target_columns = [
                'building_id', 'timestamp', 't1', 't2', 'p1', 'p2', 
                'v1', 'v2', 'm1', 'm2', 'q', 'ns_code', 'ns_duration', 
                'source_row', 'is_aggregated'
            ]
            
            # 1. Удаляем лишние колонки, которых нет в модели
            extra_cols = [c for c in df_copy.columns if c not in target_columns]
            if extra_cols:
                df_copy.drop(columns=extra_cols, inplace=True)
                logger.debug(f"Удалены лишние колонки: {extra_cols}")
            
            # 2. Добавляем отсутствующие колонки со значением None
            missing_cols = [c for c in target_columns if c not in df_copy.columns]
            for col in missing_cols:
                df_copy[col] = None
            
            # 3. Критически важно: убираем дубликаты имен колонок, если они возникли
            if len(df_copy.columns) != len(set(df_copy.columns)):
                logger.warning("Обнаружены дубликаты имен колонок. Выполняется дедупликация.")
                df_copy = df_copy.loc[:, ~df_copy.columns.duplicated()]
                
            # 4. Приводим порядок колонок к эталонному
            df_final = df_copy[target_columns]
            
            # Проверка типов для критичных полей (опционально, но полезно)
            if 'timestamp' in df_final.columns:
                df_final['timestamp'] = pd.to_datetime(df_final['timestamp'], errors='coerce')
            
            # 5. Запись в БД
            # Используем if_exists='append', таблица уже создана через create_all
            df_final.to_sql(
                'raw_data', 
                con=self.engine, 
                if_exists='append', 
                index=False, 
                method='multi',
                # Явно указываем типы для сложных полей, чтобы избежать авто-вывода
                dtype={
                    'timestamp': DateTime,
                    'building_id': String(100),
                    'ns_code': String(100),
                    'is_aggregated': Boolean
                }
            )
            
            logger.info(f"Сохранено {len(df_final)} записей в raw_data для {building_id}")
            
        except Exception as e:
            session.rollback()
            logger.error(f"Ошибка сохранения сырых данных: {e}")
            raise
        finally:
            session.close()

    def save_cleaned_data(self, df: pd.DataFrame, building_id: str):
        """Сохранение очищенных данных."""
        if df.empty:
            return
            
        session = self.get_session()
        try:
            session.query(CleanedData).filter_by(building_id=building_id).delete()
            session.commit()
            
            df_copy = df.copy().reset_index(drop=True)
            df_copy['building_id'] = building_id
            
            target_columns = [
                'building_id', 'timestamp', 'q', 't_out', 't1', 't2', 
                'gsop', 'q_norm', 'q_lag_1', 't_out_lag_1', 'is_interpolated'
            ]
            
            # Удаление лишних и добавление недостающих
            extra_cols = [c for c in df_copy.columns if c not in target_columns]
            if extra_cols:
                df_copy.drop(columns=extra_cols, inplace=True)
                
            missing_cols = [c for c in target_columns if c not in df_copy.columns]
            for col in missing_cols:
                df_copy[col] = None
                
            # Дедупликация на всякий случай
            if len(df_copy.columns) != len(set(df_copy.columns)):
                df_copy = df_copy.loc[:, ~df_copy.columns.duplicated()]
                
            df_final = df_copy[target_columns]
            
            df_final.to_sql(
                'cleaned_data', 
                con=self.engine, 
                if_exists='append', 
                index=False, 
                method='multi'
            )
            logger.info(f"Сохранено {len(df_final)} записей в cleaned_data")
            
        except Exception as e:
            session.rollback()
            logger.error(f"Ошибка сохранения очищенных данных: {e}")
            raise
        finally:
            session.close()

    def save_anomalies(self, df: pd.DataFrame, building_id: str):
        logger.info(f"Флаги аномалий рассчитаны для {building_id} (в БД не сохраняются)")

    def update_building_status(self, building_id: str, status_data: Dict[str, Any]):
        session = self.get_session()
        try:
            record = session.query(BuildingStatus).filter_by(building_id=building_id).first()
            if not record:
                record = BuildingStatus(building_id=building_id)
                session.add(record)
            
            record.status = status_data.get('status', 'Unknown')
            record.specific_consumption = status_data.get('specific_consumption', 0.0)
            record.deviation_percent = status_data.get('deviation_percent', 0.0)
            record.diagnostic_code = status_data.get('diagnostic_code', 'NONE')
            record.last_updated = datetime.now()
            
            session.commit()
            logger.info(f"Статус здания {building_id} обновлен: {record.status}")
            
        except Exception as e:
            session.rollback()
            logger.error(f"Ошибка обновления статуса: {e}")
            raise
        finally:
            session.close()

    def get_cleaned_data(self, building_id: str) -> Optional[pd.DataFrame]:
        query = f"SELECT * FROM cleaned_data WHERE building_id = '{building_id}' ORDER BY timestamp"
        try:
            df = pd.read_sql(query, self.engine)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            logger.error(f"Ошибка чтения cleaned_data: {e}")
            return None

    def get_raw_data(self, building_id: str) -> Optional[pd.DataFrame]:
        query = f"SELECT * FROM raw_data WHERE building_id = '{building_id}' ORDER BY timestamp"
        try:
            df = pd.read_sql(query, self.engine)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            logger.error(f"Ошибка чтения raw_data: {e}")
            return None