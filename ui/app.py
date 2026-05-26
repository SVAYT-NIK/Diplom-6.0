"""
Основной файл приложения Streamlit.
Полная версия с генерацией PDF-отчетов, сохранением состояния, форматированием данных и подробным UI.
Исправлено: замена use_container_width на width='stretch', добавлено форматирование чисел.
"""

import streamlit as st
import pandas as pd
import os
import sys
import logging
import yaml
from datetime import datetime
import io

# --- Настройка путей ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from src.db import DatabaseManager
from src.pipeline import run_analysis

# Импорт генератора отчетов
try:
    from src.report_generator import ReportGenerator
    HAS_REPORT_GEN = True
except ImportError:
    HAS_REPORT_GEN = False
    logger.warning("Модуль report_generator не найден.")

# --- Конфигурация страницы ---
st.set_page_config(
    page_title="Heat Analytics MKD",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Загрузка конфигурации ---
@st.cache_resource
def load_config():
    try:
        config_path = os.path.join(parent_dir, 'config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception as e:
        st.error(f"Ошибка загрузки config.yaml: {e}")
        return {}

config = load_config()
db_path = config.get('app', {}).get('db_path', 'data/heat_analytics.db')

if not os.path.isabs(db_path):
    db_path = os.path.join(parent_dir, db_path)

# --- Инициализация БД и Генератора отчетов ---
@st.cache_resource
def get_db_manager():
    return DatabaseManager(db_path)

db_manager = get_db_manager()

# Инициализация генератора отчетов (если доступен)
report_gen = None
if HAS_REPORT_GEN:
    try:
        template_path = os.path.join(parent_dir, 'templates')
        os.makedirs(template_path, exist_ok=True)
        report_gen = ReportGenerator(template_dir=template_path)
    except Exception as e:
        logger.error(f"Ошибка инициализации ReportGenerator: {e}")
        HAS_REPORT_GEN = False

# --- Сайдбар ---
with st.sidebar:
    st.header("🏢 Heat Analytics MKD")
    st.markdown("---")
    
    st.subheader("Загрузка данных")
    uploaded_file = st.file_uploader(
        "Выберите Excel файл с отчетом",
        type=["xlsx"],
        help="Файл должен содержать колонки: Дата, Время, T1, T2, Q и др."
    )
    
    building_id = st.text_input(
        "ID Здания (например, MKD_01)",
        value="",
        placeholder="Введите ID или оставьте пустым"
    )
    
    analyze_btn = st.button("🚀 Запустить анализ", type="primary", disabled=not uploaded_file)
    
    st.markdown("---")
    st.subheader("Информация")
    st.write(f"Версия: {config.get('app', {}).get('version', '1.0.0')}")
    st.write(f"БД: {os.path.basename(db_path)}")
    
    # Кнопка сброса БД с очисткой состояния
    if st.button("🗑️ Сбросить базу данных"):
        if os.path.exists(db_path):
            os.remove(db_path)
            # Очистка session_state при сбросе
            if 'analysis_results' in st.session_state:
                del st.session_state.analysis_results
            if 'current_building_id' in st.session_state:
                del st.session_state.current_building_id
            st.success("База данных удалена. Страница будет перезагружена.")
            st.rerun()

# --- Основная область ---
st.title("📊 Анализ теплопотребления МКД")

# Инициализация session_state
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'current_building_id' not in st.session_state:
    st.session_state.current_building_id = None

# Логика запуска анализа
if analyze_btn and uploaded_file:
    save_dir = config.get('app', {}).get('raw_data_dir', 'data/raw')
    save_dir_abs = os.path.join(parent_dir, save_dir)
    os.makedirs(save_dir_abs, exist_ok=True)
    
    # Авто-определение ID
    if not building_id:
        file_name = uploaded_file.name
        parts = file_name.split('_')
        building_id = parts[0] if len(parts) > 1 else f"BLD_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    file_path = os.path.join(save_dir_abs, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.info(f"Файл сохранен: {file_path}. ID здания: **{building_id}**")
    
    with st.spinner("⏳ Выполняется анализ данных..."):
        try:
            results = run_analysis(building_id, file_path, config, db_path)
            
            # Сохранение в session_state для отображения после rerun
            st.session_state.analysis_results = results
            st.session_state.current_building_id = building_id
            
            if results['status'] == 'failed':
                st.error("❌ Анализ завершился с ошибкой:")
                for err in results.get('errors', []):
                    st.error(err)
            else:
                st.success("✅ Анализ успешно завершен!")
                # Перезагрузка для чистого отображения результатов
                st.rerun()
                
        except Exception as e:
            st.error(f"Критическая ошибка приложения: {e}")
            logger.exception(e)

# --- Отображение результатов (из session_state) ---
if st.session_state.analysis_results and st.session_state.analysis_results['status'] != 'failed':
    results = st.session_state.analysis_results
    building_id = st.session_state.current_building_id
    
    # Метрики
    col1, col2, col3 = st.columns(3)
    metrics = results.get('metrics', {})
    efficiency = results.get('efficiency', {})
    
    with col1:
        st.metric("Статус", efficiency.get('status', 'Unknown'))
    with col2:
        avg_q = metrics.get('avg_heat_consumption', 0)
        st.metric("Среднее Q (Гкал)", f"{avg_q:.3f}")
    with col3:
        r2 = metrics.get('best_regression_r2', None)
        if r2:
            st.metric("R² модели", f"{r2:.3f}")
        else:
            st.metric("R² модели", "Н/Д")
    
    # Предупреждения
    if results.get('warnings'):
        with st.expander("⚠️ Предупреждения при обработке"):
            for warn in results['warnings']:
                st.warning(warn)
    
    # Получение данных
    raw_df = db_manager.get_raw_data(building_id)
    
    # --- БЛОК ГЕНЕРАЦИИ ОТЧЕТА (PDF) ---
    st.markdown("---")
    if HAS_REPORT_GEN and report_gen:
        col_rep, col_space = st.columns([1, 4])
        with col_rep:
            if st.button("📄 Скачать отчет (PDF)", type="secondary"):
                if raw_df is not None and not raw_df.empty:
                    try:
                        report_data = {
                            'building_id': building_id,
                            'status': efficiency.get('status', 'Unknown'),
                            'avg_consumption': metrics.get('avg_heat_consumption', 0.0),
                            'max_consumption': float(raw_df['q'].max()) if 'q' in raw_df.columns else 0.0,
                            'min_consumption': float(raw_df['q'].min()) if 'q' in raw_df.columns else 0.0,
                            'raw_df': raw_df.reset_index(drop=True),
                            'warnings': results.get('warnings', []),
                            'generated_at': datetime.now().strftime("%d.%m.%Y %H:%M")
                        }
                        
                        pdf_bytes = report_gen.generate_pdf(report_data)
                        
                        st.download_button(
                            label="💾 Сохранить PDF",
                            data=pdf_bytes,
                            file_name=f"Report_{building_id}_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf"
                        )
                    except Exception as e:
                        st.error(f"Ошибка создания PDF: {e}")
                        logger.error(e)
                else:
                    st.warning("Нет данных для формирования отчета.")
    else:
        if not HAS_REPORT_GEN:
            st.info("ℹ️ Модуль генерации отчетов не установлен. PDF недоступен.")

    # --- ТАБЛИЦА ДАННЫХ (С ФОРМАТИРОВАНИЕМ) ---
    st.subheader("📋 Исходные данные (все строки)")
    st.caption(f"Отображено записей: {len(raw_df) if raw_df is not None else 0}")
    
    if raw_df is not None and not raw_df.empty:
        display_df = raw_df.reset_index(drop=True)
        
        # Форматирование для отображения (округление числовых колонок)
        formatted_df = display_df.copy()
        numeric_cols = formatted_df.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        
        # ИСПРАВЛЕНО: width='stretch' вместо use_container_width
        st.dataframe(
            formatted_df,
            width="stretch",
            height=500,
            hide_index=True
        )
        
        # Скачивание CSV (оригинальные данные, без форматирования строк)
        csv_buffer = io.StringIO()
        display_df.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
        csv_bytes = csv_buffer.getvalue().encode('utf-8-sig')
        
        st.download_button(
            label="📥 Скачать все данные (CSV)",
            data=csv_bytes,
            file_name=f"{building_id}_raw_data.csv",
            mime="text/csv"
        )
    else:
        st.warning("Нет данных для отображения в таблице.")
    
    # --- ГРАФИК ---
    if raw_df is not None and not raw_df.empty and 'timestamp' in raw_df.columns:
        st.markdown("---")
        st.subheader("📈 График теплопотребления")
        
        chart_data = raw_df.set_index('timestamp')[['q']].dropna()
        if not chart_data.empty:
            # ИСПРАВЛЕНО: width='stretch' вместо use_container_width
            st.line_chart(chart_data, width="stretch")
        else:
            st.info("Нет данных для построения графика.")

elif not analyze_btn:
    # Стартовый экран с подробной инструкцией
    st.info("👈 Загрузите файл Excel в меню слева и нажмите 'Запустить анализ'")
    
    with st.expander("📝 Требования к файлу"):
        st.markdown("""
        Файл должен быть в формате `.xlsx` и содержать следующие колонки (названия могут варьироваться):
        - **Дата** (формат ДД.ММ.ГГГГ)
        - **Время** (формат ЧЧ:ММ)
        - **T1** (Температура подачи)
        - **T2** (Температура обратки)
        - **Q** (Потребленная тепловая энергия)
        - **P1, P2** (Давление)
        - **M1, M2** (Масса)
        
        Система автоматически выполнит:
        1. Агрегацию почасовых данных до суточных.
        2. Очистку от выбросов и заполнение пропусков.
        3. Расчет нормативов и аномалий.
        4. Формирование PDF-отчета.
        """)

st.markdown("---")
st.caption("Система аналитики теплопотребления МКД © 2024")