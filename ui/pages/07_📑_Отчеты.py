import streamlit as st
import pandas as pd
import io
from datetime import datetime
from src.db import DatabaseManager
import yaml
import os

st.set_page_config(page_title="Отчеты", page_icon="📑", layout="wide")

st.title("📑 Генерация отчетов и диагностика")
st.markdown("Экспорт результатов анализа, статусов энергоэффективности и рекомендаций.")

if 'data' not in st.session_state or 'config' not in st.session_state:
    st.warning("⚠️ Данные не загружены.")
    st.stop()

config = st.session_state['config']
db_path = config.get('app', {}).get('db_path', 'data/heat_analytics.db')
db = DatabaseManager(db_path)
building_id = st.session_state.get('building_id', 'UNKNOWN')

# Получение итоговых данных
efficiency = st.session_state.get('efficiency_result', None)
if efficiency is None:
    # Попытка получить из БД
    # В реальном приложении здесь был бы запрос к таблице building_status
    st.info("Статус эффективности рассчитывается в процессе загрузки данных. Если его нет, выполните анализ заново.")
    efficiency = {
        'status': 'Не рассчитан',
        'specific_consumption': 0,
        'diagnostic_code': 'NONE'
    }

# 1. Сводная карточка дома
st.subheader("1. Паспорт объекта")
col1, col2, col3 = st.columns(3)
col1.metric("Объект", building_id)
col2.metric("Статус эффективности", efficiency.get('status', 'Unknown'), 
            delta_color="normal" if efficiency.get('status') in ['Эффективный', 'Нормативный'] else "inverse")
col3.metric("Удельное потребление", f"{efficiency.get('specific_consumption', 0):.4f} Гкал/м²")

# 2. Диагностические коды
st.subheader("2. Диагностика")
codes = efficiency.get('details', [])
if codes:
    for code in codes:
        st.warning(f"⚠️ {code}")
else:
    st.success("✅ Явных аномалий и критических отклонений не выявлено.")

# 3. Экспорт в Excel
st.subheader("3. Экспорт данных")
col_ex1, col_ex2 = st.columns(2)

with col_ex1:
    st.markdown("**Excel отчет**")
    if 'processed_df' in st.session_state:
        df = st.session_state['processed_df']
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Cleaned Data', index=True)
            
            # Лист с метриками
            metrics_sheet = pd.DataFrame({
                'Metric': list(st.session_state.get('metrics', {}).keys()),
                'Value': list(st.session_state.get('metrics', {}).values())
            })
            metrics_sheet.to_excel(writer, sheet_name='Metrics', index=False)
            
            # Лист со статусом
            status_sheet = pd.DataFrame([efficiency])
            status_sheet.to_excel(writer, sheet_name='Efficiency', index=False)
            
        st.download_button(
            label="📥 Скачать Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name=f"Report_{building_id}_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    else:
        st.error("Нет данных для экспорта.")

with col_ex2:
    st.markdown("**PDF отчет (HTML шаблон)**")
    st.info("Для генерации PDF требуется установка WeasyPrint. В демо-режиме доступен предпросмотр HTML.")
    
    if st.button("Предпросмотр HTML отчета"):
        html_content = f"""
        <html>
        <head><style>body{{font-family: Arial;}} h1{{color: #2c3e50;}} .status{{color: green; font-weight: bold;}}</style></head>
        <body>
            <h1>Отчет по анализу теплопотребления</h1>
            <p><b>Дата:</b> {datetime.now().strftime('%d.%m.%Y %H:%M')}</p>
            <p><b>Объект:</b> {building_id}</p>
            <hr>
            <h2>Результаты</h2>
            <p>Статус: <span class='status'>{efficiency.get('status')}</span></p>
            <p>Удельное потребление: {efficiency.get('specific_consumption', 0):.4f} Гкал/м²</p>
            <p>Диагностика: {', '.join(efficiency.get('details', ['Нет замечаний']))}</p>
            <hr>
            <p><i>Сгенерировано системой Heat Analytics MKD</i></p>
        </body>
        </html>
        """
        st.components.v1.html(html_content, height=300)
        
        # Кнопка скачивания HTML
        st.download_button(
            label="📥 Скачать HTML",
            data=html_content,
            file_name=f"Report_{building_id}.html",
            mime="text/html"
        )

# 4. Рекомендации
st.subheader("4. Автоматические рекомендации")
recommendations = []
if efficiency.get('status') == 'Критический':
    recommendations.append("🔴 Требуется срочное обследование системы отопления и проверка приборов учета.")
if efficiency.get('specific_consumption', 0) > 0.2:
    recommendations.append("🔴 Высокое потребление. Проверьте наличие несанкционированных сливов и работу элеваторных узлов.")
if 'CODE_MANY_ANOMALIES' in efficiency.get('details', []):
    recommendations.append("🟡 Выявлено много аномалий. Рекомендуется проверить датчики и логику работы тепловычислителя.")
if not recommendations:
    recommendations.append("🟢 Система работает в штатном режиме. Продолжайте мониторинг.")

for rec in recommendations:
    st.info(rec)