import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.models.anomaly import AnomalyDetector
import numpy as np

st.set_page_config(page_title="Детекция аномалий", page_icon="🚨", layout="wide")

st.title("🚨 Детекция аномалий и нештатных ситуаций")
st.markdown("""
Сравнение статистических методов (EWMA, Grubbs) и ML (Isolation Forest, LOF).  
Сопоставление с флагами нештатных ситуаций (НС) из отчетов тепловычислителя.
""")

if 'data' not in st.session_state or 'config' not in st.session_state:
    st.warning("⚠️ Данные не загружены. Перейдите на вкладку **Загрузка данных**.")
    st.stop()

config = st.session_state['config']
df = st.session_state.get('processed_df', None)

if df is None:
    st.stop()

# Сайдбар
st.sidebar.header("Параметры детекции")
ewma_span = st.sidebar.slider("Период EWMA (часы)", 12, 168, 24)
contamination = st.sidebar.slider("Доля аномалий (для ML)", 0.01, 0.2, 0.05, 0.01)
methods = st.sidebar.multiselect("Методы", ["EWMA", "Grubbs", "IsolationForest", "LOF"], default=["EWMA", "IsolationForest"])

# Запуск детектора
if 'anomaly_results' not in st.session_state:
    with st.spinner("Поиск аномалий..."):
        detector = AnomalyDetector({
            'ewma_span': ewma_span,
            'contamination': contamination
        })
        feature_cols = ['Q', 'T_out'] if 'T_out' in df.columns else ['Q']
        res_df = detector.detect_all(df, target_col='Q', feature_cols=feature_cols)
        st.session_state['anomaly_results'] = res_df

result_df = st.session_state['anomaly_results']

# 1. Общая статистика
st.subheader("1. Статистика обнаружения")
cols = st.columns(4)
total = len(result_df)
for i, method in enumerate(['anomaly_ewma', 'anomaly_grubbs', 'anomaly_iforest', 'anomaly_lof']):
    if method.replace('anomaly_', '') in [m.lower().replace('isolationforest', 'iforest').replace('lof', 'lof') for m in methods] or True: # Упрощение
        count = result_df[method].sum()
        cols[i].metric(method.replace('anomaly_', '').upper(), f"{count} ({count/total*100:.1f}%)")

consensus_count = result_df['anomaly_consensus'].sum()
cols[3].metric("Консенсус (≥2 метода)", f"{consensus_count} ({consensus_count/total*100:.1f}%)", delta_color="inverse")

# 2. Временной ряд с аномалиями
st.subheader("2. Временной ряд теплопотребления")
fig = px.line(result_df, x=result_df.index, y='Q', title="Теплопотребление и найденные аномалии")

# Добавляем точки аномалий (консенсус)
anomalies = result_df[result_df['anomaly_consensus']]
fig.add_trace(go.Scatter(
    x=anomalies.index,
    y=anomalies['Q'],
    mode='markers',
    marker=dict(color='red', size=10, symbol='x'),
    name='Аномалия (Консенсус)'
))

# Если есть колонка НС из исходных данных
if 'NS_code' in result_df.columns:
    ns_points = result_df[result_df['NS_code'].notna()]
    if not ns_points.empty:
        fig.add_trace(go.Scatter(
            x=ns_points.index,
            y=ns_points['Q'],
            mode='markers',
            marker=dict(color='orange', size=8, symbol='star'),
            name='Флаг НС (из отчета)'
        ))

st.plotly_chart(fig, use_container_width=True)

# 3. Контрольная карта EWMA
if 'EWMA' in methods:
    st.subheader("3. Контрольная карта EWMA")
    ewma = result_df['Q'].ewm(span=ewma_span, adjust=False).mean()
    ewma_std = result_df['Q'].ewm(span=ewma_span, adjust=False).std()
    upper = ewma + 3 * ewma_std
    lower = ewma - 3 * ewma_std
    
    fig_ewma = go.Figure()
    fig_ewma.add_trace(go.Scatter(x=result_df.index, y=result_df['Q'], mode='lines', name='Факт Q'))
    fig_ewma.add_trace(go.Scatter(x=result_df.index, y=ewma, mode='lines', name='EWMA', line=dict(width=3)))
    fig_ewma.add_trace(go.Scatter(x=result_df.index, y=upper, mode='lines', name='Верхняя граница (3σ)', line=dict(dash='dash')))
    fig_ewma.add_trace(go.Scatter(x=result_df.index, y=lower, mode='lines', name='Нижняя граница (3σ)', line=dict(dash='dash')))
    
    st.plotly_chart(fig_ewma, use_container_width=True)

# 4. Матрица совпадений
st.subheader("4. Матрица совпадений методов")
# Показываем первые 100 записей для наглядности
sample_df = result_df.head(100)[['anomaly_ewma', 'anomaly_grubbs', 'anomaly_iforest', 'anomaly_lof', 'anomaly_consensus']]
# Преобразуем булевы в 0/1 для heatmap
heatmap_data = sample_df.astype(int).T
fig_heat = px.imshow(heatmap_data, text_auto=True, aspect="auto", color_continuous_scale='RdBu', title="Матрица аномалий (первые 100 записей)")
st.plotly_chart(fig_heat, use_container_width=True)

# 5. Таблица подозрительных событий
st.subheader("5. Список критических событий")
critical_events = result_df[result_df['anomaly_consensus']][['Q', 'T_out', 'NS_code']].sort_index(ascending=False)
if not critical_events.empty:
    st.dataframe(critical_events.style.format({"Q": "{:.3f}", "T_out": "{:.1f}"}), use_container_width=True)
else:
    st.info("Аномалий, подтвержденных консенсусом методов, не найдено.")

st.info("""
**Как читать результаты:**
- **Консенсус**: Аномалия считается достоверной, если её нашли ≥2 метода.
- **Флаг НС**: Совпадение с флагом нештатной ситуации из прибора учета повышает достоверность сбоя.
- **EWMA**: Хорошо ловит плавные дрейфы и сдвиги режима.
- **Isolation Forest**: Ловит сложные многомерные выбросы.
""")