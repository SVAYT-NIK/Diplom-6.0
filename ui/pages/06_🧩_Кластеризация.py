import streamlit as st
import pandas as pd
import plotly.express as px
from src.models.clustering import BuildingClusterer
from sklearn.preprocessing import StandardScaler
import numpy as np

st.set_page_config(page_title="Кластеризация", page_icon="🧩", layout="wide")

st.title("🧩 Кластеризация паттернов потребления")
st.markdown("""
Сегментация режимов работы системы отопления.  
Выявление типичных сценариев: "Ночь", "День", "Пик холода", "Аномалия".
""")

if 'data' not in st.session_state or 'config' not in st.session_state:
    st.warning("⚠️ Данные не загружены.")
    st.stop()

config = st.session_state['config']
df = st.session_state.get('processed_df', None)

if df is None:
    st.stop()

# Сайдбар
st.sidebar.header("Параметры кластеризации")
method = st.sidebar.selectbox("Алгоритм", ["KMeans", "DBSCAN", "GMM"])
n_clusters = st.sidebar.slider("Число кластеров (для KMeans/GMM)", 2, 10, 4)
eps = st.sidebar.slider("EPS (для DBSCAN)", 0.1, 2.0, 0.5, 0.1)
features = st.sidebar.multiselect("Признаки", ["Q", "T_out", "hour"], default=["Q", "T_out"])

# Подготовка данных
cluster_df = df[features].dropna().copy()
if 'hour' in cluster_df.columns:
    cluster_df['hour'] = pd.to_datetime(cluster_df['hour'], format='%H').dt.hour if cluster_df['hour'].dtype == object else cluster_df['hour']

if len(cluster_df) < 10:
    st.error("Недостаточно данных для кластеризации.")
    st.stop()

# Запуск
if st.sidebar.button("Выполнить кластеризацию"):
    with st.spinner("Кластеризация..."):
        clusterer = BuildingClusterer(config.get('models', {}).get('clustering', {}))
        try:
            # Адаптация под сигнатуру метода
            if method == 'DBSCAN':
                labels = clusterer.cluster_buildings(cluster_df, features=features, method='dbscan', eps=eps)
            else:
                labels = clusterer.cluster_buildings(cluster_df, features=features, method=method.lower(), n_clusters=n_clusters)
            
            cluster_df['cluster'] = labels
            st.session_state['cluster_result'] = cluster_df
            
            # Расчет метрик силуэта (если KMeans/GMM)
            if method in ['KMeans', 'GMM'] and len(set(labels)) > 1:
                from sklearn.metrics import silhouette_score
                score = silhouette_score(cluster_df[features], labels)
                st.session_state['silhouette_score'] = score
            else:
                st.session_state['silhouette_score'] = None
                
        except Exception as e:
            st.error(f"Ошибка: {e}")
            st.session_state['cluster_result'] = None

# Результаты
if 'cluster_result' in st.session_state and st.session_state['cluster_result'] is not None:
    res_df = st.session_state['cluster_result']
    
    # 1. Scatter plot
    st.subheader("1. Карта кластеров")
    if 'Q' in features and 'T_out' in features:
        x_col, y_col = 'T_out', 'Q'
    elif 'Q' in features:
        x_col, y_col = 'hour', 'Q'
    else:
        x_col, y_col = features[0], features[1]
        
    fig = px.scatter(res_df, x=x_col, y=y_col, color='cluster', 
                     title=f"Кластеры в координатах {y_col} vs {x_col}",
                     color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig, use_container_width=True)
    
    # 2. Статистика по кластерам
    st.subheader("2. Профили кластеров")
    stats = res_df.groupby('cluster')[features].mean().round(3)
    stats['count'] = res_df.groupby('cluster').size()
    st.dataframe(stats.style.background_gradient(cmap="Blues"))
    
    # 3. Метрики
    if st.session_state['silhouette_score'] is not None:
        score = st.session_state['silhouette_score']
        st.metric("Silhouette Score", f"{score:.3f}", help=">0.5 - хорошая кластеризация, <0.2 - слабая")
        if score < 0.2:
            st.warning("Низкий показатель силуэта. Попробуйте изменить число кластеров или признаки.")
        else:
            st.success("Кластеры хорошо разделены.")
    
    # 4. Интерпретация
    st.subheader("3. Интерпретация режимов")
    st.markdown("""
    - **Кластеры с высоким Q и низким T_out**: Режим сильных холодов.
    - **Кластеры с низким Q**: Ночное время или оттепель.
    - **Выбросы (отдельные точки)**: Возможные аномалии или сбои оборудования.
    """)

else:
    st.info("Настройте параметры и нажмите **Выполнить кластеризацию**.")