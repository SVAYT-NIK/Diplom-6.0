import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.pipeline import run_analysis
from src.db import DatabaseManager
import yaml
import os

st.set_page_config(page_title="Регрессионный анализ", page_icon="📈", layout="wide")

st.title("📈 Регрессионный анализ теплопотребления")
st.markdown("""
Оценка зависимости тепловой нагрузки от уличной температуры.  
Сравнение моделей: **OLS**, **Ridge**, **Huber**, **Quantile**.
""")

# Инициализация состояния
if 'data' not in st.session_state or 'config' not in st.session_state:
    st.warning("⚠️ Данные не загружены. Пожалуйста, перейдите на вкладку **Загрузка данных**.")
    st.stop()

config = st.session_state['config']
db_path = config.get('app', {}).get('db_path', 'data/heat_analytics.db')
db = DatabaseManager(db_path)

# Сайдбар с настройками
st.sidebar.header("Настройки моделей")
models_to_show = st.sidebar.multiselect(
    "Выберите модели для отображения:",
    ["OLS", "Ridge", "Huber", "Lasso", "Quantile"],
    default=["OLS", "Huber"]
)
show_residuals = st.sidebar.checkbox("Показать график остатков", value=True)
show_ci = st.sidebar.checkbox("Показать доверительные интервалы (95%)", value=True)

# Загрузка данных из сессии или БД
df = st.session_state.get('processed_df', None)
building_id = st.session_state.get('building_id', 'UNKNOWN')

if df is None:
    # Попытка загрузить из БД если в сессии нет
    try:
        df = db.get_cleaned_data(building_id)
        if df is not None and not df.empty:
            st.session_state['processed_df'] = df
        else:
            st.error("Данные не найдены ни в сессии, ни в базе данных.")
            st.stop()
    except Exception as e:
        st.error(f"Ошибка чтения БД: {e}")
        st.stop()

# Проверка наличия необходимых колонок
if 'Q' not in df.columns or 'T_out' not in df.columns:
    st.error("В данных отсутствуют колонки 'Q' (теплопотребление) или 'T_out' (температура).")
    st.stop()

# Запуск анализа (кэшируем результаты в сессии, чтобы не пересчитывать каждый раз)
if 'regression_results' not in st.session_state:
    with st.spinner("Выполнение регрессионного анализа..."):
        # Создаем временный файл если нужно, или передаем DataFrame напрямую в упрощенную версию
        # Для простоты вызываем полный пайплайн только если результатов нет
        # В реальном приложении лучше вынести логику регрессии в отдельную функцию без полного пайплайна
        from src.models.regression import RegressionAnalyzer
        analyzer = RegressionAnalyzer(config.get('models', {}).get('regression', {}))
        
        # Фильтруем данные для регрессии (убираем NaN)
        reg_data = df[['Q', 'T_out']].dropna()
        if len(reg_data) < 10:
            st.error("Недостаточно данных для регрессии (< 10 записей).")
            st.stop()
            
        results = analyzer.run_all_models(reg_data, target='Q', feature='T_out')
        st.session_state['regression_results'] = results

results = st.session_state['regression_results']

# 1. Таблица метрик
st.subheader("1. Сравнение метрик качества")
metrics_data = []
for name, res in results.items():
    if name in models_to_show:
        m = res.get('metrics', {})
        metrics_data.append({
            "Модель": name,
            "R²": m.get('r2', 0),
            "MAE": m.get('mae', 0),
            "RMSE": m.get('rmse', 0),
            "MAPE (%)": m.get('mape', 0)
        })

if metrics_data:
    metrics_df = pd.DataFrame(metrics_data).sort_values(by="R²", ascending=False)
    st.dataframe(metrics_df.style.format({"R²": "{:.4f}", "MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE (%)": "{:.2f}"}), use_container_width=True)
    
    best_model = metrics_df.iloc[0]['Модель']
    st.success(f"🏆 Лучшая модель по R²: **{best_model}**")
else:
    st.warning("Нет данных для отображения метрик.")

# 2. График рассеяния и линии регрессии
st.subheader("2. Зависимость Q от T_out")
fig_scatter = px.scatter(df, x='T_out', y='Q', opacity=0.6, title="Фактические данные и линии регрессии")

colors = px.colors.qualitative.Set1
for i, (name, res) in enumerate(results.items()):
    if name in models_to_show and 'predictions' in res:
        # Сортируем по T_out для красивой линии
        pred_df = pd.DataFrame({
            'T_out': res['X'],
            'Q_pred': res['predictions'],
            'Model': name
        }).sort_values('T_out')
        
        fig_scatter.add_trace(go.Scatter(
            x=pred_df['T_out'],
            y=pred_df['Q_pred'],
            mode='lines',
            name=f"{name} (прогноз)",
            line=dict(color=colors[i % len(colors)], width=3)
        ))
        
        # Доверительные интервалы
        if show_ci and 'ci_lower' in res and 'ci_upper' in res:
            fig_scatter.add_trace(go.Scatter(
                x=pd.concat([pred_df['T_out'], pred_df['T_out'][::-1]]),
                y=pd.concat([res['ci_upper'], res['ci_lower'][::-1]]),
                fill='toself',
                fillcolor=colors[i % len(colors)],
                opacity=0.2,
                line=dict(color="rgba(255,255,255,0)"),
                name=f"{name} CI 95%",
                hoverinfo="skip"
            ))

st.plotly_chart(fig_scatter, use_container_width=True)

# 3. Коэффициенты моделей
st.subheader("3. Коэффициенты моделей")
st.markdown("Уравнение: $Q = k \\cdot T_{out} + b$")
coef_data = []
for name, res in results.items():
    if name in models_to_show and 'coefficients' in res:
        coef_data.append({
            "Модель": name,
            "Наклон (k)": res['coefficients'].get('T_out', 0),
            "Свободный член (b)": res['coefficients'].get('intercept', 0)
        })
if coef_data:
    st.table(pd.DataFrame(coef_data))

# 4. Остатки
if show_residuals:
    st.subheader("4. Анализ остатков")
    res_cols = st.columns(2)
    
    with res_cols[0]:
        fig_hist = px.histogram(df, x=df['Q'] - results[best_model]['predictions'], nbins=30, title="Распределение остатков")
        fig_hist.update_traces(marker_color='steelblue')
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with res_cols[1]:
        fig_res = px.scatter(x=results[best_model]['predictions'], y=df['Q'] - results[best_model]['predictions'], 
                             labels={'x': 'Прогноз', 'y': 'Остатки'}, title="Остатки vs Прогноз")
        fig_res.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_res, use_container_width=True)

# Интерпретация
st.subheader("💡 Интерпретация")
k_val = results[best_model]['coefficients'].get('T_out', 0)
b_val = results[best_model]['coefficients'].get('intercept', 0)
st.markdown(f"""
- **Погодозависимая составляющая**: {abs(k_val):.4f} Гкал/°C.  
  При понижении температуры на 1°C потребление растет на {abs(k_val):.4f} Гкал/ч.
- **Постоянная составляющая (ГВС + потери)**: {b_val:.4f} Гкал/ч.  
  Это базовое потребление при нулевой температуре (физически означает экстраполяцию).
- **Качество модели**: R² = {metrics_df.iloc[0]['R²']:.2f}. 
  {'Модель хорошо описывает данные.' if metrics_df.iloc[0]['R²'] > 0.7 else 'Модель требует улучшения или данные зашумлены.'}
""")