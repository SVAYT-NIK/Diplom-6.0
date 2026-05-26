import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.models.timeseries import TimeSeriesModel

st.set_page_config(page_title="Прогнозирование", page_icon="🔮", layout="wide")

st.title("🔮 Прогнозирование теплопотребления")
st.markdown("""
Адаптивное прогнозирование на основе исторических данных.  
Методы: **Holt-Winters** (сезонность), **ARIMA** (тренд+шум).
""")

if 'data' not in st.session_state or 'config' not in st.session_state:
    st.warning("⚠️ Данные не загружены.")
    st.stop()

config = st.session_state['config']
df = st.session_state.get('processed_df', None)

if df is None:
    st.stop()

# Сайдбар
st.sidebar.header("Настройки прогноза")
method = st.sidebar.selectbox("Метод прогнозирования", ["HoltWinters", "ARIMA"])
horizon = st.sidebar.slider("Горизонт прогноза (часов)", 12, 168, 48)
seasonal = st.sidebar.checkbox("Учитывать сезонность (для HW)", value=True)

# Кнопка запуска
if st.sidebar.button("Рассчитать прогноз"):
    with st.spinner(f"Выполнение прогноза методом {method}..."):
        ts_model = TimeSeriesModel(config.get('models', {}).get('timeseries', {}))
        try:
            # Подготовка данных: индекс должен быть datetime
            forecast_data = df[['Q']].copy()
            if not isinstance(forecast_data.index, pd.DatetimeIndex):
                # Попытка сконвертировать, если индекс еще не datetime
                forecast_data.index = pd.to_datetime(forecast_data.index)
            
            # Прогноз
            result = ts_model.forecast(forecast_data, target_col='Q', periods=horizon, method=method)
            st.session_state['forecast_result'] = result
            st.success("Прогноз успешно построен!")
        except Exception as e:
            st.error(f"Ошибка при построении прогноза: {e}")
            st.session_state['forecast_result'] = None

# Отображение результатов
if 'forecast_result' in st.session_state and st.session_state['forecast_result']:
    res = st.session_state['forecast_result']
    
    # 1. График
    st.subheader("1. Факт и Прогноз")
    fig = go.Figure()
    
    # Факт
    fig.add_trace(go.Scatter(x=res['history'].index, y=res['history']['Q'], mode='lines', name='Факт', line=dict(color='blue')))
    
    # Прогноз
    fig.add_trace(go.Scatter(x=res['forecast'].index, y=res['forecast']['predicted'], mode='lines', name='Прогноз', line=dict(color='red', dash='dot')))
    
    # Доверительный интервал прогноза
    if 'ci_lower' in res['forecast'] and 'ci_upper' in res['forecast']:
        fig.add_trace(go.Scatter(
            x=pd.concat([res['forecast'].index, res['forecast'].index[::-1]]),
            y=pd.concat([res['forecast']['ci_upper'], res['forecast']['ci_lower'][::-1]]),
            fill='toself',
            fillcolor='rgba(255,0,0,0.1)',
            line=dict(color='rgba(255,255,255,0)'),
            name='95% ДИ',
            hoverinfo="skip"
        ))
    
    fig.update_layout(title=f"Прогноз теплопотребления ({method})", xaxis_title="Время", yaxis_title="Q (Гкал/ч)")
    st.plotly_chart(fig, use_container_width=True)
    
    # 2. Метрики качества (если есть тестовая выборка или ретроспектива)
    st.subheader("2. Метрики качества модели")
    metrics = res.get('metrics', {})
    if metrics:
        col1, col2, col3 = st.columns(3)
        col1.metric("MAE", f"{metrics.get('mae', 0):.4f}")
        col2.metric("RMSE", f"{metrics.get('rmse', 0):.4f}")
        col3.metric("MAPE (%)", f"{metrics.get('mape', 0):.2f}%")
    else:
        st.info("Метрики недоступны для текущего режима прогноза.")
        
    # 3. Таблица прогноза
    st.subheader("3. Таблица прогноза (первые 24 часа)")
    preview = res['forecast'].head(24)
    st.dataframe(preview.style.format({"predicted": "{:.4f}", "ci_lower": "{:.4f}", "ci_upper": "{:.4f}"}))
    
    # Экспорт
    csv = res['forecast'].to_csv(index_label='timestamp')
    st.download_button(
        label="📥 Скачать прогноз (CSV)",
        data=csv,
        file_name=f"forecast_{method}_{horizon}h.csv",
        mime="text/csv"
    )

else:
    st.info("Нажмите кнопку **Рассчитать прогноз** в сайдбаре для начала работы.")

st.markdown("""
### 💡 Рекомендации по использованию прогноза
- **Holt-Winters**: Лучше всего подходит для данных с выраженной суточной/недельной сезонностью.
- **ARIMA**: Эффективен при наличии четкого тренда, но менее устойчив к резким сезонным колебаниям без ручной настройки.
- Прогноз используется для планирования режимов отпуска тепла и выявления аномального отклонения факта от плана.
""")