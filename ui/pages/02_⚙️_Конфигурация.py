import streamlit as st
import yaml
import os

st.title("⚙️ Конфигурация моделей")

st.markdown("Настройте гиперпараметры алгоритмов перед запуском анализа.")

# Загрузка конфига по умолчанию
config_path = "config.yaml"
if os.path.exists(config_path):
    with open(config_path, 'r') as f:
        default_config = yaml.safe_load(f)
else:
    default_config = {}

col1, col2 = st.columns(2)

with col1:
    st.subheader("Регрессия")
    reg_methods = st.multiselect(
        "Методы регрессии",
        ["OLS", "Ridge", "Lasso", "Huber", "Quantile"],
        default=["OLS", "Ridge"]
    )
    confidence = st.slider("Доверительный интервал", 0.8, 0.99, 0.95)

with col2:
    st.subheader("Аномалии")
    anom_methods = st.multiselect(
        "Методы детекции",
        ["EWMA", "IsolationForest", "Grubbs", "LOF"],
        default=["EWMA", "IsolationForest"]
    )
    contamination = st.slider("Ожидаемая доля аномалий", 0.01, 0.2, 0.05)

st.subheader("Прогнозирование")
ts_method = st.selectbox("Метод прогноза", ["HoltWinters", "ARIMA", "Prophet"], index=0)
forecast_horizon = st.number_input("Горизонт прогноза (часов)", min_value=1, max_value=168, value=24)

# Сохранение в session_state
st.session_state.model_config = {
    'regression': {'enabled': reg_methods, 'confidence': confidence},
    'anomaly': {'methods': anom_methods, 'contamination': contamination},
    'timeseries': {'method': ts_method, 'horizon': forecast_horizon}
}

st.success("Конфигурация обновлена. Перейдите к анализу.")