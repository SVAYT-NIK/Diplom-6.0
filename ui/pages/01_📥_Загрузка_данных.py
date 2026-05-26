import streamlit as st
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.parser import DataParser

st.title("📥 Загрузка и валидация данных")

uploaded_file = st.file_uploader("Загрузите отчет тепловычислителя (.xlsx)", type=["xlsx", "xls"])

if uploaded_file is not None:
    try:
        with st.spinner("Обработка файла..."):
            # Сохраняем во временный файл для парсера
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            parser = DataParser()
            df_raw, errors = parser.process_file(temp_path)
            
            if not df_raw.empty:
                st.session_state.data_loaded = True
                st.session_state.current_df = df_raw
                st.session_state.building_id = uploaded_file.name.split('.')[0]
                
                st.success(f"Файл успешно загружен! Записей: {len(df_raw)}")
                
                # Превью данных
                st.subheader("Превью данных")
                st.dataframe(df_raw.head())
                
                # Статус валидации
                if errors:
                    st.warning(f"Найдено ошибок валидации: {len(errors)}")
                    with st.expander("Показать ошибки"):
                        for err in errors[:10]:
                            st.text(err)
                else:
                    st.success("Ошибок валидации не найдено.")
                
                # Очистка временного файла
                import os
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            else:
                st.error("Не удалось извлечь данные из файла.")
                
    except Exception as e:
        st.error(f"Ошибка при обработке: {e}")
else:
    st.info("Пожалуйста, загрузите файл Excel для начала работы.")