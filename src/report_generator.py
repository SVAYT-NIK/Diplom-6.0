"""
Модуль генерации отчетов в формате PDF с использованием библиотеки fpdf2.
Исправлено: корректная регистрация шрифтов для поддержки кириллицы.
"""

import logging
import os
from typing import Dict, Any
from datetime import datetime

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False
    logging.warning("Библиотека fpdf2 не установлена. Генерация PDF невозможна.")

logger = logging.getLogger(__name__)

class ReportGenerator:
    """Генератор PDF отчетов."""
    
    def __init__(self, template_dir: str = None):
        if not HAS_FPDF:
            raise ImportError("Требуется установка fpdf2: pip install fpdf2")
        
        self.template_dir = template_dir
        self.font_path = self._find_cyrillic_font()
        self.font_name = "CustomArial" # Имя, под которым шрифт будет зарегистрирован в PDF

    def _find_cyrillic_font(self) -> str:
        """Поиск шрифта с поддержкой кириллицы в системных папках."""
        possible_paths = [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\DejaVuSans.ttf",
            r"C:\Windows\Fonts\times.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial.ttf"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                logger.info(f"Найден системный шрифт: {path}")
                return path
        
        if self.template_dir and os.path.exists(self.template_dir):
            for f in os.listdir(self.template_dir):
                if f.endswith('.ttf'):
                    path = os.path.join(self.template_dir, f)
                    logger.info(f"Найден шрифт в директории шаблонов: {path}")
                    return path
        
        logger.warning("Шрифт с поддержкой кириллицы не найден. Будет использован стандартный Helvetica (кириллица не поддерживается).")
        return ""

    def generate_pdf(self, data: Dict[str, Any]) -> bytes:
        """
        Генерация PDF отчета.
        """
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        
        # --- Регистрация шрифта ---
        use_custom_font = False
        if self.font_path and os.path.exists(self.font_path):
            try:
                # Регистрируем шрифт под фиксированным именем
                pdf.add_font(self.font_name, '', self.font_path)
                use_custom_font = True
            except Exception as e:
                logger.error(f"Ошибка добавления шрифта: {e}")
        
        current_font = self.font_name if use_custom_font else "Helvetica"

        # --- Заголовок ---
        pdf.set_font(current_font, 'B', 20)
        pdf.cell(0, 10, "Отчет по анализу теплопотребления", ln=True, align='C')
        
        pdf.set_font(current_font, '', 12)
        pdf.cell(0, 10, f"Дата формирования: {datetime.now().strftime('%d.%m.%Y %H:%M')}", ln=True, align='R')
        pdf.ln(5)
        
        # --- Информация о здании ---
        pdf.set_font(current_font, 'B', 14)
        building_id = data.get('building_id', 'Неизвестно')
        # Экранирование скобок для FPDF (иногда требуется)
        safe_id = str(building_id).replace(')', '\\)').replace('(', '\\(')
        pdf.cell(0, 10, f"Объект: {safe_id}", ln=True)
        
        pdf.set_font(current_font, '', 12)
        status = data.get('status', 'Unknown')
        avg_q = data.get('avg_consumption', 0.0)
        
        pdf.cell(0, 10, f"Статус энергоэффективности: {status}", ln=True)
        pdf.cell(0, 10, f"Среднее потребление: {avg_q:.3f} Гкал/сутки", ln=True)
        pdf.cell(0, 10, f"Макс. потребление: {data.get('max_consumption', 0.0):.3f} Гкал", ln=True)
        pdf.cell(0, 10, f"Мин. потребление: {data.get('min_consumption', 0.0):.3f} Гкал", ln=True)
        pdf.ln(5)
        
        # --- Предупреждения ---
        warnings = data.get('warnings', [])
        if warnings:
            pdf.set_font(current_font, 'B', 12)
            pdf.cell(0, 10, "Предупреждения:", ln=True)
            pdf.set_font(current_font, '', 10)
            for w in warnings:
                safe_w = str(w)
                pdf.multi_cell(0, 6, f"- {safe_w}")
            pdf.ln(5)

        # --- Таблица данных ---
        df = data.get('raw_df')
        if df is not None and not df.empty:
            pdf.set_font(current_font, 'B', 14)
            pdf.cell(0, 10, "Данные мониторинга (первые 50 записей)", ln=True)
            
            display_df = df.head(50).copy()
            cols = list(display_df.columns)
            if len(cols) > 7:
                cols = cols[:7]
            
            # Расчет ширины колонок
            page_width = pdf.w - 2 * pdf.l_margin
            col_width = page_width / len(cols)
            
            # Шапка таблицы
            pdf.set_font(current_font, 'B', 8)
            pdf.set_fill_color(200, 220, 255)
            
            for col in cols:
                pdf.cell(col_width, 8, str(col)[:15], border=1, align='C', fill=True)
            pdf.ln()
            
            # Строки таблицы
            pdf.set_font(current_font, '', 7)
            for _, row in display_df.iterrows():
                for col in cols:
                    val = row[col]
                    if isinstance(val, float):
                        cell_txt = f"{val:.2f}"
                    elif val is None:
                        cell_txt = ""
                    else:
                        cell_txt = str(val)[:20]
                    
                    pdf.cell(col_width, 6, cell_txt, border=1, align='C')
                pdf.ln()
            
            if len(df) > 50:
                pdf.set_font(current_font, 'I', 7)
                pdf.cell(0, 6, "... показаны первые 50 строк ...", ln=True, align='C')

        # --- Подвал ---
        pdf.set_y(-20)
        pdf.set_font(current_font, 'I', 8)
        pdf.cell(0, 10, "Сгенерировано системой Heat Analytics MKD", ln=True, align='C')
        
        return pdf.output(dest='S').encode('latin-1')