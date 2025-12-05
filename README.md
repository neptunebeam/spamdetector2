
# Определение спама в E-mail / SMS

Простой учебный веб-проект на **Python + Streamlit + scikit-learn**.

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

После запуска откройте адрес из консоли (обычно `http://localhost:8501`).

Проект показывает:

- обработку текстов (NLP);
- преобразование текста в признаки (CountVectorizer + TF-IDF);
- обучение модели LogisticRegression для детекции спама.
