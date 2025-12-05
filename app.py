
import os
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Определение спама в E-mail / SMS",
    page_icon="📨",
    layout="wide",
)

st.title("📨 Определение спама в E-mail / SMS")
st.caption("Учебный проект: обработка текста + машинное обучение (Python + Streamlit + scikit-learn)")


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    path = "spam_samples.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    data = {
        "text": [
            "Поздравляем! Вы выиграли приз, отправьте код 1234 на номер 7777",
            "Привет, как твои дела? Пойдём завтра в кино?",
            "СРОЧНО! Ваша карта будет заблокирована, перейдите по ссылке для подтверждения",
            "Напоминаем о встрече в офисе в 15:00",
        ],
        "label": ["spam", "ham", "spam", "ham"],
    }
    return pd.DataFrame(data)


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("vect", CountVectorizer(ngram_range=(1, 2), min_df=1)),
            ("tfidf", TfidfTransformer()),
            ("clf", LogisticRegression(max_iter=1000, n_jobs=-1)),
        ]
    )


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df["text"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = build_pipeline()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred, labels=["spam", "ham"])
    return model, acc, report, cm


def predict_message(model: Pipeline, text: str) -> Tuple[str, float]:
    if not text.strip():
        return "", 0.0
    proba = None
    if hasattr(model.named_steps["clf"], "predict_proba"):
        proba = model.predict_proba([text])[0]
        classes = model.named_steps["clf"].classes_
        idx_spam = list(classes).index("spam") if "spam" in classes else 0
        spam_prob = float(proba[idx_spam])
    else:
        pred = model.predict([text])[0]
        spam_prob = 1.0 if pred == "spam" else 0.0
    pred_label = model.predict([text])[0]
    return pred_label, spam_prob


st.markdown(
    """
Этот сайт реализует проект по теме  
**«Определение спама в E-mail / SMS-сообщениях»**.

1. Берём датасет с пометками spam / ham.
2. Преобразуем текст в числовые признаки (CountVectorizer + TF-IDF).
3. Обучаем модель LogisticRegression.
4. Оцениваем качество и проверяем свои сообщения.
"""
)

st.subheader("1. Данные")

tab_sample, tab_upload = st.tabs(["📘 Встроенный датасет", "📂 Загрузить свой CSV"])

with tab_sample:
    sample_df = load_sample_data()
    st.write("Пример данных:")
    st.dataframe(sample_df.head())

with tab_upload:
    uploaded = st.file_uploader(
        "Загрузите CSV с колонками text и label (spam/ham)", type=["csv"]
    )

use_sample = uploaded is None

if use_sample:
    data_df = sample_df
    st.info("Используется встроенный датасет.")
else:
    try:
        df_u = pd.read_csv(uploaded)
        if not {"text", "label"}.issubset(df_u.columns):
            st.error("Нужны колонки text и label. Используем встроенный датасет.")
            data_df = sample_df
        else:
            data_df = df_u[["text", "label"]].dropna()
            st.success("Используется ваш CSV.")
    except Exception as e:
        st.error(f"Ошибка чтения файла: {e}. Используем встроенный датасет.")
        data_df = sample_df

if data_df["label"].nunique() < 2:
    st.error("В датасете должен быть хотя бы один spam и один ham.")
    st.stop()

st.subheader("2. Обучение модели и качество")

test_size = st.slider("Размер тестовой выборки", 0.1, 0.5, 0.2, step=0.05)

model, acc, report_text, cm = train_and_evaluate(data_df, test_size=test_size)

c1, c2 = st.columns(2)
with c1:
    st.metric("Accuracy", f"{acc*100:.1f}%")
with c2:
    cm_df = pd.DataFrame(cm, index=["spam", "ham"], columns=["spam", "ham"])
    st.write("Матрица ошибок:")
    st.dataframe(cm_df)

st.markdown("**Classification report:**")
st.text(report_text)

st.subheader("3. Проверка одного сообщения")

default_text = "Вы выиграли новый iPhone! Срочно перейдите по ссылке и получите приз."
user_text = st.text_area("Введите текст E-mail или SMS:", value=default_text)

if st.button("Проверить сообщение"):
    label, spam_prob = predict_message(model, user_text)
    if not label:
        st.warning("Введите текст сообщения.")
    else:
        if label == "spam":
            st.error(f"Результат: СПАМ ({spam_prob*100:.1f}% вероятности)")
        else:
            st.success(f"Результат: НЕ СПАМ ({(1-spam_prob)*100:.1f}% вероятности)")

st.markdown(
    """
---
**Описание для отчёта / защиты:**

- Задача: бинарная классификация текста (spam / ham).
- Признаки: мешок слов + TF-IDF.
- Модель: LogisticRegression.
- Результат: веб-приложение, определяющее спам в E-mail / SMS.
"""
)
