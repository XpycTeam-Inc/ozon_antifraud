import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="OZON Antifraud", layout="wide")

st.title("OZON Antifraud")
st.caption("Очередь ревью заказов и разметка. Страницы очереди и ревью подключаются следующим шагом.")

st.subheader("API")
try:
    health = requests.get(f"{API_URL}/health", timeout=3)
    health.raise_for_status()
    data = health.json()
    st.success(f"API доступен: {data.get('status', 'ok')}")
    st.caption(
        f"model={data.get('model_version')} · features={data.get('feature_version')} "
        f"· classes={data.get('class_mapping_version')}"
    )
except requests.RequestException as exc:
    st.error(f"API недоступен ({API_URL}): {exc}")
