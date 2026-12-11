import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import streamlit as st

from dashboard.components.metrics_panel import render_metrics_panel
from dashboard.components.orders_table import render_orders_table
from dashboard.components.review_form import render_review_form
from dashboard.components.trust_components import render_trust_components

API_URL = os.getenv("API_URL", "http://localhost:8000")
METRICS_DIR = os.getenv("METRICS_DIR", "artifacts/metrics")

st.set_page_config(page_title="OZON Antifraud", layout="wide")


def fetch_json(path: str):
    try:
        response = requests.get(f"{API_URL}{path}", timeout=3)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        st.error(f"API недоступен ({API_URL}{path}): {exc}")
        return None


def predict_order(order_id: str):
    try:
        response = requests.post(f"{API_URL}/predict", json={"order_id": order_id}, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        st.error(f"Не удалось получить предсказание: {exc}")
        return None


def render_queue_page() -> list[dict]:
    st.header("Очередь ревью")
    orders = fetch_json("/queue") or []
    render_orders_table(orders)

    order_ids = [order["order_id"] for order in orders if order.get("order_id")]
    if order_ids:
        selected = st.selectbox("Детали заказа", order_ids)
        if st.button("Показать предсказание"):
            prediction = predict_order(selected)
            if prediction:
                render_trust_components(prediction)
    return orders


def render_review_page(orders: list[dict]) -> None:
    st.header("Разметка заказа")
    order_ids = [order["order_id"] for order in orders if order.get("order_id")]
    if order_ids:
        order_id = st.selectbox("Заказ из очереди", order_ids)
    else:
        order_id = st.text_input("order_id")
    if order_id:
        render_review_form(API_URL, order_id)

    with st.expander("История разметки"):
        history = fetch_json("/review/history") or []
        if history:
            st.dataframe(history, use_container_width=True, hide_index=True)
        else:
            st.caption("Пока пусто.")


def main() -> None:
    st.title("OZON Antifraud")

    page = st.sidebar.radio("Страница", ["Очередь", "Разметка", "Метрики"])
    if page == "Очередь":
        render_queue_page()
    elif page == "Разметка":
        render_review_page(fetch_json("/queue") or [])
    else:
        render_metrics_panel(METRICS_DIR, fetch_json("/metrics"))


if __name__ == "__main__":
    main()
