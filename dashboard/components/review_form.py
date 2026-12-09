import requests
import streamlit as st

from src.models.class_mapping import CLASS_MAPPING

VERDICT_LABELS = {"fraud": "Фрод", "not_fraud": "Не фрод"}
FAULT_SIDE_LABELS = {
    "client": "Клиент",
    "pvz": "ПВЗ",
    "seller": "Продавец",
    "unknown": "Неизвестно",
}


def render_review_form(api_url: str, order_id: str) -> None:
    with st.form("review_form"):
        st.subheader(f"Разметка заказа {order_id}")
        verdict = st.selectbox(
            "Вердикт",
            list(VERDICT_LABELS),
            format_func=lambda value: VERDICT_LABELS[value],
        )
        fault_side = st.selectbox(
            "Виновная сторона",
            list(FAULT_SIDE_LABELS),
            format_func=lambda value: FAULT_SIDE_LABELS[value],
        )
        scheme_options = [None, *CLASS_MAPPING.values()]
        scheme_type = st.selectbox(
            "Тип схемы",
            scheme_options,
            format_func=lambda value: value or "не указывать",
        )
        reviewer_id = st.text_input("Reviewer ID (необязательно)")
        submitted = st.form_submit_button("Сохранить разметку")

    if submitted:
        payload = {
            "order_id": order_id,
            "verdict": verdict,
            "fault_side": fault_side,
            "scheme_type": scheme_type,
            "reviewer_id": reviewer_id or None,
        }
        try:
            response = requests.post(f"{api_url}/review", json=payload, timeout=5)
            response.raise_for_status()
            st.success(f"Разметка сохранена: {response.json().get('status', 'saved')}")
        except requests.RequestException as exc:
            st.error(f"Не удалось сохранить разметку: {exc}")
