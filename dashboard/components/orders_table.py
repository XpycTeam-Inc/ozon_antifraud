import streamlit as st


def _format_probabilities(class_probabilities: dict | None) -> str:
    if not class_probabilities:
        return "—"
    parts = [
        f"{name} {prob:.0%}"
        for name, prob in sorted(class_probabilities.items(), key=lambda item: -item[1])
    ]
    return " · ".join(parts)


def render_orders_table(orders: list[dict]) -> None:
    if not orders:
        st.info("Очередь пуста.")
        return
    rows = [
        {
            "order_id": order.get("order_id"),
            "scheme_type": order.get("scheme_type") or "тип не определён",
            "priority": order.get("priority"),
            "probability": (
                f"{order['probability']:.0%}" if order.get("probability") is not None else "—"
            ),
            "source": order.get("source"),
            "class_probabilities": _format_probabilities(order.get("class_probabilities")),
        }
        for order in orders
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)
