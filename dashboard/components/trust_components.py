import streamlit as st

from dashboard.components.charts import anomaly_without_scheme


def _fmt_probability(value) -> str:
    return f"{value:.0%}" if isinstance(value, (int, float)) else "—"


def render_trust_components(prediction: dict) -> None:
    """Детали предсказания списком: вероятность, классы по отдельности и причины.

    Никакой единой числовой оценки траста здесь нет и не должно быть —
    только атомарные значения из ответа API и текстовые причины.
    """
    st.subheader("Детали предсказания")

    if anomaly_without_scheme(prediction):
        st.warning("Источник: anomaly. Тип схемы не определён.")
    elif prediction.get("scheme_type"):
        st.write(f"Тип схемы: `{prediction['scheme_type']}`")
    elif prediction.get("decision") == "pass":
        st.caption("Схема не назначена: заказ прошёл без ревью.")
    else:
        st.caption("Тип схемы не определён.")

    col_probability, col_anomaly, col_priority = st.columns(3)
    col_probability.metric("Вероятность фрода", _fmt_probability(prediction.get("probability")))
    col_anomaly.metric("Anomaly score", _fmt_probability(prediction.get("anomaly_score")))
    col_priority.metric("Приоритет", prediction.get("priority") or "—")

    class_probabilities = prediction.get("class_probabilities") or {}
    if class_probabilities:
        st.write("Вероятности по классам:")
        for cls, prob in sorted(class_probabilities.items(), key=lambda item: -item[1]):
            st.markdown(f"- `{cls}` — {_fmt_probability(prob)}")

    reasons = prediction.get("reasons") or []
    if reasons:
        st.write("Причины:")
        for reason in reasons:
            norm = f" (норма: {reason['norm']})" if reason.get("norm") else ""
            st.markdown(
                f"- **{reason.get('feature')}**: {reason.get('value')}{norm} — "
                f"{reason.get('explanation', '')}"
            )
    elif prediction.get("source") == "ml":
        st.caption("Причин от ML пока нет: SHAP-объяснимость — задача #36.")
    else:
        st.caption("Причин нет.")
