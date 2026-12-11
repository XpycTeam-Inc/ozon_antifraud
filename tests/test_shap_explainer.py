import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from src.data.feature_engineering import FEATURE_COLUMNS
from src.explanations.shap_explainer import FEATURE_NORMS, ShapExplainer
from src.models.class_mapping import CLASS_MAPPING


def _tiny_dataset(n_rows=300):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.standard_normal((n_rows, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    le = LabelEncoder()
    le.fit(list(CLASS_MAPPING.values()))
    y = le.transform(rng.choice(list(CLASS_MAPPING.values()), size=n_rows))
    return X, y, le


def test_explain_row_returns_top_reasons_sorted_by_abs_shap():
    X, y, le = _tiny_dataset()
    classes = list(le.classes_)
    model = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)
    explainer = ShapExplainer(model, classes)

    target = "empty_parcel"
    reasons = explainer.explain_row(X.head(1), target)

    assert 3 <= len(reasons) <= 5
    shap_values = explainer.shap_values_for_class(X.head(1), target)
    expected_features = [
        FEATURE_COLUMNS[i] for i in np.argsort(-np.abs(shap_values))[: len(reasons)]
    ]
    assert [reason["feature"] for reason in reasons] == expected_features
    for reason in reasons:
        assert set(reason) == {"feature", "value", "norm", "explanation"}
        assert reason["feature"] in FEATURE_COLUMNS
        assert reason["norm"] == FEATURE_NORMS[reason["feature"]]
        assert reason["explanation"]


def test_explain_row_accepts_dict_and_series():
    X, y, le = _tiny_dataset()
    classes = list(le.classes_)
    model = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)
    explainer = ShapExplainer(model, classes)

    from_dict = explainer.explain_row(X.iloc[0].to_dict(), "normal")
    from_series = explainer.explain_row(X.iloc[0], "normal")
    assert from_dict == from_series


def test_linear_model_needs_background():
    X, y, le = _tiny_dataset()
    classes = list(le.classes_)
    model = LogisticRegression(max_iter=1000).fit(X, y)

    explainer = ShapExplainer(model, classes, background=X.head(50))
    reasons = explainer.explain_row(X.head(1), "other_fraud")
    assert 3 <= len(reasons) <= 5
    assert all(reason["feature"] in FEATURE_COLUMNS for reason in reasons)
