from src.data.feature_engineering import FEATURE_COLUMNS
from src.models.class_mapping import CLASS_MAPPING, NUM_CLASSES


def test_six_classes_contract():
    assert NUM_CLASSES == 6
    assert "normal" in CLASS_MAPPING.values()


def test_feature_columns_not_empty():
    assert len(FEATURE_COLUMNS) > 0