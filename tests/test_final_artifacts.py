"""Финальная приёмка артефактов (issue #38).

В чистом чекауте обученных артефактов нет: `*.joblib` и содержимое
`artifacts/metrics/` лежат в .gitignore и появляются после обучения (#22).
Поэтому структурная проверка метрик работает только когда файлы на месте,
а инвариант по классам проверяем всегда.
"""

import json
from pathlib import Path

import pytest

from src.models.class_mapping import CLASS_MAPPING, NUM_CLASSES

METRICS_DIR = Path("artifacts/metrics")
CANONICAL_CLASSES = list(CLASS_MAPPING.values())


def test_multiclass_has_more_than_two_classes():
    assert NUM_CLASSES > 2
    assert NUM_CLASSES == 6
    assert CANONICAL_CLASSES == [
        "normal",
        "repeat_after_ban",
        "empty_parcel",
        "parcel_substitution",
        "serial_refusal_nonbuyout",
        "other_fraud",
    ]


def _metrics_files() -> list[Path]:
    return sorted(METRICS_DIR.glob("*_metrics.json"))


@pytest.mark.skipif(not _metrics_files(), reason="артефакты метрик не обучены в этом окружении")
def test_metrics_artifacts_structure_when_trained():
    for path in _metrics_files():
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["classes"] == CANONICAL_CLASSES, path
        metrics = report["metrics"]
        assert 0 <= metrics["macro_precision"] <= 1, path
        per_class = metrics["per_class_precision"]
        assert set(per_class) == set(CANONICAL_CLASSES), path
        assert all(0 <= value <= 1 for value in per_class.values()), path
