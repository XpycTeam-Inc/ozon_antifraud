"""
Версии артефактов для API-контракта.
Изменяются при каждом новом обучении модели или обновлении контракта признаков.
"""

MODEL_VERSION = "v0.1.0-lr-baseline"
FEATURE_VERSION = "v1.1"
CLASS_MAPPING_VERSION = "v0.1.0-6classes"
# Версия замороженного датасета (scripts/freeze_dataset.py); FEATURE_VERSION выше — версия контракта признаков.
DATA_VERSION = "v1.1-final-2026-12-11"