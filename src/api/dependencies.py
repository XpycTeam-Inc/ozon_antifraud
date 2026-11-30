import logging
from src.config import settings

logger = logging.getLogger(__name__)

model = None
feature_builder = None
class_mapping_version = "v1.0"

def load_artifacts():
    global model, feature_builder
    logger.info("Загрузка артефактов... (MOCK)")
    # TODO: Саша добавит загрузку реальной модели и class_mapping.json
    # TODO: Рома добавит импорт feature_builder