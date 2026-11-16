"""
Таксономия классов для мультиклассовой классификации.
Согласовано с Product Owner и Team Lead.
Изменение таксономии — только через тимлида.
"""

# id -> имя класса
CLASS_MAPPING = {
    0: "normal",
    1: "repeat_after_ban",
    2: "empty_parcel",
    3: "parcel_substitution",
    4: "serial_refusal_nonbuyout",
    5: "other_fraud",
}

# имя -> id
CLASS_NAMES = {v: k for k, v in CLASS_MAPPING.items()}

# Приоритеты для ручной проверки (из ТЗ)
PRIORITY_MAPPING = {
    "normal": None,
    "repeat_after_ban": "high",
    "empty_parcel": "medium",
    "parcel_substitution": "high",
    "serial_refusal_nonbuyout": "medium",
    "other_fraud": "low",
}

# Описание схем — используется в API reasons
SCHEME_DESCRIPTIONS = {
    "normal": "Обычный заказ, признаков фрода не обнаружено",
    "repeat_after_ban": "Новый аккаунт после бана с того же IP/устройства",
    "empty_parcel": "Пустая посылка",
    "parcel_substitution": "Подмена товара при вскрытии",
    "serial_refusal_nonbuyout": "Серийные отказы или невыкупы",
    "other_fraud": "Другая подозрительная схема",
}

# Имя колонки метки в датасете
LABEL_COLUMN = "scheme_type"

# Имя колонки с датой заказа (для time split)
DATE_COLUMN = "order_date"

# Число классов — используется для валидации
NUM_CLASSES = len(CLASS_MAPPING)