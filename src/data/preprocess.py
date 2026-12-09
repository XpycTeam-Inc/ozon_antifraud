"""Приведение сырых таблиц к виду, который ждёт calculate_pit_features.

Минимальная предобработка: проверка обязательных колонок, даты в datetime
и заказы по возрастанию created_at (порядок строк потом едет в parquet
и в time_split). Никакой логики признаков здесь нет — она вся в
feature_engineering.py, дублировать её сюда нельзя.
"""

import pandas as pd

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "accounts": ["account_id", "created_at", "scheme_type"],
    "orders": ["order_id", "account_id", "created_at", "product_id", "variant_id", "status"],
    "ip_events": ["account_id", "ip_hash", "event_time"],
    "dev_events": ["account_id", "device_hash", "event_time"],
    "bans": ["account_id", "banned_at"],
    "pvz_cases": ["order_id", "fault_side", "case_type", "opened_at"],
}

DATETIME_COLUMNS: dict[str, list[str]] = {
    "accounts": ["created_at"],
    "orders": ["created_at"],
    "ip_events": ["event_time"],
    "dev_events": ["event_time"],
    "bans": ["banned_at"],
    "pvz_cases": ["opened_at"],
}


def validate_tables(tables: dict[str, pd.DataFrame]) -> None:
    for name, columns in REQUIRED_COLUMNS.items():
        if name not in tables:
            raise ValueError(f"Нет таблицы {name}")
        missing = [col for col in columns if col not in tables[name].columns]
        if missing:
            raise ValueError(f"В таблице {name} нет колонок: {missing}")


def preprocess_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    validate_tables(tables)
    cleaned = {}
    for name, df in tables.items():
        df = df.copy()
        for col in DATETIME_COLUMNS.get(name, []):
            df[col] = pd.to_datetime(df[col])
        cleaned[name] = df
    cleaned["orders"] = cleaned["orders"].sort_values("created_at").reset_index(drop=True)
    return cleaned
