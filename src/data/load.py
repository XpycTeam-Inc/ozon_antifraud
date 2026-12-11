"""Загрузка сырых таблиц для расчёта признаков.

Пока единственный источник данных — синтетический генератор (тот же, что
использует fallback в scripts/train.py). Интерфейс один: словарь таблиц
по именам из Data Dictionary, дальше их можно будет наполнять из parquet/csv.
"""

import pandas as pd

from src.data.synthetic_generator import generate_synthetic_data


def load_raw_tables(n_samples: int = 1000) -> dict[str, pd.DataFrame]:
    accounts, orders, ip_events, dev_events, bans, pvz_cases = generate_synthetic_data(
        n_samples
    )
    return {
        "accounts": accounts,
        "orders": orders,
        "ip_events": ip_events,
        "dev_events": dev_events,
        "bans": bans,
        "pvz_cases": pvz_cases,
    }
