"""
ОБЩИЙ модуль feature engineering.
Используется и для обучения, и для API (требование ТЗ).
Все признаки считаются только по данным ДО момента заказа.
IP и device приходят хэшем — сырые значения не используются.
"""

import pandas as pd
import numpy as np


# Контракт признаков — единый список для обучения и API
FEATURE_COLUMNS = [
    "account_age_days",
    "order_count_before_order",
    "buyout_rate_smoothed",
    "refusal_at_opening_rate_90d",
    "empty_parcel_client_fault_count_180d",
    "substitution_client_fault_count_180d",
    "pvz_fault_client_rate",
    "ban_count_self",
    "days_since_own_ban",
    "related_accounts_count_ip_30d",
    "related_accounts_count_device_30d",
    "related_bans_count",
    "days_since_related_ban",
    "linked_bad_acc_share",
    "device_previously_used_by_fraud",
    "ip_previously_used_by_fraud",
    "product_rarity_score",
    "variant_rarity_score",
    "same_product_or_variant_after_related_ban",
]


def compute_features(
    raw_order: pd.DataFrame,
    historical_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Вычисление признаков для заказа или батча заказов.

    historical_data — данные ДО момента заказа (без текущих и будущих событий).
    Это защита от leakage.

    Args:
        raw_order: сырые данные заказа (order_id, order_date, ip_hash, device_hash,
                   account_id, account_created_at, ...)
        historical_data: исторические данные до момента заказа

    Returns:
        Датафрейм с колонками FEATURE_COLUMNS
    """
    df = raw_order.copy()

    # 1. Число аккаунтов на одном IP (хэш)
    ip_counts = historical_data.groupby("ip_hash")["account_id"].nunique()
    df["accounts_per_ip"] = df["ip_hash"].map(ip_counts).fillna(1).astype(int)

    # 2. Возраст аккаунта в днях
    df["account_age_days"] = (
        (df["order_date"] - df["account_created_at"]).dt.total_seconds() // 86400
    ).astype(int)

    # 3-4. История заказов и доля выкупа (только historical_data)
    order_stats = historical_data.groupby("account_id").agg(
        order_count_history=("order_id", "count"),
        buyout_rate=("is_bought", "mean"),
    )
    df = df.join(order_stats, on="account_id", how="left")
    df["order_count_history"] = df["order_count_history"].fillna(0).astype(int)
    df["buyout_rate"] = df["buyout_rate"].fillna(0.0)

    # 5-6. Баны (свои и связанных)
    ban_stats = historical_data.groupby("account_id").agg(
        ban_count_self=("is_banned_self", "sum"),
        ban_count_linked=("is_banned_linked", "sum"),
    )
    df = df.join(ban_stats, on="account_id", how="left")
    df["ban_count_self"] = df["ban_count_self"].fillna(0).astype(int)
    df["ban_count_linked"] = df["ban_count_linked"].fillna(0).astype(int)

    # 7-8. Случаи на ПВЗ
    pvz_stats = historical_data.groupby("account_id").agg(
        pvz_incident_count=("pvz_incident", "sum"),
        pvz_fault_client_rate=("pvz_fault_client", "mean"),
    )
    df = df.join(pvz_stats, on="account_id", how="left")
    df["pvz_incident_count"] = df["pvz_incident_count"].fillna(0).astype(int)
    df["pvz_fault_client_rate"] = df["pvz_fault_client_rate"].fillna(0.0)

    # 9. Устройство: новый аккаунт на устройстве аккаунта с фродом
    fraud_devices = historical_data[historical_data["is_fraud"] == 1]["device_hash"].unique()
    df["device_fraud_account"] = df["device_hash"].isin(fraud_devices).astype(int)

    # 10. Особый сценарий repeat_after_ban
    df["repeat_after_ban_flag"] = (
        (df["days_since_last_ban"].fillna(999) <= 30)
        & (df["is_new_account"] == 1)
    ).astype(int)

    # 11-12. Дополнительные признаки для приоритета
    df["item_rarity"] = df.get("item_rarity", pd.Series([0.5] * len(df)))
    df["days_since_ban"] = df["days_since_last_ban"].fillna(999)

    return df[FEATURE_COLUMNS]


def get_feature_columns() -> list:
    """Вернуть список признаков — используется и обучением, и API."""
    return FEATURE_COLUMNS.copy()