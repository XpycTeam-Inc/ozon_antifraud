"""Страж Feature Contract v1.1: ровно 19 признаков, типы, sentinel, без запрещённых колонок.

Канонический список ниже продублирован нарочно: если кто-то поменяет
FEATURE_COLUMNS в коде, тест обязан упасть, а не подхватить новое значение.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.feature_engineering import (
    FEATURE_COLUMNS,
    calculate_pit_features,
    compute_all_features,
)
from src.data.load import load_raw_tables
from src.data.preprocess import preprocess_tables

EXPECTED_FEATURE_COLUMNS = [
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

INT_COLUMNS = {
    "account_age_days",
    "order_count_before_order",
    "empty_parcel_client_fault_count_180d",
    "substitution_client_fault_count_180d",
    "ban_count_self",
    "related_accounts_count_ip_30d",
    "related_accounts_count_device_30d",
    "related_bans_count",
}
FLAG_COLUMNS = {
    "device_previously_used_by_fraud",
    "ip_previously_used_by_fraud",
    "same_product_or_variant_after_related_ban",
}
FLOAT_COLUMNS = {
    "buyout_rate_smoothed",
    "refusal_at_opening_rate_90d",
    "pvz_fault_client_rate",
    "days_since_own_ban",
    "days_since_related_ban",
    "linked_bad_acc_share",
    "product_rarity_score",
    "variant_rarity_score",
}

FORBIDDEN_COLUMNS = {
    "scheme_type",
    "final_verdict",
    "resolved_at",
    "is_fraud",
    "trust_score",
    "repeat_after_ban_flag",
    "region",
    "delivery_region",
    "hour",
    "order_hour",
    "day_of_week",
    "weekday",
    "reviews",
    "rating",
    "ip",
    "device",
    "raw_ip",
    "raw_device",
}

ALLOWED_NON_FEATURE_COLUMNS = {"order_id", "account_id"}


@pytest.fixture(scope="module")
def raw_tables():
    return preprocess_tables(load_raw_tables(n_samples=10))


@pytest.fixture(scope="module")
def sample_features(raw_tables):
    # Берём подмножество заказов для скорости, истории остаются полными.
    sample_orders = raw_tables["orders"].head(30)
    return compute_all_features(
        sample_orders,
        raw_tables["accounts"],
        raw_tables["ip_events"],
        raw_tables["dev_events"],
        raw_tables["bans"],
        raw_tables["pvz_cases"],
    )


def test_feature_columns_exactly_19_in_contract_order():
    assert FEATURE_COLUMNS == EXPECTED_FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 19


def test_column_groups_cover_all_19_without_overlap():
    assert INT_COLUMNS | FLAG_COLUMNS | FLOAT_COLUMNS == set(EXPECTED_FEATURE_COLUMNS)
    assert not (INT_COLUMNS & FLAG_COLUMNS)
    assert not (INT_COLUMNS & FLOAT_COLUMNS)
    assert not (FLAG_COLUMNS & FLOAT_COLUMNS)


def test_no_target_or_forbidden_columns_in_feature_columns():
    assert not (set(FEATURE_COLUMNS) & FORBIDDEN_COLUMNS)
    assert not any(col.startswith("label_") for col in FEATURE_COLUMNS)


def test_computed_matrix_columns_match_contract(sample_features):
    assert set(sample_features.columns) == set(EXPECTED_FEATURE_COLUMNS) | ALLOWED_NON_FEATURE_COLUMNS
    assert not (set(sample_features.columns) & FORBIDDEN_COLUMNS)


def test_computed_matrix_types_match_contract(sample_features):
    for col in INT_COLUMNS | FLAG_COLUMNS:
        assert pd.api.types.is_integer_dtype(sample_features[col]), col
    for col in FLOAT_COLUMNS:
        assert pd.api.types.is_float_dtype(sample_features[col]), col
    for col in FLAG_COLUMNS:
        assert set(sample_features[col].unique()) <= {0, 1}, col


def test_no_nan_and_sentinel_9999_instead_of_missing_ban(sample_features):
    assert not sample_features[EXPECTED_FEATURE_COLUMNS].isna().any().any()
    own_missing = sample_features["ban_count_self"] == 0
    assert (sample_features.loc[own_missing, "days_since_own_ban"] == 9999).all()
    related_missing = sample_features["related_bans_count"] == 0
    assert (sample_features.loc[related_missing, "days_since_related_ban"] == 9999).all()


def test_features_parquet_matches_contract(sample_features, tmp_path):
    # Полная сборка в CI не гоняется (минуты), поэтому parquet собираем из
    # вычисленной сэмпл-матрицы; если в репозитории файл уже собран — проверяем его.
    path = Path("data/features/features.parquet")
    if not path.exists():
        path = tmp_path / "features.parquet"
        # Как в scripts/build_features.py: ключи + FEATURE_COLUMNS в каноническом порядке.
        sample_features[["order_id", "account_id", *EXPECTED_FEATURE_COLUMNS]].to_parquet(
            path, index=False
        )
    parquet = pd.read_parquet(path)
    feature_columns = [col for col in parquet.columns if col in EXPECTED_FEATURE_COLUMNS]
    assert feature_columns == EXPECTED_FEATURE_COLUMNS
    assert not (set(parquet.columns) & FORBIDDEN_COLUMNS)
    assert not (set(parquet.columns) - set(EXPECTED_FEATURE_COLUMNS) - ALLOWED_NON_FEATURE_COLUMNS)


def test_future_events_do_not_change_any_feature(raw_tables):
    tables = {name: df.copy() for name, df in raw_tables.items()}
    order_row = tables["orders"].iloc[500]
    when = order_row["created_at"]
    day = pd.Timedelta(days=1)
    base = calculate_pit_features(
        order_row,
        tables["accounts"],
        tables["orders"],
        tables["ip_events"],
        tables["dev_events"],
        tables["bans"],
        tables["pvz_cases"],
    )

    future_order = {
        "order_id": "ord_future_guardian",
        "account_id": order_row["account_id"],
        "created_at": when + day,
        "product_id": "prod_future",
        "variant_id": "var_future",
        "pvz_id": "pvz_1",
        "seller_id": "sel_1",
        "status": "bought",
    }
    tables["orders"] = pd.concat([tables["orders"], pd.DataFrame([future_order])], ignore_index=True)
    tables["bans"] = pd.concat(
        [tables["bans"], pd.DataFrame([{
            "ban_id": "ban_future_guardian",
            "account_id": order_row["account_id"],
            "banned_at": when + day,
            "reason": "fraud",
        }])],
        ignore_index=True,
    )
    tables["ip_events"] = pd.concat(
        [tables["ip_events"], pd.DataFrame([{
            "event_id": "ipe_future_guardian",
            "account_id": order_row["account_id"],
            "ip_hash": "ip_future_hash",
            "event_time": when + day,
        }])],
        ignore_index=True,
    )
    tables["dev_events"] = pd.concat(
        [tables["dev_events"], pd.DataFrame([{
            "event_id": "de_future_guardian",
            "account_id": order_row["account_id"],
            "device_hash": "dev_future_hash",
            "event_time": when + day,
        }])],
        ignore_index=True,
    )
    tables["pvz_cases"] = pd.concat(
        [tables["pvz_cases"], pd.DataFrame([{
            "case_id": "case_future_guardian",
            "order_id": "ord_future_guardian",
            "pvz_id": "pvz_1",
            "case_type": "refusal",
            "fault_side": "client",
            "opened_at": when + 2 * day,
        }])],
        ignore_index=True,
    )

    mutated = calculate_pit_features(
        order_row,
        tables["accounts"],
        tables["orders"],
        tables["ip_events"],
        tables["dev_events"],
        tables["bans"],
        tables["pvz_cases"],
    )
    assert mutated == base
