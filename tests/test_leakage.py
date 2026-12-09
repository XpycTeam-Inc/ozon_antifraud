"""PIT-проверки признаков 14-16: статус плохого аккаунта — только по банам до T.

Регрессия на старую утечку: раньше эти признаки читали accounts['scheme_type'],
то есть целевую метку без временной метки. Поэтому у забаненного аккаунта
в фикстуре scheme_type='normal', а у чистого без банов — 'other_fraud':
если признаки снова начнут смотреть в scheme_type, тесты упадут.
"""

import pandas as pd

from src.data.feature_engineering import calculate_pit_features

T = pd.Timestamp("2026-06-01 12:00:00")
DAY = pd.Timedelta(days=1)


def _tables():
    accounts = pd.DataFrame(
        [
            {"account_id": "acc_cur", "created_at": T - 100 * DAY, "scheme_type": "normal"},
            {"account_id": "acc_bad", "created_at": T - 90 * DAY, "scheme_type": "normal"},
            {"account_id": "acc_clean", "created_at": T - 80 * DAY, "scheme_type": "other_fraud"},
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "order_id": "ord_prev", "account_id": "acc_cur", "created_at": T - 10 * DAY,
                "product_id": "prod_9", "variant_id": "var_9", "status": "bought",
            },
            {
                "order_id": "ord_cur", "account_id": "acc_cur", "created_at": T,
                "product_id": "prod_1", "variant_id": "var_1", "status": "bought",
            },
        ]
    )
    ip_cur = {"account_id": "acc_cur", "ip_hash": "ip_1", "event_time": T - 2 * DAY}
    ip_events = pd.DataFrame(
        [
            ip_cur,
            {"account_id": "acc_bad", "ip_hash": "ip_1", "event_time": T - 2 * DAY},
            {"account_id": "acc_clean", "ip_hash": "ip_clean", "event_time": T - 3 * DAY},
        ]
    )
    dev_events = pd.DataFrame(
        [
            {"account_id": "acc_cur", "device_hash": "dev_1", "event_time": T - 2 * DAY},
            {"account_id": "acc_bad", "device_hash": "dev_1", "event_time": T - 4 * DAY},
            {"account_id": "acc_clean", "device_hash": "dev_1", "event_time": T - 3 * DAY},
        ]
    )
    bans = pd.DataFrame(
        [{"account_id": "acc_bad", "banned_at": T - 5 * DAY}]
    )
    pvz_cases = pd.DataFrame(
        columns=["order_id", "fault_side", "case_type", "opened_at"]
    )
    order_row = orders.iloc[-1]
    return accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row


def _features_14_16(tables):
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = tables
    features = calculate_pit_features(
        order_row, accounts, orders, ip_events, dev_events, bans, pvz_cases
    )
    keys = (
        "linked_bad_acc_share",
        "device_previously_used_by_fraud",
        "ip_previously_used_by_fraud",
    )
    return {key: features[key] for key in keys}


def test_bad_status_comes_from_bans_not_scheme_type():
    # Связанные: acc_cur + acc_bad (ip_1) + acc_clean (dev_1), из них забанен только acc_bad.
    result = _features_14_16(_tables())
    assert result["linked_bad_acc_share"] == 1 / 3
    assert result["ip_previously_used_by_fraud"] == 1
    assert result["device_previously_used_by_fraud"] == 1


def test_future_ban_of_linked_account_does_not_change_features():
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = _tables()
    bans = pd.concat(
        [bans, pd.DataFrame([{"account_id": "acc_clean", "banned_at": T + DAY}])],
        ignore_index=True,
    )
    result = _features_14_16((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))
    assert result["linked_bad_acc_share"] == 1 / 3
    assert result["ip_previously_used_by_fraud"] == 1
    assert result["device_previously_used_by_fraud"] == 1


def test_account_linked_only_after_t_does_not_count():
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = _tables()
    # Аккаунт забанен до T, но общий ip_1 у него появляется только после T:
    # в связанное множество на момент T он попадать не должен.
    accounts = pd.concat(
        [accounts, pd.DataFrame([{
            "account_id": "acc_future", "created_at": T - 50 * DAY, "scheme_type": "other_fraud",
        }])],
        ignore_index=True,
    )
    ip_events = pd.concat(
        [ip_events, pd.DataFrame([{
            "account_id": "acc_future", "ip_hash": "ip_1", "event_time": T + DAY,
        }])],
        ignore_index=True,
    )
    bans = pd.concat(
        [bans, pd.DataFrame([{"account_id": "acc_future", "banned_at": T - 10 * DAY}])],
        ignore_index=True,
    )
    result = _features_14_16((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))
    assert result["linked_bad_acc_share"] == 1 / 3


def test_flags_turn_off_when_the_only_ban_is_after_t():
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = _tables()
    bans = bans.copy()
    bans.loc[0, "banned_at"] = T + DAY
    result = _features_14_16((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))
    assert result["linked_bad_acc_share"] == 0.0
    assert result["ip_previously_used_by_fraud"] == 0
    assert result["device_previously_used_by_fraud"] == 0
