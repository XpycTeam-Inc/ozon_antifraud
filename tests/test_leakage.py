"""PIT-проверки признаков 14-16: статус плохого аккаунта — только по банам до T.

Регрессия на старую утечку: раньше эти признаки читали accounts['scheme_type'],
то есть целевую метку без временной метки. Поэтому у забаненного аккаунта
в фикстуре scheme_type='normal', а у чистого без банов — 'other_fraud':
если признаки снова начнут смотреть в scheme_type, тесты упадут.
"""

import pandas as pd
import pytest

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


def _fault_tables():
    accounts = pd.DataFrame(
        [{"account_id": "acc_cur", "created_at": T - 200 * DAY, "scheme_type": "normal"}]
    )
    orders = pd.DataFrame(
        [
            {"order_id": "ord_hist_1", "account_id": "acc_cur", "created_at": T - 40 * DAY,
             "product_id": "prod_1", "variant_id": "var_1", "status": "returned"},
            {"order_id": "ord_hist_2", "account_id": "acc_cur", "created_at": T - 30 * DAY,
             "product_id": "prod_1", "variant_id": "var_1", "status": "returned"},
            {"order_id": "ord_hist_3", "account_id": "acc_cur", "created_at": T - 20 * DAY,
             "product_id": "prod_2", "variant_id": "var_2", "status": "bought"},
            {"order_id": "ord_hist_4", "account_id": "acc_cur", "created_at": T - 15 * DAY,
             "product_id": "prod_2", "variant_id": "var_2", "status": "returned"},
            {"order_id": "ord_cur", "account_id": "acc_cur", "created_at": T,
             "product_id": "prod_1", "variant_id": "var_1", "status": "bought"},
        ]
    )
    ip_events = pd.DataFrame(
        [{"account_id": "acc_cur", "ip_hash": "ip_1", "event_time": T - 50 * DAY}]
    )
    dev_events = pd.DataFrame(
        [{"account_id": "acc_cur", "device_hash": "dev_1", "event_time": T - 50 * DAY}]
    )
    bans = pd.DataFrame(columns=["account_id", "banned_at"])
    pvz_cases = pd.DataFrame(
        [
            {"order_id": "ord_hist_1", "case_type": "empty_parcel", "fault_side": "client",
             "opened_at": T - 35 * DAY},
            {"order_id": "ord_hist_2", "case_type": "empty_parcel", "fault_side": "pvz",
             "opened_at": T - 25 * DAY},
            {"order_id": "ord_hist_3", "case_type": "refusal", "fault_side": "client",
             "opened_at": T - 18 * DAY},
            {"order_id": "ord_hist_4", "case_type": "substitution", "fault_side": "seller",
             "opened_at": T - 10 * DAY},
        ]
    )
    return accounts, orders, ip_events, dev_events, bans, pvz_cases, orders.iloc[-1]


def _all_features(tables):
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = tables
    return calculate_pit_features(
        order_row, accounts, orders, ip_events, dev_events, bans, pvz_cases
    )


def test_fault_side_pvz_and_seller_do_not_hurt_client_history():
    features = _all_features(_fault_tables())
    # Клиентский только ord_hist_1: пустая посылка по вине ПВЗ не считается,
    # подмена по вине продавца — тоже не клиентская.
    assert features["empty_parcel_client_fault_count_180d"] == 1
    assert features["substitution_client_fault_count_180d"] == 0
    # Клиентских кейсов 2 из 4 (ord_hist_1 и ord_hist_3).
    assert features["pvz_fault_client_rate"] == pytest.approx(2 / 4)
    # Хорошие исходы: покупка ord_hist_3 + возвраты не по вине клиента (ord_hist_2, ord_hist_4).
    assert features["buyout_rate_smoothed"] == pytest.approx(4 / 6)
    # Отказы за 90 дней: один клиентский отказ из четырёх попыток.
    assert features["refusal_at_opening_rate_90d"] == pytest.approx(1 / 4)


def test_future_events_of_all_kinds_do_not_change_any_feature():
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = _fault_tables()
    base = _all_features((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))

    orders = pd.concat([orders, pd.DataFrame([{
        "order_id": "ord_future", "account_id": "acc_cur", "created_at": T + 3 * DAY,
        "product_id": "prod_1", "variant_id": "var_1", "status": "bought",
    }])], ignore_index=True)
    bans = pd.concat([bans, pd.DataFrame([{
        "account_id": "acc_cur", "banned_at": T + DAY,
    }])], ignore_index=True)
    ip_events = pd.concat([ip_events, pd.DataFrame([{
        "account_id": "acc_cur", "ip_hash": "ip_new", "event_time": T + DAY,
    }])], ignore_index=True)
    dev_events = pd.concat([dev_events, pd.DataFrame([{
        "account_id": "acc_cur", "device_hash": "dev_new", "event_time": T + DAY,
    }])], ignore_index=True)
    pvz_cases = pd.concat([pvz_cases, pd.DataFrame([
        {"order_id": "ord_future", "case_type": "refusal", "fault_side": "client",
         "opened_at": T + 4 * DAY},
        {"order_id": "ord_cur", "case_type": "refusal", "fault_side": "client",
         "opened_at": T + 2 * DAY},
    ])], ignore_index=True)

    mutated = _all_features((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))
    assert mutated == base


@pytest.mark.xfail(
    strict=True,
    reason=(
        "buyout_rate_smoothed подмешивает fault_side из pvz_cases без фильтра "
        "opened_at < T (см. docs/data_dictionary.md, примечания к признаку 3)"
    ),
)
def test_future_case_for_hist_order_does_not_change_buyout():
    accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row = _fault_tables()
    pvz_cases = pvz_cases[pvz_cases["order_id"] != "ord_hist_1"].reset_index(drop=True)
    base = _all_features((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))

    # Кейс по историческому возврату открывается уже после текущего заказа T:
    # по PIT он не должен влиять на buyout_rate_smoothed текущего заказа.
    pvz_cases = pd.concat([pvz_cases, pd.DataFrame([{
        "order_id": "ord_hist_1", "case_type": "empty_parcel", "fault_side": "pvz",
        "opened_at": T + 3 * DAY,
    }])], ignore_index=True)
    mutated = _all_features((accounts, orders, ip_events, dev_events, bans, pvz_cases, order_row))
    assert mutated["buyout_rate_smoothed"] == base["buyout_rate_smoothed"]
