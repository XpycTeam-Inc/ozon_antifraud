import pandas as pd
from src.inference_interface import get_pit_features_for_inference
from src.synthetic_generator import generate_synthetic_data

print(" ТЕСТ ИНТЕРФЕЙСА (Feature Contract v1.1)")

try:
    print("\n1. Генерация данных...")
    accounts, orders, ip_events, dev_events, bans, pvz_cases = generate_synthetic_data(n_samples=500)
    print(f" Сгенерировано: {len(orders)} заказов")

    print("\n2. Выбор тестового заказа...")
    test_order = orders.iloc[0]
    test_account_id = test_order['account_id']
    test_timestamp = test_order['created_at']
    
    acc_ip = ip_events[ip_events['account_id'] == test_account_id].iloc[0]['ip_hash']
    acc_dev = dev_events[dev_events['account_id'] == test_account_id].iloc[0]['device_hash']
    
    print(f"   - account_id: {test_account_id}")
    print(f"   - scheme_type: {accounts[accounts['account_id']==test_account_id]['scheme_type'].values[0]}")

    print("\n3. Вызов get_pit_features_for_inference()...")
    result = get_pit_features_for_inference(
        account_id=test_account_id,
        order_timestamp=test_timestamp,
        ip_hash=acc_ip,
        device_hash=acc_dev,
        product_id=test_order['product_id'],
        accounts_store=accounts,
        orders_store=orders,
        ip_events_store=ip_events,
        device_events_store=dev_events,
        bans_store=bans,
        pvz_cases_store=pvz_cases
    )
    print("Функция отработала успешно!")

    print("\n4. Проверка 19 канонических колонок:")
    print("-" * 70)
    expected_cols = [
        'account_age_days', 'order_count_before_order', 'buyout_rate_smoothed',
        'refusal_at_opening_rate_90d', 'empty_parcel_client_fault_count_180d',
        'substitution_client_fault_count_180d', 'pvz_fault_client_rate',
        'ban_count_self', 'days_since_own_ban', 'related_accounts_count_ip_30d',
        'related_accounts_count_device_30d', 'related_bans_count', 'days_since_related_ban',
        'linked_bad_acc_share', 'device_previously_used_by_fraud', 'ip_previously_used_by_fraud',
        'product_rarity_score', 'variant_rarity_score', 'same_product_or_variant_after_related_ban'
    ]
    
    all_ok = True
    for col in expected_cols:
        if col in result:
            val = result[col]
            # Проверка sentinel для дней
            if 'days_since' in col and val == 9999.0:
                print(f"    {col:45s} = {val} (Sentinel OK)")
            else:
                print(f"    {col:45s} = {val}")
        else:
            print(f"    {col:45s} = ОТСУТСТВУЕТ!")
            all_ok = False

    print("\n" + "=" * 70)
    if all_ok and len(result) == 19:
        print(" ТЕСТ ПРОЙДЕН! 19/19 колонок соответствуют контракту v1.1")
    else:
        print(f" ОШИБКА: Ожидалось 19 колонок, получено {len(result)}")
    print("=" * 70)

except Exception as e:
    print(f"\n ОШИБКА: {type(e).__name__}: {str(e)}")