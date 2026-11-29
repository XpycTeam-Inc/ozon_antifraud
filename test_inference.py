import sys
import traceback
import pandas as pd

print("ТЕСТ ИНТЕРФЕЙСА ДЛЯ ML-ИНЖЕНЕРА")

try:
    print("\n1. Импортируем библиотеки...")
    from src.inference_interface import get_pit_features_for_inference
    from src.synthetic_generator import generate_synthetic_data
    print("Все импорты успешны")

    print("\n2. Генерируем тестовые данные...")
    accounts, orders, ip_events, dev_events, bans, pvz_cases = generate_synthetic_data(n_samples=1000)
    print(f"Сгенерировано: {len(accounts)} аккаунтов, {len(orders)} заказов")

    print("\n3. Берем первый заказ для теста...")
    test_order = orders.iloc[0]
    test_account_id = test_order['account_id']
    test_timestamp = test_order['created_at']
    test_product = test_order['product_id']
    
    # Получаем IP_HASH и device_hash для этого аккаунта
    acc_ip_events = ip_events[ip_events['account_id'] == test_account_id]
    test_ip_hash = acc_ip_events.iloc[0]['ip_hash'] if len(acc_ip_events) > 0 else 'hash_abc123'
    
    acc_dev_events = dev_events[dev_events['account_id'] == test_account_id]
    test_device = acc_dev_events.iloc[0]['device_hash'] if len(acc_dev_events) > 0 else 'dev_1'
    
    # Получаем схему (метку) для этого аккаунта
    acc_info = accounts[accounts['account_id'] == test_account_id].iloc[0]
    test_scheme = acc_info['scheme_type']
    
    print(f"   - order_id: {test_order['order_id']}")
    print(f"   - account_id: {test_account_id}")
    print(f"   - scheme_type: {test_scheme}")
    print(f"   - ip_hash: {test_ip_hash[:16]}...")  # Показываем первые 16 символов хэша
    print(f"   - device_hash: {test_device[:16]}...")

    print("\n4. Вызываем интерфейс get_pit_features_for_inference()...")
    result = get_pit_features_for_inference(
        account_id=test_account_id,
        order_timestamp=test_timestamp,
        ip_hash=test_ip_hash,        # <-- Теперь только хэш!
        device_hash=test_device,
        product_id=test_product,
        accounts_store=accounts,
        orders_store=orders,
        ip_events_store=ip_events,
        device_events_store=dev_events,
        bans_store=bans,
        pvz_cases_store=pvz_cases
    )
    print("Функция отработала успешно!")

    print("\n5. Результат работы интерфейса:")
    print("-" * 70)
    for key, value in result.items():
        if isinstance(value, float):
            print(f"   {key:30s} = {value:.4f}")
        else:
            print(f"   {key:30s} = {value}")

    print("\n6. Проверка типов признаков:")
    print("-" * 70)
    expected_types = {
        'acc_age_days': int,
        'linked_accounts_count': int,
        'linked_bad_acc_share': float,
        'own_bans_count': int,
        'linked_bans_count': int,
        'smoothed_buyout_share': float,
        'total_orders_hist': int,
        'is_product_rare': int,
    }
    
    all_ok = True
    for feature_name, expected_type in expected_types.items():
        if feature_name in result:
            actual_type = type(result[feature_name])
            is_ok = isinstance(result[feature_name], (int, float))
            status = "YES" if is_ok else "NO"
            print(f"   {status} {feature_name:30s} → {actual_type.__name__}")
            if not is_ok:
                all_ok = False
        else:
            print(f" {feature_name:30s} → ОТСУТСТВУЕТ!")
            all_ok = False

    print("\n" + "=" * 70)
    if all_ok:
        print("ТЕСТ ПРОЙДЕН УСПЕШНО! ИНТЕРФЕЙС ГОТОВ К ПЕРЕДАЧЕ!")
    else:
        print("ТЕСТ ПРОЙДЕН С ЗАМЕЧАНИЯМИ. ПРОВЕРЬ ТИПЫ ПРИЗНАКОВ.")
    print("=" * 70)
    print("\n Файлы для передачи ML-команде:")
    print("   - src/inference_interface.py")
    print("   - docs/FEATURE_CONTRACT.md")
    print("   - docs/example_payload.json")

except Exception as e:
    print("\n ПРОИЗОШЛА ОШИБКА:")
    print(f"Тип: {type(e).__name__}")
    print(f"Текст: {str(e)}")
    print("\nДетали:")
    traceback.print_exc()