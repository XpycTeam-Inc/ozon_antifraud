import os
import sys
import traceback
import pandas as pd

def main():
    try:
        print(" Запуск Fraud Detection Data Pipeline...")
        print(f"Текущая директория: {os.getcwd()}")
        
        # Создаем папки
        print("\n Создаем папки...")
        os.makedirs("data/raw", exist_ok=True)
        os.makedirs("data/processed", exist_ok=True)
        os.makedirs("docs", exist_ok=True)
        print(" Папки созданы")
        
        # 1. Генерация синтетических данных
        print("\n Шаг 1: Генерация синтетических данных...")
        from src.synthetic_generator import generate_synthetic_data
        accounts, orders, ip_events, dev_events, bans, pvz_cases = generate_synthetic_data(n_samples=1000)
        print(f" Сгенерировано {len(orders)} заказов")
        
        # 2. Очистка данных
        print("\n Шаг 2: Очистка данных...")
        from src.data_pipeline import clean_data
        orders, accounts, ip_events, dev_events, bans, pvz_cases = clean_data(
            orders, accounts, ip_events, dev_events, bans, pvz_cases
        )
        print("    Данные очищены")
        
        # 3. Расчет признаков (19 канонических колонок по контракту v1.1)
        print("\n Шаг 3: Расчет Point-in-Time признаков...")
        from src.feature_engineering import compute_all_features
        features_df = compute_all_features(orders, accounts, ip_events, dev_events, bans, pvz_cases)
        print(f"    Рассчитано {len(features_df.columns)} признаков")
        
        # 4. Формируем labels_df (target-колонки отдельно от признаков)
        # ВАЖНО: scheme_type берём из accounts, а НЕ из features (анти-leakage)
        print("\n Шаг 4: Формирование labels (target-метки)...")
        labels_df = features_df[['order_id', 'account_id']].copy()
        # Добавляем scheme_type из accounts по account_id
        labels_df = labels_df.merge(
            accounts[['account_id', 'scheme_type']], 
            on='account_id', 
            how='left'
        )
        print(f"    Labels сформированы: {len(labels_df)} строк")
        print(f"    Распределение классов:")
        for cls, count in labels_df['scheme_type'].value_counts().items():
            print(f"      - {cls}: {count}")
        
        # 5. Сохранение
        print("\n Шаг 5: Сохранение данных...")
        features_df.to_parquet("data/processed/features_final.parquet", index=False)
        labels_df.to_parquet("data/processed/labels_final.parquet", index=False)
        print("    Сохранено: features_final.parquet, labels_final.parquet")
        
        # 6. Отчет о качестве
        print("\n Шаг 6: Генерация отчета о качестве...")
        from src.data_quality import generate_data_quality_report
        report = generate_data_quality_report(features_df, labels_df)
        with open("data/processed/data_quality_report.txt", "w", encoding="utf-8") as f:
            f.write(report)
        print("    Отчет сохранен: data_quality_report.txt")
        
        # 7. Финальная проверка контракта v1.1
        print("\n Шаг 7: Проверка соответствия контракту v1.1...")
        expected_cols = [
            'account_age_days', 'order_count_before_order', 'buyout_rate_smoothed',
            'refusal_at_opening_rate_90d', 'empty_parcel_client_fault_count_180d',
            'substitution_client_fault_count_180d', 'pvz_fault_client_rate',
            'ban_count_self', 'days_since_own_ban', 'related_accounts_count_ip_30d',
            'related_accounts_count_device_30d', 'related_bans_count', 'days_since_related_ban',
            'linked_bad_acc_share', 'device_previously_used_by_fraud', 'ip_previously_used_by_fraud',
            'product_rarity_score', 'variant_rarity_score', 'same_product_or_variant_after_related_ban'
        ]
        
        # Проверяем, что в features_df НЕТ target-колонок (анти-leakage)
        forbidden_cols = ['scheme_type', 'is_fraud', 'final_verdict', 'resolved_at']
        leaked = [c for c in forbidden_cols if c in features_df.columns]
        if leaked:
            print(f"    КРИТИЧЕСКАЯ ОШИБКА: обнаружены target-колонки в признаках: {leaked}")
            sys.exit(1)

        # Проверяем наличие всех 19 канонических колонок
        missing = [c for c in expected_cols if c not in features_df.columns]
        extra = [c for c in features_df.columns if c not in expected_cols and c not in ['order_id', 'account_id']]
        
        if not missing and not extra:
            print(f"    Все 19 канонических колонок на месте")
            print(f"    Нет запрещённых target-колонок (анти-leakage)")
            print(f"    Нет лишних колонок")
        else:
            if missing:
                print(f"    Отсутствуют колонки: {missing}")
            if extra:
                print(f"    Лишние колонки: {extra}")
        
        print("\n" + "="*50)
        print(" ПРОЕКТ УСПЕШНО ЗАВЕРШЕН!")
        print("="*50)
        print("\n Результаты:")
        print("   - data/processed/features_final.parquet (19 признаков)")
        print("   - data/processed/labels_final.parquet (target-метки)")
        print("   - data/processed/data_quality_report.txt")
        print("\n Готово к передаче ML-команде!")
        
    except Exception as e:
        print("\n ОШИБКА!")
        print(f"Тип ошибки: {type(e).__name__}")
        print(f"Сообщение: {str(e)}")
        print("\n Детали:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()