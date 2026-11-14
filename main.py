import os
import pandas as pd
from src.synthetic_generator import generate_synthetic_data
from src.data_pipeline import clean_data
from src.feature_engineering import compute_all_features
from src.data_quality import generate_data_quality_report

def main():
    print(" Запуск Fraud Detection Data Pipeline...")
    
    # Создаем папки
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    
    # 1. Генерация синтетических данных
    print("\n Шаг 1: Генерация синтетических данных...")
    accounts, orders, ip_events, dev_events, bans, pvz_cases = generate_synthetic_data(n_samples=1000)
    print(f"    Сгенерировано {len(orders)} заказов")
    
    # 2. Очистка данных
    print("\n Шаг 2: Очистка данных...")
    orders, accounts, ip_events, dev_events, bans, pvz_cases = clean_data(
        orders, accounts, ip_events, dev_events, bans, pvz_cases
    )
    print("    Данные очищены")
    
    # 3. Расчет признаков
    print("\n Шаг 3: Расчет Point-in-Time признаков...")
    features_df = compute_all_features(orders, accounts, ip_events, dev_events, bans, pvz_cases)
    print(f"    Рассчитано {len(features_df.columns)} признаков")
    
    # 4. Разделение на features и labels
    labels_df = features_df[['order_id', 'account_id', 'scheme_type']].copy()
    features_df = features_df.drop(columns=['scheme_type'])
    
    # 5. Сохранение
    print("\n Шаг 4: Сохранение данных...")
    features_df.to_parquet("data/processed/features_final.parquet", index=False)
    labels_df.to_parquet("data/processed/labels_final.parquet", index=False)
    print("    Сохранено: features_final.parquet, labels_final.parquet")
    
    # 6. Отчет о качестве
    print("\n Шаг 5: Генерация отчета о качестве...")
    report = generate_data_quality_report(features_df, labels_df)
    with open("data/processed/data_quality_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("    Отчет сохранен: data_quality_report.txt")
    

    print(" ПРОЕКТ УСПЕШНО ЗАВЕРШЕН!")

    print("\n Результаты:")
    print("   - data/processed/features_final.parquet")
    print("   - data/processed/labels_final.parquet")
    print("   - data/processed/data_quality_report.txt")

if __name__ == "__main__":
    main()