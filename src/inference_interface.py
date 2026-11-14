import pandas as pd
from typing import Dict, Any

def get_pit_features_for_inference(
    account_id: str,
    order_timestamp: pd.Timestamp,
    ip: str,
    device_hash: str,
    product_id: str,
    # Контекстные датафреймы (подгружаются из Feature Store или Parquet)
    accounts_store: pd.DataFrame,
    orders_store: pd.DataFrame,
    ip_events_store: pd.DataFrame,
    device_events_store: pd.DataFrame,
    bans_store: pd.DataFrame,
    pvz_cases_store: pd.DataFrame
) -> Dict[str, Any]:
    """
    Возвращает словарь признаков для одного заказа строго на момент order_timestamp.
    
    Args:
        account_id: ID аккаунта
        order_timestamp: Момент заказа (якорь для Point-in-Time)
        ip: IP адрес
        device_hash: Хеш устройства
        product_id: ID товара
        accounts_store: Датафрейм аккаунтов
        orders_store: Датафрейм заказов
        ip_events_store: Датафрейм IP событий
        device_events_store: Датафрейм device событий
        bans_store: Датафрейм банов
        pvz_cases_store: Датафрейм кейсов ПВЗ
    
    Returns:
        Словарь с признаками для модели
    
    Version: v1.2.0-pit-strict
    """
    from .feature_engineering import calculate_pit_features
    
    # Создаем mock order_row для совместимости с calculate_pit_features
    order_row = pd.Series({
        'account_id': account_id,
        'created_at': order_timestamp,
        'product_id': product_id,
        'is_rare': 0  # Заглушка, в реальности из products
    })
    
    # Объединяем события
    ip_events = ip_events_store[ip_events_store['account_id'] == account_id].copy()
    device_events = device_events_store[device_events_store['account_id'] == account_id].copy()
    
    # Добавляем текущий IP и device
    ip_events = pd.concat([
        ip_events,
        pd.DataFrame([{
            'account_id': account_id,
            'ip': ip,
            'event_time': order_timestamp
        }])
    ], ignore_index=True)
    
    device_events = pd.concat([
        device_events,
        pd.DataFrame([{
            'account_id': account_id,
            'device_hash': device_hash,
            'event_time': order_timestamp
        }])
    ], ignore_index=True)
    
    # Рассчитываем признаки
    features = calculate_pit_features(
        order_row,
        accounts_store,
        orders_store,
        ip_events,
        device_events,
        bans_store,
        pvz_cases_store
    )
    
    return features