import pandas as pd
import numpy as np

def clean_data(orders, accounts, events_ip, events_dev, bans, pvz_cases):
    """Очистка данных: дубли, пропуски, типы"""
    # Дубликаты
    orders = orders.drop_duplicates(subset=['order_id'])
    accounts = accounts.drop_duplicates(subset=['account_id'])
    
    # Пропуски
    events_ip['ip'] = events_ip['ip'].fillna('UNKNOWN')
    events_dev['device_hash'] = events_dev['device_hash'].fillna('UNKNOWN')
    
    # Типы данных
    date_cols = ['created_at', 'event_time', 'banned_at']
    for df in [orders, accounts, events_ip, events_dev, bans, pvz_cases]:
        for col in [c for c in date_cols if c in df.columns]:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            
    return orders, accounts, events_ip, events_dev, bans, pvz_cases