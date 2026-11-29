import pandas as pd
import numpy as np

def calculate_pit_features(order_row, accounts, orders_hist, ip_events, dev_events, bans, pvz_cases):
    """Расчет Point-in-Time признаков без leakage (использует ip_hash)"""
    T = order_row['created_at']
    aid = order_row['account_id']
    features = {}
    
    # 1. Возраст аккаунта (дни)
    acc_created = accounts.loc[accounts['account_id'] == aid, 'created_at'].values[0]
    features['acc_age_days'] = (T - acc_created).days
    
    # 2. Связи по IP_HASH и Device_HASH (только события до T)
    # ВАЖНО: используем 'ip_hash', а не 'ip'
    ips = ip_events[(ip_events['account_id'] == aid) & (ip_events['event_time'] < T)]['ip_hash'].unique()
    devs = dev_events[(dev_events['account_id'] == aid) & (dev_events['event_time'] < T)]['device_hash'].unique()
    
    # Ищем все аккаунты, которые использовали эти же хэши до момента T
    linked_accs_ip = ip_events[(ip_events['ip_hash'].isin(ips)) & (ip_events['event_time'] < T)]['account_id'].unique()
    linked_accs_dev = dev_events[(dev_events['device_hash'].isin(devs)) & (dev_events['event_time'] < T)]['account_id'].unique()
    
    all_linked_accs = np.union1d(linked_accs_ip, linked_accs_dev)
    features['linked_accounts_count'] = max(0, len(all_linked_accs) - 1) # минус сам аккаунт
    
    # 3. Доля плохих связанных аккаунтов (имеют баны или fraud-схему)
    bad_linked = 0
    for linked_aid in all_linked_accs:
        has_ban = len(bans[(bans['account_id'] == linked_aid) & (bans['banned_at'] < T)]) > 0
        # Проверяем новые названия классов из контракта
        is_fraud = accounts.loc[accounts['account_id'] == linked_aid, 'scheme_type'].str.contains('fraud|repeat|refusal|parcel|empty|other', na=False).any()
        if has_ban or is_fraud:
            bad_linked += 1
            
    features['linked_bad_acc_share'] = bad_linked / len(all_linked_accs) if len(all_linked_accs) > 0 else 0.0
    
    # 4. Баны свои и связанные
    features['own_bans_count'] = len(bans[(bans['account_id'] == aid) & (bans['banned_at'] < T)])
    features['linked_bans_count'] = len(bans[(bans['account_id'].isin(all_linked_accs)) & (bans['banned_at'] < T)])
    
    # 5. История заказов и Доля выкупа (с учетом fault_side)
    hist_orders = orders_hist[(orders_hist['account_id'] == aid) & (orders_hist['created_at'] < T)].copy()
    features['total_orders_hist'] = len(hist_orders)
    
    if len(hist_orders) > 0:
        # Слияние с pvz_cases для исключения вины ПВЗ/продавца
        hist_orders = hist_orders.merge(pvz_cases[['order_id', 'fault_side']], on='order_id', how='left')
        hist_orders['fault_side'] = hist_orders['fault_side'].fillna('client')
        
        # Выкуп: статус 'bought' ИЛИ возврат по вине ПВЗ/продавца НЕ считается плохим исходом
        is_good_outcome = (hist_orders['status'] == 'bought') | (hist_orders['fault_side'].isin(['pvz', 'seller']))
        
        # Затухание старых событий (экспоненциальное, lambda=0.1)
        days_diff = (T - hist_orders['created_at']).dt.days
        weights = np.exp(-0.1 * days_diff)
        
        # Сглаженная доля выкупа (Bayesian smoothing + decay)
        weighted_good = (is_good_outcome * weights).sum()
        weighted_total = weights.sum()
        features['smoothed_buyout_share'] = (weighted_good + 1) / (weighted_total + 2) # Laplace smoothing
    else:
        features['smoothed_buyout_share'] = 0.5
        
    # 6. Редкость товара (заглушка, пока нет таблицы products)
    features['is_product_rare'] = 0
    
    return features

def compute_all_features(orders, accounts, ip_events, dev_events, bans, pvz_cases):
    """Вычисление признаков для всех заказов (для оффлайн обучения)"""
    features_list = []
    
    for idx, order_row in orders.iterrows():
        features = calculate_pit_features(
            order_row, accounts, orders, ip_events, dev_events, bans, pvz_cases
        )
        features['order_id'] = order_row['order_id']
        features['account_id'] = order_row['account_id']
        features['scheme_type'] = accounts.loc[accounts['account_id'] == order_row['account_id'], 'scheme_type'].values[0]
        features_list.append(features)
    
    return pd.DataFrame(features_list)