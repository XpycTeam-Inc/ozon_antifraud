import pandas as pd
import numpy as np

def calculate_pit_features(order_row, accounts, orders_hist, ip_events, dev_events, bans, pvz_cases):
    """Расчёт 19 признаков строго по Feature Contract v1.1"""
    T = order_row['created_at']
    aid = order_row['account_id']
    pid = order_row['product_id']
    vid = order_row.get('variant_id', pid)
    
    features = {}
    
    # 1. account_age_days
    acc_created = accounts.loc[accounts['account_id'] == aid, 'created_at'].values[0]
    features['account_age_days'] = int((T - acc_created).days)
    
    # Фильтр истории заказов строго до T (Point-in-Time)
    hist_orders = orders_hist[(orders_hist['account_id'] == aid) & (orders_hist['created_at'] < T)].copy()
    
    # 2. order_count_before_order
    features['order_count_before_order'] = len(hist_orders)
    
    # 3. buyout_rate_smoothed (учёт fault_side)
    if len(hist_orders) > 0:
        hist_with_cases = hist_orders.merge(pvz_cases[['order_id', 'fault_side']], on='order_id', how='left')
        hist_with_cases['fault_side'] = hist_with_cases['fault_side'].fillna('client')
        # Хороший исход: выкуп ИЛИ вина не клиента
        is_good = (hist_with_cases['status'] == 'bought') | (~hist_with_cases['fault_side'].isin(['client']))
        # Сглаживание Лапласа
        features['buyout_rate_smoothed'] = float((is_good.sum() + 1) / (len(hist_with_cases) + 2))
    else:
        features['buyout_rate_smoothed'] = 0.5
        
    # 4, 5, 6, 7. PVZ-кейсы (строго до T)
    # Теперь кейсы открываются ДО следующего заказа, поэтому попадают в PIT-окно
    hist_cases = pvz_cases[(pvz_cases['order_id'].isin(hist_orders['order_id'])) & (pvz_cases['opened_at'] < T)].copy()
    
    total_cases = len(hist_cases)
    client_cases = len(hist_cases[hist_cases['fault_side'] == 'client'])
    refusal_cases = len(hist_cases[hist_cases['case_type'] == 'refusal'])
    
    # 4. refusal_at_opening_rate_90d
    T_90 = T - pd.Timedelta(days=90)
    hist_cases_90d = hist_cases[hist_cases['opened_at'] >= T_90]
    attempts_90d = len(hist_orders[hist_orders['created_at'] >= T_90])
    refusals_90d = len(hist_cases_90d[hist_cases_90d['case_type'] == 'refusal'])
    features['refusal_at_opening_rate_90d'] = float(refusals_90d / attempts_90d) if attempts_90d > 0 else 0.0
    
    # 5. empty_parcel_client_fault_count_180d
    T_180 = T - pd.Timedelta(days=180)
    hist_cases_180d = hist_cases[hist_cases['opened_at'] >= T_180]
    features['empty_parcel_client_fault_count_180d'] = len(hist_cases_180d[(hist_cases_180d['case_type'] == 'empty_parcel') & (hist_cases_180d['fault_side'] == 'client')])
    
    # 6. substitution_client_fault_count_180d
    features['substitution_client_fault_count_180d'] = len(hist_cases_180d[(hist_cases_180d['case_type'] == 'substitution') & (hist_cases_180d['fault_side'] == 'client')])
    
    # 7. pvz_fault_client_rate
    features['pvz_fault_client_rate'] = float(client_cases / total_cases) if total_cases > 0 else 0.0
    
    # 8, 9. Собственные баны
    self_bans = bans[(bans['account_id'] == aid) & (bans['banned_at'] < T)]
    features['ban_count_self'] = len(self_bans)
    if len(self_bans) > 0:
        features['days_since_own_ban'] = float((T - self_bans['banned_at'].max()).days)
    else:
        features['days_since_own_ban'] = 9999.0 # Sentinel
        
    # 10, 11. Связанные аккаунты (окно 30 дней)
    T_30 = T - pd.Timedelta(days=30)
    my_ips = ip_events[(ip_events['account_id'] == aid) & (ip_events['event_time'] >= T_30) & (ip_events['event_time'] < T)]['ip_hash'].unique()
    my_devs = dev_events[(dev_events['account_id'] == aid) & (dev_events['event_time'] >= T_30) & (dev_events['event_time'] < T)]['device_hash'].unique()
    
    linked_ip = ip_events[(ip_events['ip_hash'].isin(my_ips)) & (ip_events['event_time'] >= T_30) & (ip_events['event_time'] < T)]['account_id'].unique()
    linked_dev = dev_events[(dev_events['device_hash'].isin(my_devs)) & (dev_events['event_time'] >= T_30) & (dev_events['event_time'] < T)]['account_id'].unique()
    
    features['related_accounts_count_ip_30d'] = max(0, len(linked_ip) - 1)
    features['related_accounts_count_device_30d'] = max(0, len(linked_dev) - 1)

    all_linked = np.union1d(linked_ip, linked_dev)
    
    # 12, 13. Баны связанных аккаунтов
    rel_bans = bans[(bans['account_id'].isin(all_linked)) & (bans['banned_at'] < T)]
    features['related_bans_count'] = len(rel_bans)
    if len(rel_bans) > 0:
        features['days_since_related_ban'] = float((T - rel_bans['banned_at'].max()).days)
    else:
        features['days_since_related_ban'] = 9999.0 # Sentinel
        
    # 14. linked_bad_acc_share (только по банам, без scheme_type)
    bad_count = 0
    for l_aid in all_linked:
        has_ban = len(bans[(bans['account_id'] == l_aid) & (bans['banned_at'] < T)]) > 0
        if has_ban:
            bad_count += 1
    features['linked_bad_acc_share'] = float(bad_count / len(all_linked)) if len(all_linked) > 0 else 0.0

    # 15, 16. Флаги: устройство/IP ранее использовались фродом (только по банам)
    banned_accounts = bans[bans['banned_at'] < T]['account_id'].unique()
    fraud_ips = ip_events[(ip_events['account_id'].isin(banned_accounts)) & (ip_events['event_time'] < T)]['ip_hash'].unique()
    fraud_devs = dev_events[(dev_events['account_id'].isin(banned_accounts)) & (dev_events['event_time'] < T)]['device_hash'].unique()

    features['ip_previously_used_by_fraud'] = 1 if len(set(my_ips) & set(fraud_ips)) > 0 else 0
    features['device_previously_used_by_fraud'] = 1 if len(set(my_devs) & set(fraud_devs)) > 0 else 0
    
    # 17, 18. Редкость товара (считаем по реальной частоте в истории)
    total_orders_before_T = len(orders_hist[orders_hist['created_at'] < T])
    if total_orders_before_T > 0:
        product_freq = len(orders_hist[(orders_hist['product_id'] == pid) & (orders_hist['created_at'] < T)]) / total_orders_before_T
        variant_freq = len(orders_hist[(orders_hist['variant_id'] == vid) & (orders_hist['created_at'] < T)]) / total_orders_before_T
        features['product_rarity_score'] = float(1 - product_freq)
        features['variant_rarity_score'] = float(1 - variant_freq)
    else:
        features['product_rarity_score'] = 0.5
        features['variant_rarity_score'] = 0.5
    
    # 19. same_product_or_variant_after_related_ban
    banned_linked = [l_aid for l_aid in all_linked if len(bans[(bans['account_id'] == l_aid) & (bans['banned_at'] < T)]) > 0]
    if len(banned_linked) > 0:
        linked_orders = orders_hist[(orders_hist['account_id'].isin(banned_linked)) & (orders_hist['created_at'] < T)]
        match = len(linked_orders[(linked_orders['product_id'] == pid) | (linked_orders['variant_id'] == vid)]) > 0
        features['same_product_or_variant_after_related_ban'] = 1 if match else 0
    else:
        features['same_product_or_variant_after_related_ban'] = 0
        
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
        features_list.append(features)
    
    return pd.DataFrame(features_list)

# 19 канонических признаков из Feature Contract v1.1
FEATURE_COLUMNS = [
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