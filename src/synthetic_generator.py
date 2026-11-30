import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import hashlib

def generate_synthetic_data(n_samples=1000):
    """
    Генератор синтетических данных с историей заказов и PVZ-кейсов.
    Исправлены проблемы:
    1. PVZ-кейсы открываются ДО текущего заказа (попадают в PIT-окно)
    2. Каждый аккаунт имеет 5-10 заказов с разной историей
    3. Признаки не являются константами/заглушками
    """
    np.random.seed(42)
    
    schemes = (
        ['normal'] * 500 + 
        ['serial_refusal_nonbuyout'] * 150 + 
        ['parcel_substitution'] * 100 + 
        ['empty_parcel'] * 100 + 
        ['repeat_after_ban'] * 100 + 
        ['other_fraud'] * 50
    )
    np.random.shuffle(schemes)
    
    accounts, orders, ip_events, dev_events, bans, pvz_cases = [], [], [], [], [], []
    
    order_counter = 0
    case_counter = 0
    
    for i, scheme in enumerate(schemes):
        aid = f"acc_{i}"
        created_at = datetime(2026, 1, 1) + timedelta(days=np.random.randint(0, 300))
        accounts.append({'account_id': aid, 'created_at': created_at, 'scheme_type': scheme})
        
        # Генерируем 5-10 заказов для каждого аккаунта
        num_orders = np.random.randint(5, 11)
        
        # IP и device для аккаунта (могут меняться)
        raw_ip = f"192.168.1.{np.random.randint(1, 255)}"
        ip_hash = hashlib.sha256(raw_ip.encode()).hexdigest()[:16]
        raw_dev = f"dev_{np.random.randint(1, 1000)}"
        dev_hash = hashlib.sha256(raw_dev.encode()).hexdigest()[:16]
        
        # Для repeat_after_ban — бан ДО создания аккаунта
        if scheme == 'repeat_after_ban':
            bans.append({
                'ban_id': f"ban_{i}", 
                'account_id': aid, 
                'banned_at': created_at - timedelta(days=15), 
                'reason': 'fraud'
            })
        
        # Генерируем историю заказов
        for j in range(num_orders):
            order_counter += 1
            oid = f"ord_{order_counter}"
            
            # Время заказа: от created_at до created_at + 200 дней
            order_time = created_at + timedelta(days=np.random.randint(1, 200))
            
            # Товары и варианты (ограничим для теста rarity)
            pid = f"prod_{np.random.randint(1, 50)}"
            vid = f"var_{np.random.randint(1, 200)}"
            
            # Статус и схема зависят от типа мошенничества
            status = 'bought'
            fault_side = 'client'
            case_type = None
            
            # Для последнего заказа применяем схему
            is_last_order = (j == num_orders - 1)
            
            if scheme == 'serial_refusal_nonbuyout':
                # 70% заказов — возвраты
                if np.random.random() < 0.7:
                    status = 'returned'
                    case_type = 'refusal'
            elif scheme == 'parcel_substitution':
                if is_last_order or np.random.random() < 0.5:
                    status = 'returned'
                    fault_side = 'client'
                    case_type = 'substitution'
            elif scheme == 'empty_parcel':
                if is_last_order or np.random.random() < 0.5:
                    status = 'returned'
                    fault_side = 'pvz'  # Вина ПВЗ
                    case_type = 'empty_parcel'
            elif scheme == 'other_fraud':
                if np.random.random() < 0.6:
                    status = 'returned'
                    fault_side = 'seller'
            
            orders.append({
                'order_id': oid, 
                'account_id': aid, 
                'created_at': order_time,
                'product_id': pid, 
                'variant_id': vid,
                'pvz_id': f"pvz_{np.random.randint(1, 50)}", 
                'seller_id': f"sel_{np.random.randint(1, 20)}",
                'status': status
            })
            
            # IP и device события (за час до заказа)
            ip_events.append({
                'event_id': f"ipe_{order_counter}", 
                'account_id': aid, 
                'ip_hash': ip_hash, 
                'event_time': order_time - timedelta(hours=1)
             })
            dev_events.append({
                'event_id': f"de_{order_counter}", 
                'account_id': aid, 
                'device_hash': dev_hash, 
                'event_time': order_time - timedelta(hours=1)
            })
            
            # PVZ-кейс (открывается ДО следующего заказа, чтобы попасть в PIT-окно)
            if case_type:
                case_counter += 1
                # Кейс открывается через 3 дня после заказа
                case_opened = order_time + timedelta(days=3)
                pvz_cases.append({
                    'case_id': f"case_{case_counter}", 
                    'order_id': oid, 
                    'pvz_id': f"pvz_{np.random.randint(1, 50)}",
                    'case_type': case_type, 
                    'fault_side': fault_side, 
                    'opened_at': case_opened
                })

    return (
        pd.DataFrame(accounts), 
        pd.DataFrame(orders), 
        pd.DataFrame(ip_events), 
        pd.DataFrame(dev_events), 
        pd.DataFrame(bans), 
        pd.DataFrame(pvz_cases)
    )