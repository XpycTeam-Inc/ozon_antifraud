import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import hashlib

def generate_synthetic_data(n_samples=1000):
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
    
    for i, scheme in enumerate(schemes):
        aid = f"acc_{i}"
        created_at = datetime(2026, 1, 1) + timedelta(days=np.random.randint(0, 300))
        accounts.append({
            'account_id': aid, 
            'created_at': created_at, 
            'scheme_type': scheme
        })
        
        order_time = created_at + timedelta(days=np.random.randint(1, 50))
        oid = f"ord_{i}"
        
        status = 'bought'
        fault_side = 'client'
        
        if scheme == 'serial_refusal_nonbuyout':
            status = 'returned'
        elif scheme == 'parcel_substitution':
            status = 'returned'
            fault_side = 'client'
        elif scheme == 'empty_parcel':
            status = 'returned'
            fault_side = 'pvz' # Важно: вина ПВЗ, не снижает траст клиента
        elif scheme == 'repeat_after_ban':
            bans.append({
                'ban_id': f"ban_{i}", 
                'account_id': aid, 
                'banned_at': created_at - timedelta(days=10), 
                'reason': 'fraud',
                'is_active': True
            })
        elif scheme == 'other_fraud':
            status = 'returned'
            fault_side = 'seller'
            
        orders.append({
            'order_id': oid, 
            'account_id': aid, 
            'created_at': order_time,
            'product_id': f"prod_{np.random.randint(1,100)}", 
            'variant_id': f"var_{np.random.randint(1,500)}",
            'pvz_id': f"pvz_{np.random.randint(1,50)}", 
            'seller_id': f"sel_{np.random.randint(1,20)}",
            'status': status
        })
        
        # ГЕНЕРИРУЕМ ТОЛЬКО ХЭШИ (ip_hash, device_hash), raw-данные запрещены контрактом
        raw_ip = f"192.168.1.{np.random.randint(1,255)}"
        ip_hash = hashlib.sha256(raw_ip.encode()).hexdigest()[:16]
        
        raw_dev = f"dev_{np.random.randint(1,1000)}"
        dev_hash = hashlib.sha256(raw_dev.encode()).hexdigest()[:16]
        
        ip_events.append({
            'event_id': f"ipe_{i}", 
            'account_id': aid, 
            'ip_hash': ip_hash, 
            'event_time': order_time - timedelta(hours=1)
        })
        
        dev_events.append({
            'event_id': f"de_{i}", 
            'account_id': aid, 
            'device_hash': dev_hash, 
            'event_time': order_time - timedelta(hours=1)
        })
        
        if scheme in ['empty_parcel', 'parcel_substitution']:
            pvz_cases.append({
                'case_id': f"case_{i}", 
                'order_id': oid, 
                'pvz_id': f"pvz_{np.random.randint(1,50)}", 
                'fault_side': fault_side, 
                'created_at': order_time + timedelta(days=3)
            })

    return (
        pd.DataFrame(accounts), 
        pd.DataFrame(orders), 
        pd.DataFrame(ip_events), 
        pd.DataFrame(dev_events), 
        pd.DataFrame(bans), 
        pd.DataFrame(pvz_cases)
    )