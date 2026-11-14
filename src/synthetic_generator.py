import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(n_samples=1000):
    """Генератор синтетических данных с разными схемами мошенничества"""
    np.random.seed(42)
    
    schemes = (
        ['normal'] * 500 + 
        ['serial_non_buyout'] * 100 + 
        ['substitution'] * 100 + 
        ['empty_package'] * 100 + 
        ['repeat_after_ban'] * 100 + 
        ['seller_boosting'] * 50 + 
        ['honest_similar'] * 50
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
        
        if scheme == 'serial_non_buyout':
            status = 'returned'
        elif scheme == 'substitution':
            status = 'returned'
            fault_side = 'client'
        elif scheme == 'empty_package':
            status = 'returned'
            fault_side = 'pvz'
        elif scheme == 'repeat_after_ban':
            bans.append({
                'ban_id': f"ban_{i}", 
                'account_id': aid, 
                'banned_at': created_at - timedelta(days=10), 
                'reason': 'fraud'
            })
        elif scheme == 'seller_boosting':
            status = 'bought'
            fault_side = 'seller'
        elif scheme == 'honest_similar':
            status = 'bought'
            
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
        
        ip_events.append({
            'event_id': f"ipe_{i}", 
            'account_id': aid, 
            'ip': f"192.168.1.{np.random.randint(1,10)}", 
            'event_time': order_time - timedelta(hours=1)
        })
        
        dev_events.append({
            'event_id': f"de_{i}", 
            'account_id': aid, 
            'device_hash': f"dev_{np.random.randint(1,5)}", 
            'event_time': order_time - timedelta(hours=1)
        })
        
        if scheme in ['empty_package', 'substitution']:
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