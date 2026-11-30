from src.api.schemas import Priority, Decision, Source
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class RuleResult:
    fired: bool = False
    decision: Decision = Decision.PASS
    source: Source = Source.NONE
    priority: Priority = Priority.NONE
    scheme_type: Optional[str] = None
    reasons: List[dict] = None

def evaluate_rules(features: dict) -> RuleResult:
    if not features:
        return RuleResult(reasons=[])
    has_ban = features.get("has_prior_ban", False)
    account_age = features.get("account_age_days", 999)
    same_ip = features.get("same_ip_as_banned", False)
    
    if has_ban and account_age < 7 and same_ip:
        return RuleResult(
            fired=True, decision=Decision.REVIEW, source=Source.RULES,
            priority=Priority.HIGH, scheme_type="repeat_after_ban",
            reasons=[{"feature": "has_prior_ban & same_ip", "value": True, "norm": "обычно False", "explanation": "Совпадение IP с забаненным аккаунтом"}]
        )
    return RuleResult(reasons=[])