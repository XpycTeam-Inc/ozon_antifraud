"""Бизнес-правила поверх признаков Feature Contract v1.1.

Каждое правило — функция features -> RuleResult | None: None значит
«не сработало», RuleResult с fired=True — «сработало, заказ в review».
"""

from dataclasses import dataclass, field

from src.api.schemas import Decision, Priority, Source


@dataclass
class RuleResult:
    fired: bool = False
    decision: Decision = Decision.PASS
    source: Source = Source.NONE
    priority: Priority = Priority.NONE
    scheme_type: str | None = None
    reasons: list[dict] = field(default_factory=list)


def check_repeat_after_ban(features: dict) -> RuleResult | None:
    """Новый аккаунт после бана связанного: молодой, бан свежий, тот же ip/device и товар."""
    reasons = []

    related_bans = features.get("related_bans_count", 0)
    if not related_bans > 0:
        return None
    reasons.append({
        "feature": "related_bans_count",
        "value": related_bans,
        "norm": "обычно 0",
        "explanation": "У связанных аккаунтов есть баны",
    })

    # Sentinel 9999 = банов не было, это условие всё равно не выполнит.
    days_since_related = features.get("days_since_related_ban", 9999)
    if not days_since_related <= 30:
        return None
    reasons.append({
        "feature": "days_since_related_ban",
        "value": days_since_related,
        "norm": "обычно > 90",
        "explanation": "Недавний бан связанного аккаунта",
    })

    account_age = features.get("account_age_days", 999)
    if not account_age < 7:
        return None
    reasons.append({
        "feature": "account_age_days",
        "value": account_age,
        "norm": "обычно > 30",
        "explanation": "Новый аккаунт сразу после бана связанного",
    })

    linked_reason = None
    if features.get("ip_previously_used_by_fraud", 0) == 1:
        linked_reason = {
            "feature": "ip_previously_used_by_fraud",
            "value": 1,
            "norm": "обычно 0",
            "explanation": "IP ранее использовался забаненным аккаунтом",
        }
    if features.get("device_previously_used_by_fraud", 0) == 1:
        linked_reason = {
            "feature": "device_previously_used_by_fraud",
            "value": 1,
            "norm": "обычно 0",
            "explanation": "Устройство ранее использовалось забаненным аккаунтом",
        }
    if linked_reason is None:
        return None
    reasons.append(linked_reason)

    if features.get("same_product_or_variant_after_related_ban", 0) != 1:
        return None
    reasons.append({
        "feature": "same_product_or_variant_after_related_ban",
        "value": 1,
        "norm": "обычно 0",
        "explanation": "Тот же товар/вариант, что заказывал забаненный связанный аккаунт",
    })

    return RuleResult(
        fired=True,
        decision=Decision.REVIEW,
        source=Source.RULES,
        priority=Priority.HIGH,
        scheme_type="repeat_after_ban",
        reasons=reasons,
    )


RULES = [check_repeat_after_ban]
