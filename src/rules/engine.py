"""Движок правил: прогоняет правила из rules.py, первое сработавшее решает."""

from src.rules.rules import RULES, RuleResult

__all__ = ["RuleResult", "evaluate_rules"]


def evaluate_rules(features: dict) -> RuleResult:
    if not features:
        return RuleResult(reasons=[])
    for rule in RULES:
        result = rule(features)
        if result is not None and result.fired:
            return result
    return RuleResult(reasons=[])
