import pytest

from src.api.schemas import Decision, Priority, Source
from src.rules.engine import RuleResult, evaluate_rules


def firing_features() -> dict:
    return {
        "related_bans_count": 2,
        "days_since_related_ban": 10.0,
        "account_age_days": 3,
        "ip_previously_used_by_fraud": 1,
        "device_previously_used_by_fraud": 0,
        "same_product_or_variant_after_related_ban": 1,
    }


def test_repeat_after_ban_fires_on_contract_v11_fields():
    result = evaluate_rules(firing_features())
    assert result.fired
    assert result.decision == Decision.REVIEW
    assert result.source == Source.RULES
    assert result.priority == Priority.HIGH
    assert result.scheme_type == "repeat_after_ban"
    reason_features = {reason["feature"] for reason in result.reasons}
    assert reason_features == {
        "related_bans_count",
        "days_since_related_ban",
        "account_age_days",
        "ip_previously_used_by_fraud",
        "same_product_or_variant_after_related_ban",
    }


def test_repeat_after_ban_fires_on_device_link_without_ip():
    features = firing_features()
    features["ip_previously_used_by_fraud"] = 0
    features["device_previously_used_by_fraud"] = 1
    result = evaluate_rules(features)
    assert result.fired
    assert any(
        reason["feature"] == "device_previously_used_by_fraud" for reason in result.reasons
    )


@pytest.mark.parametrize(
    "override",
    [
        {"related_bans_count": 0},
        {"days_since_related_ban": 45.0},
        {"days_since_related_ban": 9999.0},
        {"account_age_days": 7},
        {"account_age_days": 30},
        {"ip_previously_used_by_fraud": 0, "device_previously_used_by_fraud": 0},
        {"same_product_or_variant_after_related_ban": 0},
    ],
)
def test_repeat_after_ban_does_not_fire_when_any_condition_fails(override):
    result = evaluate_rules({**firing_features(), **override})
    assert not result.fired
    assert result.reasons == []


def test_old_field_names_do_not_fire_the_rule():
    # Старые ключи has_prior_ban/same_ip_as_banned в контракте v1.1 отсутствуют.
    result = evaluate_rules(
        {"has_prior_ban": True, "same_ip_as_banned": True, "account_age_days": 1}
    )
    assert not result.fired


@pytest.mark.parametrize("features", [{}, None])
def test_no_features_no_fire(features):
    result = evaluate_rules(features)
    assert not result.fired
    assert result.decision == Decision.PASS
    assert result.reasons == []


def test_rule_result_reasons_are_not_shared_between_instances():
    first = RuleResult()
    first.reasons.append({"feature": "x"})
    assert RuleResult().reasons == []
