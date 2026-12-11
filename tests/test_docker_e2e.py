"""Сквозной E2E в Docker: compose up -> /health -> /predict -> /review -> дашборд.

Тест opt-in: обычный `pytest` его пропускает, запуск — с полным Docker окружением:

    RUN_DOCKER_E2E=1 pytest tests/test_docker_e2e.py -v

Поднимает оба сервиса через `docker compose up -d --build`, в конце гасит стек.
"""

import os
import subprocess
import time

import httpx
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_E2E") != "1",
    reason="Docker E2E запускается только с RUN_DOCKER_E2E=1 (нужен docker compose)",
)

API_URL = "http://localhost:8000"
DASHBOARD_URL = "http://localhost:8501"


def _compose(*args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", "compose", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _wait_for_health(timeout_seconds: int = 180) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{API_URL}/health", timeout=5)
            if response.status_code == 200:
                return
            last_error = f"health вернул {response.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(5)
    logs = _compose("logs", "--tail=100", timeout=60)
    raise AssertionError(
        f"API не поднялся за {timeout_seconds}с ({last_error}).\n{logs.stdout}\n{logs.stderr}"
    )


@pytest.fixture(scope="module")
def docker_stack():
    up = _compose("up", "-d", "--build")
    if up.returncode != 0:
        pytest.fail(f"docker compose up упал:\n{up.stdout}\n{up.stderr}")
    try:
        _wait_for_health()
        yield
    finally:
        _compose("down", "-v", timeout=180)


def _known_order_id() -> str:
    from src.api.dependencies import get_history_tables

    return get_history_tables()["orders"].iloc[0]["order_id"]


def test_health(docker_stack):
    response = httpx.get(f"{API_URL}/health", timeout=10)
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_then_review_round_trip(docker_stack):
    order_id = _known_order_id()

    predict = httpx.post(f"{API_URL}/predict", json={"order_id": order_id}, timeout=60)
    assert predict.status_code == 200
    data = predict.json()
    assert data["decision"] in ("review", "pass")
    assert len(data["class_probabilities"]) == 6

    review = httpx.post(
        f"{API_URL}/review",
        json={
            "order_id": order_id,
            "verdict": "fraud",
            "fault_side": "pvz",
            "scheme_type": "repeat_after_ban",
        },
        timeout=10,
    )
    assert review.status_code == 200
    assert review.json()["status"] == "saved"

    history = httpx.get(f"{API_URL}/review/history", timeout=10)
    assert history.status_code == 200
    assert any(
        item["order_id"] == order_id and item["fault_side"] == "pvz"
        for item in history.json()
    )


def test_dashboard_is_up(docker_stack):
    response = httpx.get(DASHBOARD_URL, timeout=30, follow_redirects=True)
    assert response.status_code == 200
    assert "streamlit" in response.text.lower()
