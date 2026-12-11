from src.api.dependencies import get_history_tables


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert "model_version" in res.json()

def test_predict_valid(client):
    # /predict теперь ищет заказ в истории: берём существующий synthetic order_id.
    order_id = get_history_tables()["orders"].iloc[0]["order_id"]
    res = client.post("/predict", json={"order_id": order_id})
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] in ["review", "pass"]
    assert len(data["class_probabilities"]) == 6

def test_predict_invalid(client):
    res = client.post("/predict", json={"order_id": ""})
    assert res.status_code == 422