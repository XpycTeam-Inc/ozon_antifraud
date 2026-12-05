def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert "model_version" in res.json()

def test_predict_valid(client):
    res = client.post("/predict", json={"order_id": "order_123"})
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] in ["review", "pass"]
    assert len(data["class_probabilities"]) == 6

def test_predict_invalid(client):
    res = client.post("/predict", json={"order_id": ""})
    assert res.status_code == 422