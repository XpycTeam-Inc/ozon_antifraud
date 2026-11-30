def test_review_save(client):
    res = client.post("/review", json={
        "order_id": "order_123",
        "verdict": "fraud",
        "fault_side": "client"
    })
    assert res.status_code == 200
    assert res.json()["status"] == "saved"