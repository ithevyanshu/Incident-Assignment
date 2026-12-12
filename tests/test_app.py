"""Step 7: API tests. Run train.py once before running these."""
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_clear_incident_is_auto_assigned_to_network():
    body = client.post("/predict", json={}).json()
    assert body["assignment_group"] == "Network Support"
    assert body["action"] == "auto_assign"


def test_vague_incident_goes_to_an_agent():
    body = client.post("/predict", json={
        "short_description": "System not working", "description": "Need help urgently",
        "category": "Inquiry", "subcategory": "", "configuration_item": "",
    }).json()
    assert body["action"] == "agent_review"


def test_returns_three_suggestions():
    assert len(client.post("/predict", json={}).json()["top_3"]) == 3


def test_empty_description_is_rejected():
    assert client.post("/predict", json={"short_description": ""}).status_code == 422
