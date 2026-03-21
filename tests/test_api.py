import pytest
import json
from app.app import app

class MockModel:
    def predict(self, df):
        return [1]   # dummy prediction


@pytest.fixture
def client(monkeypatch):
    app.testing = True

    def mock_load_model():
        return MockModel()

    monkeypatch.setattr("app.app.load_model", mock_load_model)

    return app.test_client()


def test_predict(client):

    sample_input = {
        "MAX_DPD": 10,
        "AVG_DPD": 5,
        "MISSED_EMI_COUNT": 1,
        "MAX_MISSED_STREAK": 1,
        "LOAN_AMOUNT": 50000,
        "EMI_AMOUNT": 2000,
        "INTEREST_RATE": 12,
        "TENOR_MONTHS": 24,
        "EMI_to_income_ratio": 0.3,
        "TOTAL_PAYMENT": 60000,
        "NUM_TRANSACTIONS": 15,
        "LOG_LOAN_AMOUNT": 10.8,
        "LOG_MAX_DPD": 2.3,
        "LOG_OUTSTANDING": 10.5
    }

    response = client.post(
        "/predict",
        data=json.dumps(sample_input),
        content_type="application/json"
    )

    assert response.status_code == 200

    data = response.get_json()
    assert "prediction" in data