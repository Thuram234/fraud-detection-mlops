import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "LOG_PATH", str(tmp_path / "predictions_log.csv"))
    return TestClient(main.app)


def transaction_payload():
    return {
        "Time": 123.0,
        **{f"V{i}": -0.1 for i in range(1, 29)},
        "Amount": 25.0,
    }


def test_home_and_monitoring_status_return_200(client):
    assert client.get("/").status_code == 200
    assert client.get("/monitoring/status").status_code == 200


def test_predict_returns_expected_fields(client):
    response = client.post("/predict", json=transaction_payload())

    assert response.status_code == 200
    assert {"fraud_probability", "is_fraud", "risk_level"} <= response.json().keys()


def test_predict_rejects_missing_field(client):
    payload = transaction_payload()
    del payload["V28"]

    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [("Amount", -0.01), ("Time", -0.01)],
)
def test_predict_rejects_negative_amount_or_time(client, field, value):
    payload = transaction_payload()
    payload[field] = value

    assert client.post("/predict", json=payload).status_code == 422


def test_drift_report_returns_200_without_touching_project_files(
    client, tmp_path, monkeypatch
):
    reference_data = pd.read_csv("data/reference_data.csv").head(100)
    temporary_data_dir = tmp_path / "data"
    temporary_data_dir.mkdir()
    reference_data.to_csv(temporary_data_dir / "reference_data.csv", index=False)

    current_data = reference_data.copy()
    current_data["fraud_probability"] = 0.1
    current_data["is_fraud"] = False
    current_data["timestamp"] = "2026-01-01T00:00:00"
    current_data.to_csv(main.LOG_PATH, index=False)

    monkeypatch.chdir(tmp_path)
    response = client.get("/monitoring/drift-report")

    assert response.status_code == 200
    assert (tmp_path / "temp_report.html").is_file()
