"""Tests for POST /predict (task Section 8).

Run from the bank-fraud-api/ folder:

    pytest -q
"""
import json
import os
from pathlib import Path

# API_KEY must be set before app.main is imported so startup validation passes.
os.environ.setdefault("API_KEY", "test-secret")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = json.loads((ROOT / "models" / "threshold.json").read_text())["threshold"]
VALID = json.loads((ROOT / "docs" / "sample_request.json").read_text())

API_KEY = "test-secret"
WRONG_KEY = "wrong-key"


def client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def test_valid_request_returns_200_and_all_fields():
    with client() as ac:
        resp = ac.post(
            "/predict",
            json=VALID,
            headers={"x-api-key": API_KEY, "Content-Type": "application/json"},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body.keys()) == {"model_name", "model_version", "fraud_score", "is_fraud", "threshold"}
    assert body["model_name"] == "fraud-hgb"
    assert isinstance(body["model_version"], str) and len(body["model_version"]) == 12
    assert isinstance(body["fraud_score"], float)
    assert isinstance(body["is_fraud"], bool)
    assert isinstance(body["threshold"], float)


def test_missing_api_key_returns_401():
    with client() as ac:
        resp = ac.post("/predict", json=VALID)
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid or missing API key"


def test_wrong_api_key_returns_401():
    with client() as ac:
        resp = ac.post("/predict", json=VALID, headers={"x-api-key": WRONG_KEY})
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid or missing API key"


def test_missing_required_field_returns_422():
    incomplete = dict(VALID)
    del incomplete["income"]
    with client() as ac:
        resp = ac.post("/predict", json=incomplete, headers={"x-api-key": API_KEY})
    assert resp.status_code == 422


def test_is_fraud_matches_score_vs_threshold():
    with client() as ac:
        resp = ac.post("/predict", json=VALID, headers={"x-api-key": API_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_fraud"] == (body["fraud_score"] >= body["threshold"])


def test_response_threshold_equals_threshold_json():
    with client() as ac:
        resp = ac.post("/predict", json=VALID, headers={"x-api-key": API_KEY})
    assert resp.status_code == 200
    assert resp.json()["threshold"] == THRESHOLD


def test_fraud_score_between_zero_and_one():
    with client() as ac:
        resp = ac.post("/predict", json=VALID, headers={"x-api-key": API_KEY})
    assert resp.status_code == 200
    score = resp.json()["fraud_score"]
    assert 0.0 <= score <= 1.0


def test_deterministic_same_score_twice():
    with client() as ac:
        r1 = ac.post("/predict", json=VALID, headers={"x-api-key": API_KEY})
        r2 = ac.post("/predict", json=VALID, headers={"x-api-key": API_KEY})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["fraud_score"] == r2.json()["fraud_score"]


def test_metadata_field_is_accepted_and_ignored():
    """Field metadata (JSON bebas) tidak memengaruhi prediksi."""
    payload = dict(VALID)
    payload["metadata"] = {"parameter1": "0.1", "parameter2": "0.1", "parameter23": "0.1"}
    with client() as ac:
        resp = ac.post("/predict", json=payload, headers={"x-api-key": API_KEY})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body.keys()) == {"model_name", "model_version", "fraud_score", "is_fraud", "threshold"}


def test_explain_true_returns_top_features_with_confidence():
    with client() as ac:
        resp = ac.post(
            "/predict?explain=true",
            json=VALID,
            headers={"x-api-key": API_KEY},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body.keys()) == {
        "model_name",
        "model_version",
        "fraud_score",
        "is_fraud",
        "threshold",
        "top_features",
    }
    assert isinstance(body["top_features"], list)
    if body["top_features"]:
        fi = body["top_features"][0]
        assert set(fi.keys()) == {"feature", "importance", "confidence"}
        assert 0.0 <= fi["confidence"] <= 1.0
        # Fitur teratas harus confidence 1.0
        assert body["top_features"][0]["confidence"] == 1.0
        # Confidence harus menurun (atau sama)
        confs = [f["confidence"] for f in body["top_features"]]
        assert confs == sorted(confs, reverse=True)
        assert len(body["top_features"]) <= 8


def test_explain_false_stays_five_columns():
    with client() as ac:
        resp = ac.post("/predict", json=VALID, headers={"x-api-key": API_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"model_name", "model_version", "fraud_score", "is_fraud", "threshold"}
