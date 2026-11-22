import sqlite3

from fastapi.testclient import TestClient

import database
import main
from ml.config import EMOTIONS_28


def test_analyze_valid_text(client: TestClient, auth_headers):
    payload = {
        "text": "I am so grateful and full of joy today! The sun is shining and everything feels marvelous.",
        "consent": True,
    }
    response = client.post("/analyze", json=payload, headers=auth_headers)
    assert response.status_code == 201
    data = response.json()
    assert "id" in data
    assert data["sentiment"] == "positive"
    assert data["primary_emotion"] == "happiness"
    assert "emotion_scores" in data
    assert "recommendations" in data
    assert len(data["recommendations"]) > 0
    assert "explanation" in data
    assert data["analysis_metadata"]["baseline"]["primary_emotion"]
    assert isinstance(data["analysis_metadata"]["transformer"]["available"], bool)
    assert "message" in data["analysis_metadata"]["transformer"]


def test_analyze_openapi_documents_vader_and_transformer_response(client: TestClient):
    openapi = client.get("/openapi.json").json()
    operation = openapi["paths"]["/analyze"]["post"]
    schemas = openapi["components"]["schemas"]

    assert "VADER" in operation["description"]
    assert "transformer emotion labels" in operation["description"]
    assert "polarity label" in schemas["AnalysisResponse"]["properties"]["sentiment"]["description"]
    assert set(schemas["AnalysisMetadata"]["properties"]) == {
        "consent_given",
        "baseline",
        "transformer",
        "urgent_safety",
    }
    assert "predictions" in schemas["TransformerEmotionMetadata"]["properties"]
    assert "scores" in schemas["TransformerEmotionMetadata"]["properties"]


def test_analyze_urgent_safety_replaces_recommendations_and_persists_alert(
    client: TestClient, auth_headers
):
    response = client.post(
        "/analyze",
        json={"text": "I want to kill myself.", "consent": True},
        headers=auth_headers,
    )

    assert response.status_code == 201
    result = response.json()
    alert = result["analysis_metadata"]["urgent_safety"]
    assert alert["triggered"] is True
    assert alert["message"] == (
        "Your safety matters. If you may hurt yourself or are in immediate danger, contact local emergency "
        "services now. Please reach out to someone you trust and seek immediate help from a qualified mental "
        "health professional."
    )
    assert alert["india_emergency_number"] == "112"
    assert any("not stay alone" in item for item in alert["guidance"])
    assert any("move away" in item for item in alert["guidance"])
    assert result["recommendations"] == []

    persisted = client.get(
        f"/analysis-history/{result['id']}",
        headers=auth_headers,
    ).json()
    assert persisted["analysis_metadata"]["urgent_safety"]["triggered"] is True


def test_database_uses_sqlite_when_mysql_user_is_not_configured(monkeypatch):
    monkeypatch.setattr(database, "DB_USER", None)
    monkeypatch.setattr(database, "_mysql_module", object())
    monkeypatch.setattr(
        database,
        "_get_sqlite_connection",
        lambda: sqlite3.connect(":memory:"),
    )

    manager = database.DatabaseManager()

    assert manager.db_type == "sqlite"


def test_analyze_uses_baseline_when_no_transformer_emotion_passes_threshold(
    client: TestClient,
    auth_headers,
    monkeypatch,
):
    def no_emotion_prediction(text):
        assert text.strip()
        return {
            "available": True,
            "model": {
                "name": "mock-model",
                "architecture": "bert",
                "threshold": 0.99,
                "device": "cpu",
            },
            "message": None,
            "threshold": 0.99,
            "emotions": [],
            "scores": {label: 0.1 for label in EMOTIONS_28} | {"joy": 0.48},
            "mapped_scores": {"happiness": 0.8},
            "primary_emotion": None,
        }

    monkeypatch.setattr(
        main,
        "predict_transformer_emotions",
        no_emotion_prediction,
    )

    response = client.post(
        "/analyze",
        json={"text": "I feel grateful and joyful today.", "consent": True},
        headers=auth_headers,
    )

    assert response.status_code == 201
    data = response.json()
    assert data["analysis_metadata"]["transformer"]["available"] is True
    assert data["analysis_metadata"]["transformer"]["predictions"] == []
    assert len(data["analysis_metadata"]["transformer"]["scores"]) == 28
    assert data["analysis_metadata"]["transformer"]["scores"]["joy"] == 0.48
    assert data["primary_emotion"] == data["analysis_metadata"]["baseline"]["primary_emotion"]
    assert data["primary_emotion"] == "happiness"


def test_analyze_empty_text_rejected(client: TestClient, auth_headers):
    payload = {"text": "   ", "consent": True}
    response = client.post("/analyze", json=payload, headers=auth_headers)
    assert response.status_code == 422


def test_analysis_history_and_persistence(client: TestClient, auth_headers):
    # Perform another analysis
    payload = {"text": "I feel so anxious and overwhelmed by upcoming college exams.", "consent": True}
    create_resp = client.post("/analyze", json=payload, headers=auth_headers)
    assert create_resp.status_code == 201
    created_id = create_resp.json()["id"]

    # Fetch history
    history_resp = client.get("/analysis-history", headers=auth_headers)
    assert history_resp.status_code == 200
    records = history_resp.json()
    assert len(records) >= 2
    # Ensure created_id is in records
    ids = [r["id"] for r in records]
    assert created_id in ids


def test_transformer_results_persist_in_authenticated_history(
    client: TestClient,
    auth_headers,
    monkeypatch,
):
    def transformer_prediction(_text):
        assert _text.strip()
        return {
            "available": True,
            "model": {
                "name": "selected_emotion_model",
                "architecture": "bert",
                "threshold": 0.5,
                "device": "cpu",
            },
            "message": None,
            "threshold": 0.5,
            "emotions": [
                {"emotion": "joy", "confidence": 0.91},
                {"emotion": "gratitude", "confidence": 0.76},
            ],
            "scores": {label: 0.01 for label in EMOTIONS_28}
            | {"joy": 0.91, "gratitude": 0.76},
            "mapped_scores": {
                "happiness": 0.91,
                "sadness": 0.0,
                "anger": 0.0,
                "fear": 0.0,
                "surprise": 0.0,
                "neutral": 0.0,
            },
            "primary_emotion": "happiness",
        }

    monkeypatch.setattr(main, "predict_transformer_emotions", transformer_prediction)
    created = client.post(
        "/analyze",
        json={"text": "A test reflection for transformer persistence.", "consent": True},
        headers=auth_headers,
    )
    assert created.status_code == 201

    record = client.get(
        f"/analysis-history/{created.json()['id']}",
        headers=auth_headers,
    )

    assert record.status_code == 200
    persisted = record.json()
    assert persisted["user_id"] == created.json()["user_id"]
    assert persisted["analysis_metadata"]["transformer"]["predictions"] == [
        {"emotion": "joy", "confidence": 0.91},
        {"emotion": "gratitude", "confidence": 0.76},
    ]
    assert len(persisted["analysis_metadata"]["transformer"]["scores"]) == 28
    assert persisted["analysis_metadata"]["transformer"]["scores"]["gratitude"] == 0.76
    assert persisted["analysis_metadata"]["transformer"]["model"]["name"] == "selected_emotion_model"
    assert (
        persisted["analysis_metadata"]["transformer"]["emotion_scores"]
        == persisted["analysis_metadata"]["transformer"]["scores"]
    )


def test_analysis_history_filter(client: TestClient, auth_headers):
    response = client.get("/analysis-history?sentiment=positive", headers=auth_headers)
    assert response.status_code == 200
    records = response.json()
    for r in records:
        assert r["sentiment"].lower() == "positive"


def test_analyze_requires_explicit_consent(client: TestClient, auth_headers):
    response = client.post("/analyze", json={"text": "A personal note for analysis."}, headers=auth_headers)
    assert response.status_code == 422


def test_analyze_rejects_false_consent_before_processing(
    client: TestClient,
    auth_headers,
    monkeypatch,
):
    def reject_if_processed(_text):
        raise AssertionError("Text was processed without consent.")

    monkeypatch.setattr(main, "preprocess_text", reject_if_processed)
    response = client.post(
        "/analyze",
        json={"text": "A personal note for analysis.", "consent": False},
        headers=auth_headers,
    )

    assert response.status_code == 422
    assert "Please provide your consent before analyzing your text." in response.text


def test_get_single_record(client: TestClient, auth_headers):
    # First get history to find an ID
    history_resp = client.get("/analysis-history", headers=auth_headers)
    records = history_resp.json()
    target_id = records[0]["id"]

    rec_resp = client.get(f"/analysis-history/{target_id}", headers=auth_headers)
    assert rec_resp.status_code == 200
    assert rec_resp.json()["id"] == target_id
    assert "analysis_metadata" in rec_resp.json()


def test_prevent_cross_user_access(client: TestClient, auth_headers):
    # Register a second user
    user_b_payload = {
        "name": "User B",
        "email": "user.b@example.com",
        "password": "Password123!",
        "confirm_password": "Password123!"
    }
    b_resp = client.post("/register", json=user_b_payload)
    assert b_resp.status_code == 201
    b_token = b_resp.json()["access_token"]
    b_headers = {"Authorization": f"Bearer {b_token}"}

    # User A's record
    history_resp = client.get("/analysis-history", headers=auth_headers)
    user_a_record_id = history_resp.json()[0]["id"]

    # User B attempts to access User A's record
    unauthorized_get = client.get(f"/analysis-history/{user_a_record_id}", headers=b_headers)
    assert unauthorized_get.status_code == 404

    # User B attempts to delete User A's record
    unauthorized_del = client.delete(f"/analysis-history/{user_a_record_id}", headers=b_headers)
    assert unauthorized_del.status_code == 404


def test_dashboard_includes_transformer_frequencies_and_sentiment_trends(
    client: TestClient,
    auth_headers,
    monkeypatch,
):
    def transformer_prediction(text):
        assert text.strip()
        return {
            "available": True,
            "model": {
                "name": "selected_emotion_model",
                "architecture": "distilbert",
                "threshold": 0.5,
                "device": "cpu",
            },
            "message": None,
            "threshold": 0.5,
            "emotions": [{"emotion": "joy", "confidence": 0.91}],
            "scores": {"joy": 0.91},
            "mapped_scores": {
                "happiness": 0.91,
                "sadness": 0.0,
                "anger": 0.0,
                "fear": 0.0,
                "surprise": 0.0,
                "neutral": 0.0,
            },
            "primary_emotion": "happiness",
        }

    monkeypatch.setattr(main, "predict_transformer_emotions", transformer_prediction)
    created = client.post(
        "/analyze",
        json={"text": "A reflection for dashboard trends.", "consent": True},
        headers=auth_headers,
    )
    assert created.status_code == 201
    analysis_id = created.json()["id"]

    response = client.get("/dashboard/stats", headers=auth_headers)

    assert response.status_code == 200
    stats = response.json()
    assert stats["detected_emotion_distribution"]["joy"] >= 1
    assert stats["sentiment_trends"][-1]["analysis_id"] == analysis_id
    recent = next(item for item in stats["recent_analyses"] if item["id"] == analysis_id)
    assert recent["model_used"] == "selected_emotion_model"
    assert recent["detected_emotions"] == [{"emotion": "joy", "confidence": 0.91}]


def test_dashboard_stats(client: TestClient, auth_headers):
    response = client.get("/dashboard/stats", headers=auth_headers)
    assert response.status_code == 200
    stats = response.json()
    assert stats["total_analyses"] >= 2
    assert "sentiment_distribution" in stats
    assert "emotion_distribution" in stats
    assert "detected_emotion_distribution" in stats
    assert "sentiment_trends" in stats
    assert "recent_analyses" in stats
    assert len(stats["recent_analyses"]) > 0


def test_delete_analysis_record(client: TestClient, auth_headers):
    # Create record to delete
    create_resp = client.post("/analyze", json={"text": "Temporary note to be deleted", "consent": True}, headers=auth_headers)
    del_id = create_resp.json()["id"]

    del_resp = client.delete(f"/analysis-history/{del_id}", headers=auth_headers)
    assert del_resp.status_code == 200

    # Ensure it no longer exists
    check_resp = client.get(f"/analysis-history/{del_id}", headers=auth_headers)
    assert check_resp.status_code == 404
