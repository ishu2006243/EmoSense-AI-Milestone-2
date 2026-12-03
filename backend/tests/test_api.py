import base64
import csv
import io
import json
import sqlite3
import zlib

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


def test_recommendations_and_feedback_complete_authenticated_flow(
    client: TestClient,
    auth_headers,
    monkeypatch,
):
    scores = {label: 0.01 for label in EMOTIONS_28}
    scores.update({"joy": 0.08, "sadness": 0.07, "fear": 0.06})
    recommendation_inputs = []
    get_recommendations = main.get_milestone3_recommendations

    def capture_recommendation_input(emotion_scores):
        recommendation_inputs.append(dict(emotion_scores))
        return get_recommendations(emotion_scores)

    def transformer_prediction(_text):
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
            "emotions": [],
            "scores": scores,
            "mapped_scores": {
                "happiness": 0.08,
                "sadness": 0.07,
                "anger": 0.01,
                "fear": 0.06,
                "surprise": 0.01,
                "neutral": 0.01,
            },
            "primary_emotion": None,
        }

    monkeypatch.setattr(
        main,
        "predict_transformer_emotions",
        transformer_prediction,
    )
    monkeypatch.setattr(
        main,
        "get_milestone3_recommendations",
        capture_recommendation_input,
    )
    prior_total = client.get(
        "/feedback/analytics",
        headers=auth_headers,
    ).json()["total_feedback"]

    analysis = client.post(
        "/analyze",
        json={"text": "A calm reflection for recommendations.", "consent": True},
        headers=auth_headers,
    )
    assert analysis.status_code == 201
    result = analysis.json()
    recommendations = result["recommendations"]
    assert recommendation_inputs == [
        {"joy": 0.08, "sadness": 0.07, "fear": 0.06}
    ]
    assert {item["emotion"] for item in recommendations} == {
        "joy",
        "sadness",
        "fear",
    }

    recommendation = recommendations[0]
    assert recommendation["id"] == recommendation["recommendation_id"]
    submitted = client.post(
        "/feedback",
        json={
            "analysis_id": result["id"],
            "recommendation_id": recommendation["recommendation_id"],
            "is_helpful": True,
            "rating": 5,
            "comment": "This was useful.",
        },
        headers=auth_headers,
    )
    assert submitted.status_code == 201
    assert submitted.json()["recommendation_id"] == recommendation["id"]

    history = client.get("/feedback?limit=200", headers=auth_headers)
    assert history.status_code == 200
    assert any(
        item["feedback_id"] == submitted.json()["feedback_id"]
        for item in history.json()
    )

    analytics = client.get("/feedback/analytics", headers=auth_headers)
    assert analytics.status_code == 200
    assert analytics.json()["total_feedback"] == prior_total + 1


def test_analyze_passes_preprocessed_text_to_transformer(
    client: TestClient,
    auth_headers,
    monkeypatch,
):
    received_text = []

    def transformer_prediction(text):
        received_text.append(text)
        return {
            "available": False,
            "model": None,
            "message": "mock unavailable",
            "threshold": 0.5,
            "emotions": [],
            "scores": {},
            "mapped_scores": {},
            "primary_emotion": None,
        }

    monkeypatch.setattr(main, "predict_transformer_emotions", transformer_prediction)

    response = client.post(
        "/analyze",
        json={
            "text": "<p>I can't wait to celebrate.</p>",
            "consent": True,
        },
        headers=auth_headers,
    )

    assert response.status_code == 201
    assert received_text == ["I cannot wait to celebrate."]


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


def test_analysis_history_csv_export_is_authenticated_and_user_scoped(
    client: TestClient,
    registered_user,
    auth_headers,
):
    def insert_analysis(user_id, original_text):
        with database.get_db_cursor() as cur:
            cur.execute(
                """
                INSERT INTO analysis_results (
                    user_id,
                    original_text,
                    processed_text,
                    sentiment,
                    positive_score,
                    negative_score,
                    neutral_score,
                    compound_score,
                    primary_emotion,
                    emotion_scores,
                    recommendations
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    user_id,
                    original_text,
                    "processed text",
                    "positive",
                    0.8,
                    0.0,
                    0.2,
                    0.8,
                    "happiness",
                    {"happiness": 0.8},
                    [{"title": "Take a mindful break"}],
                )
            )
            return cur.lastrowid

    owner_id = registered_user["user"]["id"]
    owner_record_id = insert_analysis(
        owner_id,
        'A, "quoted"\nreflection'
    )

    other_user_response = client.post(
        "/register",
        json={
            "name": "CSV Export User",
            "email": "csv.export.other@example.com",
            "password": "Password123!",
            "confirm_password": "Password123!",
        },
    )
    assert other_user_response.status_code == 201
    other_user_id = other_user_response.json()["user"]["id"]
    other_record_id = insert_analysis(
        other_user_id,
        "another user's private reflection"
    )
    empty_user_response = client.post(
        "/register",
        json={
            "name": "CSV Empty User",
            "email": "csv.export.empty@example.com",
            "password": "Password123!",
            "confirm_password": "Password123!",
        },
    )
    assert empty_user_response.status_code == 201
    empty_user_headers = {
        "Authorization":
            f"Bearer {empty_user_response.json()['access_token']}"
    }

    export_url = "/analysis-history/export/csv"
    unauthorized = client.get(export_url)
    assert unauthorized.status_code == 401

    response = client.get(export_url, headers=auth_headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment; filename=\"analysis_history.csv\"" in (
        response.headers["content-disposition"]
    )

    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert all(int(row["User ID"]) == owner_id for row in rows)
    exported_record = next(
        row for row in rows if int(row["Analysis ID"]) == owner_record_id
    )
    assert exported_record["Original Text"] == 'A, "quoted"\nreflection'
    assert json.loads(exported_record["Emotion Scores"]) == {
        "happiness": 0.8
    }
    assert json.loads(exported_record["Recommendations"]) == [
        {"title": "Take a mindful break"}
    ]
    assert not any(
        int(row["Analysis ID"]) == other_record_id
        for row in rows
    )
    assert "another user's private reflection" not in response.text

    empty_response = client.get(export_url, headers=empty_user_headers)
    assert empty_response.status_code == 200
    assert list(csv.reader(io.StringIO(empty_response.text))) == [[
        "Analysis ID",
        "User ID",
        "Original Text",
        "Processed Text",
        "Sentiment",
        "Positive Score",
        "Negative Score",
        "Neutral Score",
        "Compound Score",
        "Primary Emotion",
        "Emotion Scores",
        "Recommendations",
        "Created At",
    ]]


def test_analysis_history_pdf_export_is_authenticated_and_handles_edge_cases(
    client: TestClient,
):
    def pdf_stream_content(content):
        decoded = []
        stream_marker = b"stream\n"
        stream_start = 0
        while True:
            marker_index = content.find(stream_marker, stream_start)
            if marker_index < 0:
                break
            start = marker_index + len(stream_marker)
            end = content.find(b"endstream", start)
            if end < 0:
                break
            stream = content[start:end].rstrip(b"\r\n")
            stream_start = end + len(b"endstream")
            try:
                stream = base64.a85decode(
                    stream.rstrip(b"~>"),
                    adobe=False
                )
                decoded.append(zlib.decompress(stream))
            except (ValueError, zlib.error):
                decoded.append(stream)
        return b"\n".join(decoded)

    def register_user(name, email):
        response = client.post(
            "/register",
            json={
                "name": name,
                "email": email,
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
        )
        assert response.status_code == 201
        data = response.json()
        return data["user"]["id"], {
            "Authorization": f"Bearer {data['access_token']}"
        }

    def insert_analysis(user_id, original_text, recommendations, metadata):
        with database.get_db_cursor() as cur:
            cur.execute(
                """
                INSERT INTO analysis_results (
                    user_id,
                    original_text,
                    processed_text,
                    sentiment,
                    positive_score,
                    negative_score,
                    neutral_score,
                    compound_score,
                    primary_emotion,
                    emotion_scores,
                    recommendations,
                    analysis_metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    user_id,
                    original_text,
                    "processed text",
                    "positive",
                    0.75,
                    0.05,
                    0.20,
                    0.85,
                    "happiness",
                    {"happiness": 0.75},
                    recommendations,
                    metadata,
                )
            )
            return cur.lastrowid

    owner_id, owner_headers = register_user(
        "PDF Export Owner",
        "pdf.export.owner@example.com"
    )
    other_user_id, other_headers = register_user(
        "PDF Export Other",
        "pdf.export.other@example.com"
    )
    _empty_user_id, empty_headers = register_user(
        "PDF Export Empty",
        "pdf.export.empty@example.com"
    )
    long_text = (
        "PRIVATE_OWNER_MARKER: <long reflection> & personal details. "
        + ("This longer passage checks wrapping across multiple pages. " * 350)
    )
    insert_analysis(owner_id, long_text, [], None)
    insert_analysis(
        other_user_id,
        "PRIVATE_OTHER_MARKER: another user's analysis.",
        [{"title": "Private recommendation"}],
        {"transformer": {"message": "Private explanation"}},
    )

    export_url = "/analysis-history/export/pdf"
    documented_response = client.get("/openapi.json").json()
    assert "application/pdf" in documented_response["paths"][export_url][
        "get"
    ]["responses"]["200"]["content"]

    unauthorized = client.get(export_url)
    assert unauthorized.status_code == 401

    response = client.get(export_url, headers=owner_headers)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "attachment; filename=\"analysis_history.pdf\"" in (
        response.headers["content-disposition"]
    )
    assert response.content.startswith(b"%PDF-")
    assert response.content.rstrip().endswith(b"%%EOF")
    owner_pdf_content = pdf_stream_content(response.content)
    assert b"PRIVATE_OWNER_MARKER" in owner_pdf_content
    assert b"PRIVATE_OTHER_MARKER" not in owner_pdf_content
    assert b"No recommendations recorded." in owner_pdf_content
    assert b"No AI explanation is available for this record." in owner_pdf_content
    assert b"Page 2" in owner_pdf_content

    other_response = client.get(export_url, headers=other_headers)
    assert other_response.status_code == 200
    other_pdf_content = pdf_stream_content(other_response.content)
    assert b"PRIVATE_OTHER_MARKER" in other_pdf_content
    assert b"PRIVATE_OWNER_MARKER" not in other_pdf_content
    assert b"Private recommendation" in other_pdf_content
    assert b"Private explanation" in other_pdf_content

    empty_response = client.get(export_url, headers=empty_headers)
    assert empty_response.status_code == 200
    assert empty_response.content.startswith(b"%PDF-")
    assert empty_response.content.rstrip().endswith(b"%%EOF")
    assert b"No analysis records were found for this account." in (
        pdf_stream_content(empty_response.content)
    )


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
