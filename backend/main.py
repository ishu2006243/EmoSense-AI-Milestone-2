
import os
import json
import logging
from uuid import uuid4
from typing import Optional, Dict, Any

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    status,
    Query,
    Path
)
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# --------------------------------------------------
# LOCAL MODULES
# --------------------------------------------------

from database import (
    get_db_cursor,
    check_db_health,
    db_manager
)

from models import (
    FeedbackRequest,
    UserRegisterRequest,
    UserLoginRequest,
    UserResponse,
    TokenResponse,
    AnalysisRequest,
    AnalysisResponse,
    DashboardStatsResponse,
    HealthResponse
)

from auth import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user
)

from preprocessing import preprocess_text
from sentiment import analyze_sentiment
from emotion_detection import detect_emotion
from recommendations import (
    get_recommendations,
    AI_ESTIMATE_DISCLAIMER
)
from safety import detect_urgent_self_harm_risk
from transformer_emotion import predict_transformer_emotions


load_dotenv()


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

URGENT_SAFETY_MESSAGE = (
    "Your safety matters. If you may hurt yourself or are in immediate danger, "
    "contact local emergency services now. Please reach out to someone you "
    "trust and seek immediate help from a qualified mental health professional."
)

URGENT_SAFETY_GUIDANCE = [
    "If you are in India, call 112 for emergency help.",
    "If you may act on these thoughts, please do not stay alone; "
    "contact someone you trust to stay with you.",
    "If you can do so safely, move away from anything you could use to hurt yourself.",
    "This is not a diagnosis, and an automated text check may not fully "
    "understand your situation."
]


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger("emosense.api")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="EmoSense AI API",
    description=(
        "AI-Powered Emotional Tone Analyzer and "
        "Well-Being Recommendation System"
    ),
    version="1.0.0"
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

# Allowed frontend URLs
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:3000",
]

# Read additional origins from .env
raw_cors = os.getenv("CORS_ORIGINS", "")

environment_origins = [
    origin.strip().strip('"').strip("'").rstrip("/")
    for origin in raw_cors.split(",")
    if origin.strip()
]

# Combine default and environment origins
origins = list(dict.fromkeys(
    DEFAULT_CORS_ORIGINS + environment_origins
))

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("CORS allowed origins: %s", origins)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def _safe_json_parse(data: Any) -> Any:
    """Parse JSON whether stored as a string or returned natively."""

    if isinstance(data, (dict, list)):
        return data

    if isinstance(data, str):
        try:
            return json.loads(data)
        except (ValueError, TypeError):
            return {}

    return {}


def _transformer_history_summary(metadata: Any) -> Dict[str, Any]:
    """Extract actual transformer detections without inventing legacy results."""

    parsed = _safe_json_parse(metadata)

    if not isinstance(parsed, dict):
        return {
            "model_used": "Lexical baseline",
            "detected_emotions": []
        }

    transformer = parsed.get("transformer")

    if not isinstance(transformer, dict) or not transformer.get("available"):
        return {
            "model_used": "Lexical baseline",
            "detected_emotions": []
        }

    model = transformer.get("model")

    if isinstance(model, dict):
        model_used = (
            model.get("name")
            or model.get("architecture")
            or "Transformer"
        )
    else:
        model_used = "Transformer"

    predictions = transformer.get("predictions")

    detected_emotions = [
        prediction
        for prediction in predictions
        if isinstance(prediction, dict)
        and isinstance(prediction.get("emotion"), str)
        and isinstance(prediction.get("confidence"), (int, float))
    ] if isinstance(predictions, list) else []

    return {
        "model_used": model_used,
        "detected_emotions": detected_emotions
    }


# --------------------------------------------------
# ROOT AND HEALTH
# --------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {
        "message": (
            "Welcome to EmoSense AI — Personalized Well-Being "
            "Through AI-Powered Emotional Analysis."
        ),
        "status": "online",
        "docs": "/docs"
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"]
)
def health():
    db_ok, details = check_db_health()

    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        service="EmoSense AI Backend",
        database_connected=db_ok,
        database_details=details
    )


# --------------------------------------------------
# USER REGISTRATION
# --------------------------------------------------

@app.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Authentication"]
)
def register(req: UserRegisterRequest):

    normalized_email = req.email.strip().lower()

    with get_db_cursor() as cur:

        cur.execute(
            "SELECT id FROM users WHERE LOWER(email) = %s;",
            (normalized_email,)
        )

        existing = cur.fetchone()

        if existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "An account with this email address already exists. "
                    "Please log in or use a different email."
                )
            )

        hashed_pwd = hash_password(req.password)

        cur.execute(
            """
            INSERT INTO users (name, email, password_hash)
            VALUES (%s, %s, %s);
            """,
            (req.name.strip(), normalized_email, hashed_pwd)
        )

        user_id = cur.lastrowid

        cur.execute(
            """
            SELECT id, name, email, created_at
            FROM users
            WHERE id = %s;
            """,
            (user_id,)
        )

        user_record = cur.fetchone()

    access_token = create_access_token({
        "sub": str(user_id),
        "email": normalized_email
    })

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse(
            id=user_record["id"],
            name=user_record["name"],
            email=user_record["email"],
            created_at=str(user_record["created_at"])
            if user_record.get("created_at") else None
        )
    )


# --------------------------------------------------
# USER LOGIN - REACT FRONTEND JSON LOGIN
# --------------------------------------------------

@app.post(
    "/login",
    response_model=TokenResponse,
    tags=["Authentication"]
)
def login(req: UserLoginRequest):

    normalized_email = req.email.strip().lower()

    with get_db_cursor() as cur:

        cur.execute(
            """
            SELECT id, name, email, password_hash, created_at
            FROM users
            WHERE LOWER(email) = %s;
            """,
            (normalized_email,)
        )

        user = cur.fetchone()

    if not user or not verify_password(
        req.password,
        user["password_hash"]
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password. Please check your credentials.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    access_token = create_access_token({
        "sub": str(user["id"]),
        "email": user["email"]
    })

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse(
            id=user["id"],
            name=user["name"],
            email=user["email"],
            created_at=str(user["created_at"])
            if user.get("created_at") else None
        )
    )


# --------------------------------------------------
# SWAGGER OAUTH2 LOGIN - FORM LOGIN
# --------------------------------------------------

@app.post(
    "/login-swagger",
    response_model=TokenResponse,
    tags=["Authentication"],
    summary="Login for Swagger OAuth2 authentication"
)
def login_swagger(
    form_data: OAuth2PasswordRequestForm = Depends()
):

    normalized_email = form_data.username.strip().lower()

    with get_db_cursor() as cur:

        cur.execute(
            """
            SELECT id, name, email, password_hash, created_at
            FROM users
            WHERE LOWER(email) = %s;
            """,
            (normalized_email,)
        )

        user = cur.fetchone()

    if not user or not verify_password(
        form_data.password,
        user["password_hash"]
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    access_token = create_access_token({
        "sub": str(user["id"]),
        "email": user["email"]
    })

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse(
            id=user["id"],
            name=user["name"],
            email=user["email"],
            created_at=str(user["created_at"])
            if user.get("created_at") else None
        )
    )


# --------------------------------------------------
# CURRENT USER
# --------------------------------------------------

@app.get(
    "/me",
    response_model=UserResponse,
    tags=["Authentication"]
)
def get_me(
    current_user: dict = Depends(get_current_user)
):

    return UserResponse(
        id=current_user["id"],
        name=current_user["name"],
        email=current_user["email"],
        created_at=str(current_user["created_at"])
        if current_user.get("created_at") else None
    )


# --------------------------------------------------
# EMOTION AND SENTIMENT ANALYSIS
# --------------------------------------------------

@app.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Analysis"],
    summary="Analyze sentiment and emotions",
    description=(
        "Runs VADER sentiment analysis and local GoEmotions "
        "multi-label inference when a checkpoint is available. "
        "The response distinguishes VADER polarity and scores "
        "from transformer emotion labels and sigmoid probabilities."
    )
)
def analyze_text(
    req: AnalysisRequest,
    current_user: dict = Depends(get_current_user)
):

    text = req.text.strip()

    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text for analysis cannot be empty."
        )

    urgent_safety_triggered = detect_urgent_self_harm_risk(text)

    # 1. Text preprocessing
    preprocessed = preprocess_text(text)
    processed_text = preprocessed["processed_text"]

    # 2. Sentiment analysis
    sentiment_data = analyze_sentiment(text)

    sentiment_label = sentiment_data["sentiment"]
    pos_score = sentiment_data["positive_score"]
    neg_score = sentiment_data["negative_score"]
    neu_score = sentiment_data["neutral_score"]
    comp_score = sentiment_data["compound_score"]

    # 3. Emotion detection
    baseline_emotion_data = detect_emotion(
        text,
        sentiment_compound=comp_score
    )

    transformer_data = predict_transformer_emotions(text)

    if (
        transformer_data["available"]
        and transformer_data["primary_emotion"] is not None
    ):
        primary_emotion = transformer_data["primary_emotion"]
        emotion_scores = transformer_data["mapped_scores"]

    else:
        primary_emotion = baseline_emotion_data["primary_emotion"]
        emotion_scores = baseline_emotion_data["emotion_scores"]

    # 4. Analysis metadata
    analysis_metadata = {
        "consent_given": req.consent,

        "baseline": {
            "primary_emotion": baseline_emotion_data["primary_emotion"],
            "emotion_scores": baseline_emotion_data["emotion_scores"]
        },

        "transformer": {
            "available": transformer_data["available"],
            "model": transformer_data["model"],
            "message": transformer_data.get("message"),
            "threshold": transformer_data["threshold"],
            "predictions": transformer_data["emotions"],
            "scores": transformer_data["scores"],
            "emotion_scores": transformer_data["scores"],
            "mapped_scores": transformer_data["mapped_scores"]
        },

        "urgent_safety": {
            "triggered": urgent_safety_triggered,
            "message": URGENT_SAFETY_MESSAGE,
            "india_emergency_number": "112",
            "guidance": URGENT_SAFETY_GUIDANCE
        }
    }

    # 5. Well-being recommendations
    recommendations = (
        []
        if urgent_safety_triggered
        else get_recommendations(primary_emotion, sentiment_label)
    )

    for recommendation in recommendations:
        recommendation["id"] = (
            f"REC-{uuid4().hex[:12].upper()}"
        )

    # 6. Explanatory details
    explanation = {
        "emotion_explanation": baseline_emotion_data.get("explanation"),
        "confidence": emotion_scores.get(primary_emotion),
        "sentiment_drivers": sentiment_data.get(
            "influential_words",
            []
        ),
        "disclaimer": AI_ESTIMATE_DISCLAIMER,
        "model": (
            transformer_data["model"]
            if transformer_data["available"]
            else "lexical baseline"
        )
    }

    # 7. Save analysis in database
    user_id = current_user["id"]

    with get_db_cursor() as cur:

        cur.execute(
            """
            INSERT INTO analysis_results
            (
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
                text,
                processed_text,
                sentiment_label,
                pos_score,
                neg_score,
                neu_score,
                comp_score,
                primary_emotion,
                json.dumps(emotion_scores),
                json.dumps(recommendations),
                json.dumps(analysis_metadata)
            )
        )

        record_id = cur.lastrowid

        cur.execute(
            "SELECT created_at FROM analysis_results WHERE id = %s;",
            (record_id,)
        )

        saved = cur.fetchone()

        created_at_val = (
            str(saved["created_at"])
            if saved and saved.get("created_at")
            else None
        )

    return AnalysisResponse(
        id=record_id,
        user_id=user_id,
        original_text=text,
        processed_text=processed_text,
        sentiment=sentiment_label,
        positive_score=pos_score,
        negative_score=neg_score,
        neutral_score=neu_score,
        compound_score=comp_score,
        primary_emotion=primary_emotion,
        emotion_scores=emotion_scores,
        recommendations=recommendations,
        explanation=explanation,
        analysis_metadata=analysis_metadata,
        created_at=created_at_val
    )


# --------------------------------------------------
# SUBMIT RECOMMENDATION FEEDBACK
# --------------------------------------------------

@app.post(
    "/feedback",
    status_code=status.HTTP_201_CREATED,
    tags=["Feedback"]
)
def submit_feedback(
    req: FeedbackRequest,
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    with get_db_cursor() as cur:

        cur.execute(
            """
            SELECT recommendations
            FROM analysis_results
            WHERE id = %s AND user_id = %s;
            """,
            (req.analysis_id, user_id)
        )

        analysis = cur.fetchone()

        if not analysis:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis record not found or access denied."
            )

        recommendations = _safe_json_parse(
            analysis["recommendations"]
        )

        if not isinstance(recommendations, list):
            recommendations = []

        match = next(
            (
                item
                for item in recommendations
                if isinstance(item, dict)
                and item.get("id") == req.recommendation_id
            ),
            None
        )

        if match is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Recommendation not found in this analysis."
            )

        cur.execute(
            """
            INSERT INTO recommendation_feedback
            (
                user_id,
                analysis_id,
                recommendation_id,
                is_helpful,
                rating,
                comment
            )
            VALUES (%s, %s, %s, %s, %s, %s);
            """,
            (
                user_id,
                req.analysis_id,
                req.recommendation_id,
                req.is_helpful,
                req.rating,
                req.comment
            )
        )

        feedback_id = cur.lastrowid

        cur.execute(
            """
            SELECT
                feedback_id,
                analysis_id,
                recommendation_id,
                is_helpful,
                rating,
                comment,
                created_at
            FROM recommendation_feedback
            WHERE feedback_id = %s AND user_id = %s;
            """,
            (feedback_id, user_id)
        )

        saved = cur.fetchone()

    return {
        "message": "Feedback submitted successfully.",
        "feedback_id": saved["feedback_id"],
        "analysis_id": saved["analysis_id"],
        "recommendation_id": saved["recommendation_id"],
        "is_helpful": bool(saved["is_helpful"]),
        "rating": saved["rating"],
        "comment": saved["comment"],
        "created_at": str(saved["created_at"])
    }


# --------------------------------------------------
# FEEDBACK HISTORY
# --------------------------------------------------

@app.get(
    "/feedback",
    tags=["Feedback"]
)
def get_feedback_history(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    with get_db_cursor() as cur:

        cur.execute(
            """
            SELECT
                feedback_id,
                analysis_id,
                recommendation_id,
                is_helpful,
                rating,
                comment,
                created_at
            FROM recommendation_feedback
            WHERE user_id = %s
            ORDER BY created_at DESC, feedback_id DESC
            LIMIT %s OFFSET %s;
            """,
            (user_id, limit, offset)
        )

        rows = cur.fetchall()

    return [
        {
            "feedback_id": row["feedback_id"],
            "analysis_id": row["analysis_id"],
            "recommendation_id": row["recommendation_id"],
            "is_helpful": bool(row["is_helpful"]),
            "rating": row["rating"],
            "comment": row["comment"],
            "created_at": str(row["created_at"])
        }
        for row in rows
    ]


# --------------------------------------------------
# FEEDBACK ANALYTICS
# --------------------------------------------------

@app.get(
    "/feedback/analytics",
    tags=["Feedback"]
)
def get_feedback_analytics(
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    with get_db_cursor() as cur:

        cur.execute(
            """
            SELECT is_helpful, rating
            FROM recommendation_feedback
            WHERE user_id = %s;
            """,
            (user_id,)
        )

        rows = cur.fetchall()

    total = len(rows)

    helpful = sum(
        bool(row["is_helpful"])
        for row in rows
    )

    not_helpful = total - helpful

    rating_distribution = {
        str(rating): 0
        for rating in range(1, 6)
    }

    rating_total = 0

    for row in rows:
        rating = int(row["rating"])

        if 1 <= rating <= 5:
            rating_distribution[str(rating)] += 1
            rating_total += rating

    return {
        "total_feedback": total,
        "average_rating": (
            round(rating_total / total, 2)
            if total else 0.0
        ),
        "helpful_count": helpful,
        "not_helpful_count": not_helpful,
        "helpful_percentage": (
            round(helpful / total * 100, 2)
            if total else 0.0
        ),
        "not_helpful_percentage": (
            round(not_helpful / total * 100, 2)
            if total else 0.0
        ),
        "rating_distribution": rating_distribution
    }


# --------------------------------------------------
# ANALYSIS HISTORY
# --------------------------------------------------

@app.get(
    "/analysis-history",
    tags=["Analysis"]
)
def get_analysis_history(
    sentiment: Optional[str] = Query(
        None,
        description="Filter by sentiment: positive, negative, neutral"
    ),
    emotion: Optional[str] = Query(
        None,
        description="Filter by primary emotion"
    ),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    query = """
        SELECT
            id,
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
            analysis_metadata,
            created_at
        FROM analysis_results
        WHERE user_id = %s
    """

    params = [user_id]

    if sentiment:
        query += " AND LOWER(sentiment) = %s"
        params.append(sentiment.strip().lower())

    if emotion:
        query += " AND LOWER(primary_emotion) = %s"
        params.append(emotion.strip().lower())

    query += " ORDER BY created_at DESC LIMIT %s OFFSET %s;"
    params.extend([limit, offset])

    with get_db_cursor() as cur:
        cur.execute(query, tuple(params))
        rows = cur.fetchall()

    results = []

    for r in rows:
        results.append({
            "id": r["id"],
            "user_id": r["user_id"],
            "original_text": r["original_text"],
            "processed_text": r["processed_text"],
            "sentiment": r["sentiment"],
            "positive_score": float(r["positive_score"]),
            "negative_score": float(r["negative_score"]),
            "neutral_score": float(r["neutral_score"]),
            "compound_score": float(r["compound_score"]),
            "primary_emotion": r["primary_emotion"],
            "emotion_scores": _safe_json_parse(r["emotion_scores"]),
            "recommendations": _safe_json_parse(r["recommendations"]),
            "analysis_metadata": _safe_json_parse(
                r.get("analysis_metadata")
            ),
            "created_at": str(r["created_at"])
            if r.get("created_at") else None
        })

    return results


# --------------------------------------------------
# GET SINGLE ANALYSIS RECORD
# --------------------------------------------------

@app.get(
    "/analysis-history/{analysis_id}",
    tags=["Analysis"]
)
def get_analysis_record(
    analysis_id: int = Path(..., gt=0),
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    with get_db_cursor() as cur:
        cur.execute(
            """
            SELECT
                id,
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
                analysis_metadata,
                created_at
            FROM analysis_results
            WHERE id = %s AND user_id = %s;
            """,
            (analysis_id, user_id)
        )

        record = cur.fetchone()

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis record not found or access denied."
        )

    return {
        "id": record["id"],
        "user_id": record["user_id"],
        "original_text": record["original_text"],
        "processed_text": record["processed_text"],
        "sentiment": record["sentiment"],
        "positive_score": float(record["positive_score"]),
        "negative_score": float(record["negative_score"]),
        "neutral_score": float(record["neutral_score"]),
        "compound_score": float(record["compound_score"]),
        "primary_emotion": record["primary_emotion"],
        "emotion_scores": _safe_json_parse(
            record["emotion_scores"]
        ),
        "recommendations": _safe_json_parse(
            record["recommendations"]
        ),
        "analysis_metadata": _safe_json_parse(
            record.get("analysis_metadata")
        ),
        "created_at": str(record["created_at"])
        if record.get("created_at") else None
    }


# --------------------------------------------------
# DELETE ANALYSIS RECORD
# --------------------------------------------------

@app.delete(
    "/analysis-history/{analysis_id}",
    status_code=status.HTTP_200_OK,
    tags=["Analysis"]
)
def delete_analysis_record(
    analysis_id: int = Path(..., gt=0),
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    with get_db_cursor() as cur:

        cur.execute(
            """
            SELECT id
            FROM analysis_results
            WHERE id = %s AND user_id = %s;
            """,
            (analysis_id, user_id)
        )

        record = cur.fetchone()

        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis record not found or access denied."
            )

        cur.execute(
            """
            DELETE FROM analysis_results
            WHERE id = %s AND user_id = %s;
            """,
            (analysis_id, user_id)
        )

    return {
        "message": "Analysis record successfully deleted.",
        "id": analysis_id
    }


# --------------------------------------------------
# DASHBOARD STATISTICS
# --------------------------------------------------

@app.get(
    "/dashboard/stats",
    response_model=DashboardStatsResponse,
    tags=["Dashboard"]
)
def get_dashboard_stats(
    current_user: dict = Depends(get_current_user)
):

    user_id = current_user["id"]

    with get_db_cursor() as cur:

        # Total analyses
        cur.execute(
            """
            SELECT COUNT(*) AS total
            FROM analysis_results
            WHERE user_id = %s;
            """,
            (user_id,)
        )

        count_row = cur.fetchone()

        total_analyses = (
            count_row["total"]
            if count_row else 0
        )

        # Sentiment distribution
        sentiment_dist = {
            "positive": 0,
            "negative": 0,
            "neutral": 0
        }

        cur.execute(
            """
            SELECT LOWER(sentiment) AS sentiment_val,
                   COUNT(*) AS cnt
            FROM analysis_results
            WHERE user_id = %s
            GROUP BY LOWER(sentiment);
            """,
            (user_id,)
        )

        for row in cur.fetchall():
            sentiment_value = row["sentiment_val"]

            if sentiment_value in sentiment_dist:
                sentiment_dist[sentiment_value] = row["cnt"]

        # Primary emotion distribution
        emotion_dist = {
            "happiness": 0,
            "sadness": 0,
            "anger": 0,
            "fear": 0,
            "surprise": 0,
            "neutral": 0
        }

        cur.execute(
            """
            SELECT LOWER(primary_emotion) AS emotion_val,
                   COUNT(*) AS cnt
            FROM analysis_results
            WHERE user_id = %s
            GROUP BY LOWER(primary_emotion);
            """,
            (user_id,)
        )

        for row in cur.fetchall():
            emotion_value = row["emotion_val"]
            emotion_dist[emotion_value] = row["cnt"]

        # Transformer detected emotion distribution
        detected_emotion_dist: Dict[str, int] = {}

        cur.execute(
            """
            SELECT analysis_metadata
            FROM analysis_results
            WHERE user_id = %s;
            """,
            (user_id,)
        )

        for row in cur.fetchall():
            transformer_summary = _transformer_history_summary(
                row.get("analysis_metadata")
            )

            for prediction in transformer_summary["detected_emotions"]:
                emotion = prediction["emotion"].strip().lower()

                if emotion:
                    detected_emotion_dist[emotion] = (
                        detected_emotion_dist.get(emotion, 0) + 1
                    )

        # Most frequent emotion
        if total_analyses > 0 and emotion_dist:
            most_frequent_emotion = max(
                emotion_dist,
                key=emotion_dist.get
            )
        else:
            most_frequent_emotion = "None yet"

        # Sentiment trends
        cur.execute(
            """
            SELECT id, sentiment, compound_score, created_at
            FROM analysis_results
            WHERE user_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT 30;
            """,
            (user_id,)
        )

        trend_rows = cur.fetchall()

        # Recent five analyses
        cur.execute(
            """
            SELECT
                id,
                user_id,
                original_text,
                sentiment,
                primary_emotion,
                created_at,
                positive_score,
                negative_score,
                neutral_score,
                compound_score,
                analysis_metadata
            FROM analysis_results
            WHERE user_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT 5;
            """,
            (user_id,)
        )

        recent_rows = cur.fetchall()

    # Prepare recent analysis records
    recent_analyses = []

    for r in recent_rows:
        original_text = r["original_text"] or ""

        recent_analyses.append({
            "id": r["id"],
            "user_id": r["user_id"],
            "original_text": (
                original_text[:120]
                + ("..." if len(original_text) > 120 else "")
            ),
            "sentiment": r["sentiment"],
            "primary_emotion": r["primary_emotion"],
            "compound_score": float(r["compound_score"]),
            "created_at": str(r["created_at"])
            if r.get("created_at") else None,
            **_transformer_history_summary(
                r.get("analysis_metadata")
            )
        })

    # Prepare sentiment trend records
    sentiment_trends = [
        {
            "analysis_id": row["id"],
            "created_at": str(row["created_at"])
            if row.get("created_at") else None,
            "sentiment": row["sentiment"],
            "compound_score": float(row["compound_score"])
        }
        for row in reversed(trend_rows)
    ]

    return DashboardStatsResponse(
        total_analyses=total_analyses,
        most_frequent_emotion=most_frequent_emotion,
        sentiment_distribution=sentiment_dist,
        emotion_distribution=emotion_dist,
        detected_emotion_distribution=dict(
            sorted(detected_emotion_dist.items())
        ),
        sentiment_trends=sentiment_trends,
        recent_analyses=recent_analyses
    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=True
    )
