# API reference

The API is implemented in `backend/main.py`. Local development defaults to `http://127.0.0.1:8000`; interactive OpenAPI/Swagger documentation is available at `/docs`.

Unless stated otherwise, responses use JSON. Protected endpoints require:

```http
Authorization: Bearer <access_token>
```

The token is returned by registration/login. Protected records are scoped to the user encoded in the validated token; callers do not provide a `user_id` to choose whose records to access.

## Shared behavior

- Invalid or missing authentication returns `401 Unauthorized`.
- Invalid request fields/query values are rejected by FastAPI/Pydantic, normally with `422 Unprocessable Entity`.
- Access to a missing record or a record/recommendation not owned by the caller returns `404 Not Found`.
- Analysis text must be 2–5,000 characters and the request must include `consent: true`.
- History supports sentiment and primary-emotion filters plus pagination. Date filtering is currently performed by the frontend against the returned history; there is no server-side date-range query parameter.

## Health

### `GET /`

Authentication: none. Returns a welcome/status message and the Swagger path.

Example request:

```http
GET /
```

Example response:

```json
{
  "message": "Welcome to EmoSense AI — Personalized Well-Being Through AI-Powered Emotional Analysis.",
  "status": "online",
  "docs": "/docs"
}
```

### `GET /health`

Authentication: none. Checks the active database connection.

Example request:

```http
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "service": "EmoSense AI Backend",
  "database_connected": true,
  "database_details": "Database is available."
}
```

`status` can be `healthy` or `degraded`. The details string depends on the active database/health result.

## Authentication

### `POST /register`

Authentication: none. Creates an account and returns a JWT. `name` must be 2–100 characters, `email` must be valid, `password` must be 8–128 characters, and `confirm_password` must match.

Example request:

```json
{
  "name": "Example User",
  "email": "user@example.test",
  "password": "<choose-a-password>",
  "confirm_password": "<choose-a-password>"
}
```

Success status: `201 Created`.

Example response:

```json
{
  "access_token": "<JWT access token>",
  "token_type": "bearer",
  "user": {
    "id": 12,
    "name": "Example User",
    "email": "user@example.test",
    "created_at": "2025-01-15 12:00:00"
  }
}
```

The response token value above is a placeholder, not a usable credential. Duplicate email addresses return `400`.

### `POST /login`

Authentication: none. JSON login used by the React frontend.

Example request:

```json
{
  "email": "user@example.test",
  "password": "<account-password>"
}
```

Success status: `200 OK`. Returns the same `access_token`, `token_type`, and `user` structure as `/register`. Invalid credentials return `401`.

### `POST /login-swagger`

Authentication: none. Form-based login used by Swagger's OAuth2 authorization flow. Send `application/x-www-form-urlencoded` fields `username` (the account email) and `password`.

Example request:

```text
username=user@example.test&password=<account-password>
```

Success status: `200 OK`. Returns the same token response structure as `/login`.

### `GET /me`

Authentication: Bearer token required. Returns the current account profile.

Example request:

```http
GET /me
Authorization: Bearer <access_token>
```

Example response:

```json
{
  "id": 12,
  "name": "Example User",
  "email": "user@example.test",
  "created_at": "2025-01-15 12:00:00"
}
```

## Analysis

### `POST /analyze`

Authentication: Bearer token required. Analyzes and stores the text for the authenticated account.

Request JSON:

| Field | Type | Constraints |
|---|---|---|
| `text` | string | 2–5,000 characters; whitespace-only text is rejected |
| `consent` | boolean | Required and must be `true` |

Example request:

```json
{
  "text": "I feel proud of the progress I made this week.",
  "consent": true
}
```

Success status: `201 Created`. The full response contains the analysis and stored record identifiers:

```json
{
  "id": 101,
  "user_id": 12,
  "original_text": "I feel proud of the progress I made this week.",
  "processed_text": "i feel proud of the progress i made this week",
  "sentiment": "positive",
  "positive_score": 0.4,
  "negative_score": 0.0,
  "neutral_score": 0.6,
  "compound_score": 0.6249,
  "primary_emotion": "happiness",
  "emotion_scores": {
    "happiness": 0.72,
    "sadness": 0.02,
    "anger": 0.01,
    "fear": 0.03,
    "surprise": 0.08,
    "neutral": 0.14
  },
  "recommendations": [
    {
      "category": "Reflection",
      "title": "Record what went well",
      "description": "Take a moment to note the progress you made.",
      "action_steps": ["Write down one specific thing you accomplished."],
      "recommendation_id": "REC-EXAMPLE123",
      "id": "REC-EXAMPLE123"
    }
  ],
  "explanation": {
    "emotion_explanation": "Example explanatory text.",
    "confidence": 0.72,
    "sentiment_drivers": ["proud", "progress"],
    "disclaimer": "AI-generated estimates are not a clinical diagnosis.",
    "model": "lexical baseline"
  },
  "analysis_metadata": {
    "consent_given": true,
    "baseline": {
      "primary_emotion": "happiness",
      "emotion_scores": {
        "happiness": 0.72,
        "sadness": 0.02,
        "anger": 0.01,
        "fear": 0.03,
        "surprise": 0.08,
        "neutral": 0.14
      }
    },
    "transformer": {
      "available": false,
      "model": null,
      "message": null,
      "threshold": 0.5,
      "predictions": [],
      "scores": {},
      "emotion_scores": {},
      "mapped_scores": {}
    },
    "urgent_safety": {
      "triggered": false,
      "message": "Example safety message.",
      "india_emergency_number": "112",
      "guidance": []
    }
  },
  "created_at": "2025-01-15 12:00:00"
}
```

Values above are illustrative; actual scores, recommendation content, and metadata depend on the input and model availability. Recommendation objects may vary between the lexical recommendation catalog and transformer-driven recommendation bank. The response distinguishes VADER sentiment scores from emotion scores. If an urgent-safety trigger is activated, the normal recommendation list is suppressed and safety guidance is returned.

### `GET /analysis-history`

Authentication: Bearer token required. Lists only the caller's records, newest first. Optional query parameters:

| Parameter | Type | Default / constraints |
|---|---|---|
| `sentiment` | string | Optional; compared case-insensitively with `positive`, `negative`, or `neutral` |
| `emotion` | string | Optional; compared case-insensitively with `primary_emotion` |
| `limit` | integer | Default 50; range 1–200 |
| `offset` | integer | Default 0; must be non-negative |

Example request:

```http
GET /analysis-history?sentiment=positive&emotion=happiness&limit=20&offset=0
Authorization: Bearer <access_token>
```

Example response:

```json
[
  {
    "id": 101,
    "user_id": 12,
    "original_text": "I feel proud of my progress.",
    "processed_text": "i feel proud of my progress",
    "sentiment": "positive",
    "positive_score": 0.4,
    "negative_score": 0.0,
    "neutral_score": 0.6,
    "compound_score": 0.6249,
    "primary_emotion": "happiness",
    "emotion_scores": {"happiness": 0.72, "sadness": 0.02, "anger": 0.01, "fear": 0.03, "surprise": 0.08, "neutral": 0.14},
    "recommendations": [],
    "analysis_metadata": {},
    "created_at": "2025-01-15 12:00:00"
  }
]
```

An empty history returns `[]`.

### `GET /analysis-history/{analysis_id}`

Authentication: Bearer token required. `analysis_id` must be a positive integer. Returns the record only if it belongs to the authenticated user.

Example request:

```http
GET /analysis-history/101
Authorization: Bearer <access_token>
```

Example response:

```json
{
  "id": 101,
  "user_id": 12,
  "original_text": "I feel proud of the progress I made this week.",
  "processed_text": "i feel proud of the progress i made this week",
  "sentiment": "positive",
  "positive_score": 0.4,
  "negative_score": 0.0,
  "neutral_score": 0.6,
  "compound_score": 0.6249,
  "primary_emotion": "happiness",
  "emotion_scores": {
    "happiness": 0.72,
    "sadness": 0.02,
    "anger": 0.01,
    "fear": 0.03,
    "surprise": 0.08,
    "neutral": 0.14
  },
  "recommendations": [],
  "analysis_metadata": {},
  "created_at": "2025-01-15 12:00:00"
}
```

If the record does not exist or is owned by another user, the API returns `404`; it does not return another user's data.

### `DELETE /analysis-history/{analysis_id}`

Authentication: Bearer token required. Deletes the specified record only if owned by the caller. Related feedback is subject to the database's configured cascade behavior.

Example request:

```http
DELETE /analysis-history/101
Authorization: Bearer <access_token>
```

Example response:

```json
{
  "message": "Analysis record successfully deleted.",
  "id": 101
}
```

## Export

### `GET /analysis-history/export/csv`

Authentication: Bearer token required. Downloads all available analysis records belonging to the caller. No request body or query parameters are required.

Example request:

```http
GET /analysis-history/export/csv
Authorization: Bearer <access_token>
```

Success response: `200 OK`, `Content-Type: text/csv`, and `Content-Disposition: attachment; filename="analysis_history.csv"`. CSV columns are:

```text
Analysis ID, User ID, Original Text, Processed Text, Sentiment,
Positive Score, Negative Score, Neutral Score, Compound Score,
Primary Emotion, Emotion Scores, Recommendations, Created At
```

Emotion scores and recommendations are safely serialized within their CSV cells. An empty history still returns a valid CSV with its header row.

PowerShell can use the native `curl.exe` binary to save the response:

```powershell
curl.exe -H "Authorization: Bearer <access_token>" `
  http://127.0.0.1:8000/analysis-history/export/csv `
  --output analysis_history.csv
```

### `GET /analysis-history/export/pdf`

Authentication: Bearer token required. Downloads a ReportLab PDF report containing the caller's analysis records, report generation time, emotion/sentiment scores, recommendations, and AI explanation when available. It includes page numbers and a no-records message for empty history.

Example request:

```http
GET /analysis-history/export/pdf
Authorization: Bearer <access_token>
```

Success response: `200 OK`, `Content-Type: application/pdf`, and `Content-Disposition: attachment; filename="analysis_history.pdf"`.

```powershell
curl.exe -H "Authorization: Bearer <access_token>" `
  http://127.0.0.1:8000/analysis-history/export/pdf `
  --output analysis_history.pdf
```

## Dashboard

### `GET /dashboard/stats`

Authentication: Bearer token required. Returns aggregate and recent analysis information for the caller.

Example request:

```http
GET /dashboard/stats
Authorization: Bearer <access_token>
```

Example response:

```json
{
  "total_analyses": 1,
  "most_frequent_emotion": "happiness",
  "sentiment_distribution": {
    "positive": 1,
    "negative": 0,
    "neutral": 0
  },
  "emotion_distribution": {
    "happiness": 1,
    "sadness": 0,
    "anger": 0,
    "fear": 0,
    "surprise": 0,
    "neutral": 0
  },
  "detected_emotion_distribution": {
    "joy": 1,
    "pride": 1
  },
  "sentiment_trends": [
    {
      "analysis_id": 101,
      "created_at": "2025-01-15 12:00:00",
      "sentiment": "positive",
      "compound_score": 0.6249
    }
  ],
  "recent_analyses": [
    {
      "id": 101,
      "user_id": 12,
      "original_text": "I feel proud of the progress I made this week.",
      "sentiment": "positive",
      "primary_emotion": "happiness",
      "compound_score": 0.6249,
      "created_at": "2025-01-15 12:00:00",
      "model_used": "Lexical baseline",
      "detected_emotions": []
    }
  ]
}
```

The recent list is limited to five records and trend points to the latest thirty. Transformer summary fields depend on stored metadata.

## Recommendation feedback

### `POST /feedback`

Authentication: Bearer token required. Feedback is accepted only for an analysis and recommendation owned by the current user.

Request JSON:

| Field | Type | Constraints |
|---|---|---|
| `analysis_id` | integer | Greater than 0 |
| `recommendation_id` | string | Non-empty after trimming; maximum 100 characters; must match a recommendation ID in that analysis |
| `is_helpful` | boolean | Required |
| `rating` | integer | 1–5 |
| `comment` | string or `null` | Optional; maximum 1,000 characters |

Example request:

```json
{
  "analysis_id": 101,
  "recommendation_id": "REC-EXAMPLE123",
  "is_helpful": true,
  "rating": 5,
  "comment": "This was useful."
}
```

Example response:

```json
{
  "message": "Feedback submitted successfully.",
  "feedback_id": 55,
  "analysis_id": 101,
  "recommendation_id": "REC-EXAMPLE123",
  "is_helpful": true,
  "rating": 5,
  "comment": "This was useful.",
  "created_at": "2025-01-15 12:10:00"
}
```

### `GET /feedback`

Authentication: Bearer token required. Returns the caller's feedback records, newest first.

Query parameters: `limit` (default 50, 1–200) and `offset` (default 0, non-negative).

Example request:

```http
GET /feedback?limit=50&offset=0
Authorization: Bearer <access_token>
```

Example response:

```json
[
  {
    "feedback_id": 55,
    "analysis_id": 101,
    "recommendation_id": "REC-EXAMPLE123",
    "is_helpful": true,
    "rating": 5,
    "comment": "This was useful.",
    "created_at": "2025-01-15 12:10:00"
  }
]
```

### `GET /feedback/analytics`

Authentication: Bearer token required. Returns aggregates for the caller's feedback only. No parameters or body.

Example request:

```http
GET /feedback/analytics
Authorization: Bearer <access_token>
```

Example response:

```json
{
  "total_feedback": 1,
  "average_rating": 5.0,
  "helpful_count": 1,
  "not_helpful_count": 0,
  "helpful_percentage": 100.0,
  "not_helpful_percentage": 0.0,
  "rating_distribution": {
    "1": 0,
    "2": 0,
    "3": 0,
    "4": 0,
    "5": 1
  }
}
```

## Swagger authentication

1. Start the backend and open `http://127.0.0.1:8000/docs`.
2. Select **Authorize**.
3. Use the Swagger OAuth2 form with the account email as `username` and the account password.
4. Swagger obtains a token through `/login-swagger` and attaches it to protected requests.

The frontend uses JSON `/login` and sends the returned token as a Bearer token. Never share or commit a real token.
