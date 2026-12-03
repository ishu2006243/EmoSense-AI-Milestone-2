# Architecture

This document describes the current repository structure and data flow. It is not a deployment diagram for a hosted environment.

## System architecture

```mermaid
flowchart LR
    User["User"] --> Browser["React 18 web app<br/>Vite + React Router"]
    Browser -->|JSON and download requests<br/>Bearer JWT| API["FastAPI application"]
    API --> CSV["CSV export response"]
    API --> PDF["ReportLab PDF export response"]
    API --> Auth["Authentication<br/>bcrypt + JWT"]
    API --> History["History and dashboard routes"]
    API --> Feedback["Feedback routes"]
    API --> Analysis["Analysis orchestration"]
    Analysis --> Sentiment["VADER sentiment"]
    Analysis --> Baseline["Lexical emotion baseline"]
    Analysis -. optional configured checkpoint .-> Transformer["Local GoEmotions transformer"]
    Analysis --> Recommender["Recommendation selection"]
    Auth --> DB["Database adapter"]
    History --> DB
    Feedback --> DB
    Analysis --> DB
    DB --> MySQL["MySQL"]
    DB -. local/unavailable MySQL fallback .-> SQLite["Persistent SQLite"]
    Streamlit["Optional Streamlit feedback dashboard"] -->|Login and feedback API calls| API
    Training["ML training/evaluation scripts"] --> Artifact["Local checkpoint artifact"]
    Artifact -. local model directory .-> Transformer
```

The browser does not connect directly to the database. The Streamlit feedback dashboard also uses the FastAPI login and feedback routes rather than opening a database connection.

## AI/ML and recommendation workflow

```mermaid
flowchart TD
    Text["User text + explicit consent"] --> Validate["Validate request and clean/preprocess text"]
    Validate --> Safety["Urgent-safety pattern check"]
    Validate --> VADER["VADER polarity and positive/negative/neutral/compound scores"]
    Validate --> Lexical["Lexical six-category emotion estimate"]
    Validate --> Optional{"Compatible local transformer available?"}
    Optional -->|No| SelectLex["Use lexical emotion scores"]
    Optional -->|Yes| GoEmotions["28-label sigmoid scores"]
    GoEmotions --> Map["Map scores to application emotion categories"]
    Map --> SelectTransformer["Select primary mapped emotion"]
    Safety -->|Triggered| SafetyGuidance["Suppress normal recommendations<br/>Return safety guidance"]
    Safety -->|Not triggered| RecChoice{"Transformer available?"}
    SelectLex --> RecChoice
    SelectTransformer --> RecChoice
    RecChoice -->|Yes| TopThree["Choose recommendation content from top transformer labels"]
    RecChoice -->|No| LexRecommendations["Choose content from lexical primary emotion"]
    TopThree --> Attach["Attach recommendation identifiers"]
    LexRecommendations --> Attach
    SafetyGuidance --> Save["Persist result and metadata for authenticated user"]
    Attach --> Save
    Save --> Response["Return scores, predictions, explanation, recommendations"]
```

The transformer branch is optional and depends on a compatible local checkpoint. The training setup is multi-label (sigmoid outputs with binary cross-entropy); the API's recommendation branch uses the available transformer label scores, otherwise the lexical primary emotion. An urgent-safety trigger takes precedence over ordinary recommendations. These outputs are estimates, not clinical advice.

Current evaluation reports mark model selection smoke-only/not promotable and state that full-split training was not completed. See [`../reports/milestone2.md`](../reports/milestone2.md) and [`../reports/selected_model.json`](../reports/selected_model.json); the flow diagram does not imply a validated model artifact.

## API communication flow

```mermaid
sequenceDiagram
    actor User
    participant UI as React frontend
    participant API as FastAPI
    participant Auth as JWT validation
    participant DB as MySQL / SQLite

    User->>UI: Register or sign in
    UI->>API: POST /register or POST /login
    API-->>UI: access_token + user profile
    UI->>API: Protected request + Authorization: Bearer token
    API->>Auth: Verify signature, expiry, and subject
    Auth-->>API: Authenticated user ID
    API->>DB: Execute query using authenticated user ID
    DB-->>API: Only that user's rows
    API-->>UI: JSON result / downloadable file
    UI-->>User: Render history or save CSV/PDF
```

Record and export queries derive `user_id` from the validated JWT dependency. API callers do not choose a user ID in the request; analysis history, dashboard statistics, feedback, CSV, and PDF operations are scoped to the current account.

## Database interaction and entities

```mermaid
erDiagram
    USERS ||--o{ ANALYSIS_RESULTS : owns
    USERS ||--o{ RECOMMENDATION_FEEDBACK : submits
    ANALYSIS_RESULTS ||--o{ RECOMMENDATION_FEEDBACK : receives

    USERS {
        int id PK
        string name
        string email UK
        string password_hash
        timestamp created_at
    }

    ANALYSIS_RESULTS {
        int id PK
        int user_id FK
        text original_text
        text processed_text
        string sentiment
        float positive_score
        float negative_score
        float neutral_score
        float compound_score
        string primary_emotion
        json emotion_scores
        json recommendations
        json analysis_metadata
        timestamp created_at
    }

    RECOMMENDATION_FEEDBACK {
        int feedback_id PK
        int user_id FK
        int analysis_id FK
        string recommendation_id
        boolean is_helpful
        int rating
        text comment
        timestamp created_at
    }
```

The canonical MySQL definitions are in [`../database/schema.sql`](../database/schema.sql). Foreign keys cascade when a user or analysis is deleted. Analysis metadata, emotion scores, and recommendations are stored as JSON columns in MySQL. SQLite is the local fallback; backend test fixtures use isolated test databases.

## Repository components

| Component | Responsibility |
|---|---|
| `frontend/src/` | React routes/pages, authentication context, API client, history search/filters, dashboard, and export controls |
| `backend/main.py` | FastAPI routes, request orchestration, current-user scoping, history/dashboard queries, and exports |
| `backend/auth.py` | Password hashing, JWT creation/validation, and OAuth2 bearer dependency |
| `backend/database.py` | Existing MySQL/SQLite database abstraction and connection/cursor helpers |
| `backend/models.py` | Pydantic request and response schemas |
| `backend/sentiment.py`, `backend/emotion_detection.py` | VADER sentiment and lexical emotion behavior |
| `backend/transformer_emotion.py` | Optional local transformer loading and inference |
| `backend/recommendations.py`, `backend/safety.py` | Recommendation selection and urgent-safety trigger/guidance |
| `database/` | Schema and database initialization/health-check script |
| `ml/` | GoEmotions configuration, dataset preparation, training, and evaluation |
| `dashboard/` | Optional Streamlit feedback analytics UI calling the API |
| `backend/tests/`, `frontend/tests/` | Backend and frontend automated tests |

## Storage and privacy notes

Original text and generated analysis data are persisted. Treat database records, backups, logs, and exported reports as sensitive personal data. Production operators should establish consent, retention, access, deletion, and backup policies and avoid logging text or bearer tokens.
