# EmoSense AI — AI-Powered Emotional Tone Analyzer and Well-Being Recommendation System

**Tagline:** *Personalized Well-Being Through AI-Powered Emotional Analysis.*

---

## 📖 Overview

**EmoSense AI** is a full-stack, privacy-conscious artificial intelligence platform designed to analyze textual reflections, journal entries, and personal messages. It decomposes text into:

1. **Multi-Dimensional Sentiment Valence:** Positive, negative, neutral, and compound scores computed via NLTK VADER.
2. **Emotion Classification:** The Milestone 1 lexical engine provides six affective dimensions (**Happiness**, **Sadness**, **Anger**, **Fear/Anxiety**, **Surprise**, and **Neutral**) with negation and intensifier handling. Milestone 2 adds optional multi-label GoEmotions inference from a locally supplied, fine-tuned BERT or DistilBERT checkpoint.
3. **Personalized Well-Being Recommendations:** Clinically inspired, supportive actions—such as 4-7-8 somatic breathing, sensory grounding (5-4-3-2-1), cognitive reframing, and reflective journaling prompts—tailored directly to the detected emotional state.
4. **Data Isolation & Visual Analytics:** Authenticated personal history, timeline trends, emotion distribution bar charts, and sentiment breakdown pie charts powered by Recharts.

---

## 🛠 Technology Stack

### Frontend
- **React (v18)** with **Vite** for rapid bundling
- **JavaScript (ES6+)**
- **React Router (v6)** for client-side routing
- **Vanilla CSS** with a soft lavender (`#EDE8F5`), white, and deep-purple (`#2D1E40`) theme
- **Recharts** for responsive charts and data visualization
- **Vitest** for frontend API-client tests
- **Lucide React** for icons

### Backend
- **Python (3.10+)**
- **FastAPI** for high-performance RESTful APIs
- **Uvicorn** ASGI web server
- **Pydantic (v2)** for data validation and schemas
- **PyJWT** for stateless JWT token authentication
- **bcrypt** for salted password hashing

### Database
- **MySQL 8.0+**
- **mysql-connector-python**
- *Zero-friction fallback:* Built-in persistent SQLite database adapter if MySQL credentials are not yet configured or during offline testing.

### AI & Natural Language Processing
- **NLTK VADER** (`SentimentIntensityAnalyzer`) for valence polarity
- **Lexical Affective NLP Engine** with negation parsing, intensifier scaling, and explainability
- **PyTorch and Hugging Face Transformers** for optional local BERT/DistilBERT multi-label emotion inference
- **GoEmotions training and evaluation utilities** in `ml/`; inference requires a separately validated checkpoint
- **Curated Well-Being Recommendation Engine** providing step-by-step mindful practices

---

## 📂 Project Structure

```text
EmoSense-AI/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── EmotionBadge.jsx
│   │   │   ├── Footer.jsx
│   │   │   ├── LoadingSpinner.jsx
│   │   │   ├── Navbar.jsx
│   │   │   ├── ProtectedRoute.jsx
│   │   │   ├── SentimentIndicator.jsx
│   │   │   └── StatCard.jsx
│   │   ├── context/
│   │   │   └── AuthContext.jsx
│   │   ├── pages/
│   │   │   ├── AnalyzePage.jsx
│   │   │   ├── DashboardPage.jsx
│   │   │   ├── HistoryPage.jsx
│   │   │   ├── LandingPage.jsx
│   │   │   ├── LoginPage.jsx
│   │   │   ├── RegisterPage.jsx
│   │   │   └── ResultsPage.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.css
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   ├── .env.example
│   ├── package-lock.json
│   └── tests/api.test.js
├── backend/
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── conftest.py
│   │   ├── test_analysis.py
│   │   ├── test_api.py
│   │   ├── test_auth.py
│   │   └── test_transformer_emotion.py
│   ├── auth.py
│   ├── database.py
│   ├── emotion_detection.py
│   ├── main.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── recommendations.py
│   ├── requirements.txt
│   ├── sentiment.py
│   ├── transformer_emotion.py
│   └── .env.example
├── database/
│   ├── schema.sql
│   └── init_db.py
├── ml/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train_bert.py
│   ├── train_distilbert.py
│   ├── compare_models.py
│   └── evaluation.py
├── models/
│   ├── bert/                     # Smoke-run checkpoint; not promoted
│   ├── distilbert/                # Smoke-run checkpoint; not promoted
│   └── selected_emotion_model/    # Place the validated Colab model here
├── data/go_emotions/              # Cached dataset splits
├── reports/                       # Evaluation and Milestone 2 reports
├── .gitignore
├── README.md
└── start_project.bat
```

Local `.env` files are intentionally excluded from the project tree and should not be committed.

---

## 🚀 Step-by-Step Installation & Setup

### Prerequisites
1. **Python 3.10+**: Download from [python.org](https://www.python.org/). Check `Add Python to PATH` during installation.
2. **Node.js 18+ (LTS)**: Download from [nodejs.org](https://nodejs.org/).
3. **MySQL Server 8.0+** *(Optional if using SQLite fallback)*: Ensure MySQL service is running.

---

### Step 1: Configure Database (MySQL)

1. Open your MySQL CLI or MySQL Workbench:
   ```bash
   mysql -u root -p
   ```
2. Execute the schema file located at `database/schema.sql`:
   ```sql
   SOURCE database/schema.sql;
   ```
   *Or paste the contents of `database/schema.sql` directly into MySQL Workbench.*

---

### Step 2: Configure Environment Variables

#### Backend (`backend/.env`):
Create `backend/.env` (or copy `backend/.env.example`). Set `EMOSENSE_MODEL_DIR` to the local directory containing the trained checkpoint; a relative path is resolved from the project root:
```env
# Database Configuration
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_NAME=emosense_db

# Security & Secrets
MOODMENTOR_SECRET_KEY=your_super_secret_jwt_key_here
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=1440

# Server & CORS
PORT=8000
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

# Local GoEmotions model checkpoint
EMOSENSE_MODEL_DIR=backend/models/selected_emotion_model
```

#### Frontend (`frontend/.env`):
Create `frontend/.env` (or copy `frontend/.env.example`):
```env
VITE_API_BASE_URL=http://localhost:8000
```

---

### Step 3: Backend Setup & Virtual Environment (Windows)

1. Open a terminal in the project root:
   ```powershell
   cd c:\Users\ramya\OneDrive\Desktop\EmoSense-AI
   ```
2. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install backend dependencies:
   ```powershell
   pip install -r backend/requirements.txt
   ```
4. Verify database connectivity:
   ```powershell
   python database/init_db.py
   ```

---

### Step 4: Frontend Setup

1. In a second terminal window:
   ```powershell
   cd frontend
   npm install
   ```

---

### Step 5: Running the Applications

#### Option A: One-Click Startup (Recommended for Windows)
Simply double-click:
```text
start_project.bat
```
This automatically verifies dependencies and launches both the backend and frontend in separate terminals!

#### Option B: Manual Startup

**Terminal 1 — Backend:**
```powershell
cd backend
..\.venv\Scripts\Activate.ps1
uvicorn main:app --reload --port 8000
```
- API Root: `http://localhost:8000`
- Swagger Interactive Documentation: `http://localhost:8000/docs`

**Terminal 2 — Frontend:**
```powershell
cd frontend
npm run dev
```
- Web Application: `http://localhost:5173`

---

## 🧪 Automated Testing

The backend tests cover authentication, user isolation, VADER and lexical emotion behavior, mocked transformer loading/inference, empty/no-label cases, API validation, persistence, history, dashboard analytics, and the OpenAPI schema. Transformer unit tests use isolated mock models; they do not supply or simulate production weights.

Run the backend tests from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Run frontend API-client tests and the production build:

```powershell
Set-Location .\frontend
npm test
npm run build
```

## Milestone 2: GoEmotions

See [reports/milestone2.md](reports/milestone2.md) for the dataset, training/evaluation status, limitations, and experiment commands. GoEmotions files are cached under `data/go_emotions/`; the EDA can be rerun with:

```powershell
.\.venv\Scripts\python.exe -m ml.data_exploration
```

The `models/bert/` and `models/distilbert/` folders currently contain **smoke-run checkpoints only**. They are not validated/promoted application models and must not be presented as trained production results. Full-data training and evaluation remain separate model-development work; no accuracy claim is made here.

### Supplying a validated Colab model

Copy the contents of the trained BERT or DistilBERT checkpoint into:

```text
backend/models/selected_emotion_model/
```

The directory must include the model configuration, weights (`model.safetensors` or `pytorch_model.bin`), and the tokenizer files required by that checkpoint (`tokenizer.json` and/or vocabulary and tokenizer configuration files). The configuration should contain the 28 GoEmotions labels in `id2label` or `label2id`; alternatively, supply a `label_mapping.json` file. A `training_history.json` with `best_threshold` is optional.

If the checkpoint is in Google Drive, make sure the folder is available locally (for example, synced with Google Drive for desktop), then point `EMOSENSE_MODEL_DIR` in `backend/.env` to that exact local `selected_emotion_model` directory. For example:

```env
EMOSENSE_MODEL_DIR=C:/Users/<your-user>/Google Drive/My Drive/EmoSense-AI-Milestone2/models/selected_emotion_model
```

The configured directory itself must contain `config.json`, the model weights, and the tokenizer files; a Drive folder name or cloud-only placeholder is not enough. The default local directory is `backend/models/selected_emotion_model`. If the checkpoint config contains generic `LABEL_0` through `LABEL_27` names, inference uses the same canonical output order defined by `ml/config.py` and the project BERT training script.

Inference is local-only, loads the checkpoint once, and selects CUDA when available or CPU otherwise. The default threshold is the checkpoint's stored `best_threshold`, or the configured default if there is no training history. Set these optional backend variables to override the defaults:

```env
EMOSENSE_MODEL_DIR=backend/models/selected_emotion_model
EMOSENSE_EMOTION_THRESHOLD=0.5
```

`EMOSENSE_EMOTION_THRESHOLD` must be between 0 and 1. Restart the backend after changing the checkpoint or environment. If the checkpoint is missing or invalid, the API reports that transformer inference is unavailable and continues using VADER plus the existing lexical emotion baseline. If no model emotion meets the threshold, the transformer prediction list remains empty; recommendations use the lexical baseline. Sigmoid scores are model probabilities and are not calibrated confidence.

After placing a real checkpoint, verify inference with:

```powershell
.\.venv\Scripts\python.exe -c "from dotenv import load_dotenv; load_dotenv('backend/.env'); from backend.transformer_emotion import predict_transformer_emotions; print(predict_transformer_emotions('I feel hopeful today.'))"
```

The command runs actual local inference only when a valid checkpoint is present; otherwise it returns the explicit unavailable result. Automated transformer unit tests use mock models and do not test the saved checkpoint or measure model quality.

New analysis requests require consent. Sentiment, transformer predictions, model details, and recommendations are stored in the user's existing `analysis_results.analysis_metadata` JSON field; no extra database migration is required for the current schema. Users can delete saved analyses from History.

---

## 🛡️ Key Features & Endpoints

| Method | Endpoint | Description | Protected |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | API status and root greeting | No |
| `GET` | `/health` | Service and database health check | No |
| `POST` | `/register` | Register new account with password hashing | No |
| `POST` | `/login` | Authenticate and obtain JWT token | No |
| `GET` | `/me` | Get authenticated user profile | **Yes** |
| `POST` | `/analyze` | VADER sentiment plus optional GoEmotions predictions and recommendations; save to history | **Yes** |
| `GET` | `/analysis-history` | View paginated personal history with sentiment filter | **Yes** |
| `GET` | `/analysis-history/{id}` | Retrieve individual reflection details (User isolated) | **Yes** |
| `DELETE`| `/analysis-history/{id}` | Delete individual record owned by user | **Yes** |
| `GET` | `/dashboard/stats` | Per-user emotion frequencies, recent analyses, and VADER sentiment trends | **Yes** |

`POST /analyze` requires a bearer token and accepts `text` (2–5,000 characters) and `consent: true`. Its response keeps VADER polarity and compound/positive/negative/neutral scores distinct from `analysis_metadata.transformer.predictions`, which contains thresholded GoEmotions labels and sigmoid scores when a checkpoint is available. Model availability and any missing-checkpoint message are also included. The endpoint remains documented in Swagger at `http://localhost:8000/docs`; no duplicate prediction route is needed.

### Milestone 2 submission screenshot checklist

- [ ] Analysis form with consent enabled and a real reflection entered.
- [ ] Results page showing **AI Emotion Analysis**, real detected labels and score bars from the validated local model.
- [ ] Results page showing the separate VADER sentiment and recommendations.
- [ ] Dashboard showing actual AI emotion frequency and VADER sentiment trend data.
- [ ] History page showing saved detections and the model used for each analysis.
- [ ] Swagger `/analyze` documentation and response schema.
- [ ] Backend health/database status and the signed-in dashboard.

Do not use illustrative values or smoke-checkpoint output as trained-model results. If the selected model is not available, capture the unavailable state honestly rather than fabricating labels.

---

## 🔧 Troubleshooting

1. **MySQL Password Error (`Access denied for user 'root'@'localhost'`):**
   - EmoSense AI automatically handles this by activating its persistent local SQLite database fallback so your application continues working without interruption!
   - When you are ready to connect MySQL, update `DB_PASSWORD` in `backend/.env` with your actual MySQL password and restart uvicorn.

2. **CORS Errors:**
   - Verify `CORS_ORIGINS` in `backend/.env` includes `http://localhost:5173`.
   - Verify `VITE_API_BASE_URL=http://localhost:8000` in `frontend/.env`.

3. **NLTK Lexicon Not Found:**
   - Pre-downloaded automatically. You can also manually trigger download via:
     ```python
     import nltk; nltk.download('vader_lexicon')
     ```

---

## 📄 License & Disclaimer

*Disclaimer:* EmoSense AI is an educational and self-reflection tool. It is not designed to provide clinical psychological diagnoses, therapy, or medical treatment.
