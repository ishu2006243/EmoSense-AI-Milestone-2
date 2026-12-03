
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(
    title="EmoSense AI - Feedback API",
    version="1.2"
)

class FeedbackRequest(BaseModel):
    user_id: int
    analysis_id: int
    recommendation_id: str
    is_helpful: bool
    rating: int = Field(ge=1, le=5)
    comment: Optional[str] = None

feedback_records = []

@app.get("/")
def home():
    return {"message": "EmoSense AI Feedback API is running!"}

@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    record = {
        "feedback_id": len(feedback_records) + 1,
        "user_id": feedback.user_id,
        "analysis_id": feedback.analysis_id,
        "recommendation_id": feedback.recommendation_id,
        "is_helpful": feedback.is_helpful,
        "rating": feedback.rating,
        "comment": feedback.comment
    }

    feedback_records.append(record)

    return {
        "message": "Feedback submitted successfully!",
        "feedback": record
    }

@app.get("/feedback")
def get_feedback():
    return {
        "total_feedback": len(feedback_records),
        "records": feedback_records
    }

@app.get("/feedback/analytics")
def feedback_analytics():

    total = len(feedback_records)

    if total == 0:
        return {
            "total_feedback": 0,
            "average_rating": 0,
            "helpful_percentage": 0,
            "not_helpful_percentage": 0,
            "rating_distribution": {
                str(i): 0 for i in range(1, 6)
            }
        }

    helpful = sum(
        1 for item in feedback_records
        if item["is_helpful"]
    )

    average_rating = sum(
        item["rating"] for item in feedback_records
    ) / total

    distribution = {
        str(i): sum(
            1 for item in feedback_records
            if item["rating"] == i
        )
        for i in range(1, 6)
    }

    return {
        "total_feedback": total,
        "average_rating": round(average_rating, 2),
        "helpful_percentage": round(
            helpful / total * 100, 2
        ),
        "not_helpful_percentage": round(
            (total - helpful) / total * 100, 2
        ),
        "rating_distribution": distribution
    }
