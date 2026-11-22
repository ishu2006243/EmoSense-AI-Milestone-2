import urllib.request
import json
import sys

BASE_URL = "http://127.0.0.1:8000"

def post(url, data, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{BASE_URL}{url}", data=json.dumps(data).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get(url, token=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{BASE_URL}{url}", headers=headers, method="GET")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def test_full_pipeline():
    print("=== 1. Testing Registration ===")
    import random
    rand_id = random.randint(1000, 9999)
    email = f"student_{rand_id}@emosense.ai"
    reg_data = {"name": "College Student", "email": email, "password": "CollegePassword123!", "confirm_password": "CollegePassword123!"}
    reg_res = post("/register", reg_data)
    token = reg_res["access_token"]
    print("Registration successful! User:", reg_res["user"]["name"], "Email:", email)

    print("\n=== 2. Testing Login ===")
    login_res = post("/login", {"email": email, "password": "CollegePassword123!"})
    assert login_res["access_token"] is not None
    print("Login successful! Token generated.")

    print("\n=== 3. Testing Text Analysis & AI Recommendations ===")
    sample_text = (
        "I was feeling quite stressed and anxious about my upcoming college exams, "
        "but after talking with my friends and taking a brisk walk in the park, "
        "I feel much more peaceful, relieved, and motivated."
    )
    analysis_res = post("/analyze", {"text": sample_text, "consent": True}, token=token)
    print("Primary Emotion:", analysis_res["primary_emotion"])
    print("Sentiment:", analysis_res["sentiment"], f"(Compound Score: {analysis_res['compound_score']})")
    print("Emotion Scores:", analysis_res["emotion_scores"])
    print("Recommendations Count:", len(analysis_res["recommendations"]))
    for i, rec in enumerate(analysis_res["recommendations"], 1):
        print(f"  {i}. [{rec['category']}] {rec['title']}: {rec['description']}")

    print("\n=== 4. Testing History Retrieval ===")
    history = get("/analysis-history", token=token)
    print("Total history items:", len(history))
    assert len(history) >= 1
    print("Latest recorded text snippet:", history[0]["original_text"][:60], "...")

    print("\n=== 5. Testing Dashboard Stats ===")
    stats = get("/dashboard/stats", token=token)
    print("Dashboard Total Analyses:", stats["total_analyses"])
    print("Most Frequent Emotion:", stats["most_frequent_emotion"])
    print("Sentiment Distribution:", stats["sentiment_distribution"])
    print("Emotion Distribution:", stats["emotion_distribution"])

    print("\n=== 6. Testing User Isolation ===")
    user2_email = f"other_{rand_id}@emosense.ai"
    reg2 = post("/register", {"name": "Other User", "email": user2_email, "password": "OtherPassword123!", "confirm_password": "OtherPassword123!"})
    token2 = reg2["access_token"]
    user2_history = get("/analysis-history", token=token2)
    assert len(user2_history) == 0
    print("User isolation verified! User 2 cannot see User 1's history (count = 0).")

    print("\n=======================================================")
    print("ALL 6 END-TO-END ACCEPTANCE TESTS PASSED FLAWLESSLY!")
    print("=======================================================")

if __name__ == "__main__":
    test_full_pipeline()
