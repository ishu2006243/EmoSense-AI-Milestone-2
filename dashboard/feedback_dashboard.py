
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="EmoSense AI Analytics",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 EmoSense AI")
st.subheader("Recommendation Feedback Analytics Dashboard")

# Prototype feedback data
feedback_records = [
    {
        "feedback_id": 1,
        "user_id": 1,
        "recommendation_id": "REC-D03078C0F4",
        "is_helpful": True,
        "rating": 5,
        "comment": "Very useful recommendation."
    },
    {
        "feedback_id": 2,
        "user_id": 1,
        "recommendation_id": "REC-6179FCFB21",
        "is_helpful": False,
        "rating": 2,
        "comment": "Not suitable for me."
    }
]

df = pd.DataFrame(feedback_records)

# Summary metrics
total = len(df)
average_rating = df["rating"].mean() if total else 0
helpful = int(df["is_helpful"].sum()) if total else 0
not_helpful = total - helpful

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Feedback", total)
col2.metric("Average Rating", f"{average_rating:.2f}/5")
col3.metric("Helpful", f"{helpful / total * 100:.1f}%" if total else "0%")
col4.metric("Not Helpful", f"{not_helpful / total * 100:.1f}%" if total else "0%")

st.divider()

# Helpful feedback chart
st.subheader("Helpful vs Not Helpful")

helpful_df = pd.DataFrame({
    "Feedback": ["Helpful", "Not Helpful"],
    "Count": [helpful, not_helpful]
})

fig1 = px.pie(
    helpful_df,
    names="Feedback",
    values="Count",
    hole=0.4
)

st.plotly_chart(fig1, use_container_width=True)

# Rating distribution
st.subheader("Star Rating Distribution")

rating_df = (
    df["rating"]
    .value_counts()
    .reindex(range(1, 6), fill_value=0)
    .rename_axis("Rating")
    .reset_index(name="Count")
)

fig2 = px.bar(
    rating_df,
    x="Rating",
    y="Count",
    text="Count",
    title="Number of Ratings"
)

st.plotly_chart(fig2, use_container_width=True)

# Feedback table
st.subheader("User Feedback Records")

st.dataframe(df, use_container_width=True)

st.success("Feedback analytics dashboard loaded successfully!")
