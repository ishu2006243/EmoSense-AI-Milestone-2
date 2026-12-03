import math
import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st


API_BASE_URL = os.getenv(
    "EMOSENSE_API_BASE_URL",
    "http://localhost:8000",
).rstrip("/")
PAGE_SIZE = 200


def api_request(method, path, token=None, **kwargs):
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = httpx.request(
            method,
            f"{API_BASE_URL}{path}",
            headers=headers,
            timeout=15.0,
            **kwargs,
        )
    except httpx.RequestError as exc:
        raise RuntimeError(
            "Unable to connect to the EmoSense API. Check the backend URL "
            "and make sure the API is running."
        ) from exc

    if not response.is_success:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise RuntimeError(
            str(detail or f"EmoSense API returned HTTP {response.status_code}.")
        )

    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError("The EmoSense API returned invalid JSON.") from exc


st.set_page_config(
    page_title="EmoSense AI Feedback Analytics",
    layout="wide",
)
st.title("EmoSense AI")
st.subheader("Recommendation Feedback Analytics")

if "access_token" not in st.session_state:
    with st.form("login", clear_on_submit=True):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        try:
            login_result = api_request(
                "POST",
                "/login",
                json={"email": email, "password": password},
            )
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            st.session_state["access_token"] = login_result["access_token"]
            st.session_state["feedback_page"] = 1
            st.rerun()

    st.stop()

token = st.session_state["access_token"]
logout_col, _ = st.columns([1, 5])
if logout_col.button("Sign out"):
    del st.session_state["access_token"]
    st.session_state.pop("feedback_page", None)
    st.rerun()

try:
    analytics = api_request("GET", "/feedback/analytics", token=token)
    total = int(analytics["total_feedback"])
    page_count = max(1, math.ceil(total / PAGE_SIZE))
    if st.session_state.get("feedback_page", 1) > page_count:
        st.session_state["feedback_page"] = page_count

    page_col, _ = st.columns([1, 5])
    page = page_col.number_input(
        "Feedback page",
        min_value=1,
        max_value=page_count,
        step=1,
        key="feedback_page",
    )
    records = api_request(
        "GET",
        "/feedback",
        token=token,
        params={
            "limit": PAGE_SIZE,
            "offset": (int(page) - 1) * PAGE_SIZE,
        },
    )
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

if not isinstance(records, list):
    st.error("The EmoSense API returned an unexpected feedback record format.")
    st.stop()

helpful_count = int(analytics["helpful_count"])
not_helpful_count = int(analytics["not_helpful_count"])

metric_cols = st.columns(4)
metric_cols[0].metric("Total Feedback", total)
metric_cols[1].metric("Average Rating", f'{analytics["average_rating"]:.2f}/5')
metric_cols[2].metric("Helpful", f'{analytics["helpful_percentage"]:.1f}%')
metric_cols[3].metric("Not Helpful", f'{analytics["not_helpful_percentage"]:.1f}%')

chart_col, rating_col = st.columns(2)
helpful_data = pd.DataFrame(
    {
        "Feedback": ["Helpful", "Not Helpful"],
        "Count": [helpful_count, not_helpful_count],
    }
)
helpful_chart = px.pie(
    helpful_data,
    names="Feedback",
    values="Count",
    hole=0.4,
    title="Helpful vs Not Helpful",
)
chart_col.plotly_chart(helpful_chart, use_container_width=True)

rating_data = pd.DataFrame(
    [
        {"Rating": int(rating), "Count": int(count)}
        for rating, count in analytics["rating_distribution"].items()
    ]
)
rating_chart = px.bar(
    rating_data,
    x="Rating",
    y="Count",
    text="Count",
    title="Star Rating Distribution",
)
rating_col.plotly_chart(rating_chart, use_container_width=True)

st.subheader("Your Feedback Records")
st.caption(f"Showing page {int(page)} of {page_count}.")
if records:
    st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
else:
    st.info("No feedback records on this page.")
