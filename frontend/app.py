import streamlit as st
import requests
from datetime import datetime

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Federated AI Assistant",
    page_icon="ðŸ¤–",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #f5f7fb !important;
    color: #1e293b !important;
}

[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid #e2e8f0;
}

[data-testid="stSidebar"] * {
    color: #1e293b !important;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #2563eb !important;
}

.subtitle {
    color: #64748b !important;
    font-size: 14px;
}

.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #1e293b;
}

[data-testid="stMetric"] {
    background-color: #ffffff !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

[data-testid="stMetric"] label,
[data-testid="stMetricValue"] {
    color: #1e293b !important;
}

.stButton > button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px;
    font-weight: 600;
    padding: 8px 16px;
}

.stButton > button:hover {
    background-color: #1d4ed8 !important;
}

.info-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

[data-testid="stChatMessage"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

/* FIX: Chat input visibility */
[data-testid="stChatInput"] {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
}

[data-testid="stChatInput"] textarea {
    color: #1e293b !important;
    -webkit-text-fill-color: #1e293b !important;
    background-color: #ffffff !important;
    caret-color: #2563eb !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
}

/* FIX: Sidebar success and error messages */
[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# SESSION STATE

defaults = {
    "messages": [],
    "feedback_count": 0,
    "recommended_preference": None,
    "recommendation_scores": {},
    "recommendation_count": 0,
    "use_recommendation": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# API FUNCTIONS

def check_backend():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def send_feedback(message, response, preference, liked):
    try:
        result = requests.post(
            f"{API_URL}/feedback",
            json={
                "message": message,
                "response": response,
                "preference": preference,
                "liked": liked
            },
            timeout=15
        )

        result.raise_for_status()
        return result.json()

    except requests.RequestException as error:
        st.error(f"Feedback Error: {error}")
        return None


def get_personalization():
    try:
        response = requests.get(
            f"{API_URL}/personalize-from-feedback",
            timeout=60
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        st.error(f"Personalization Error: {error}")
        return None


def get_chat_response(message, preference):
    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={
                "message": message,
                "preference": preference
            },
            timeout=300
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        return {
            "response": f"Backend connection error: {error}"
        }


# SIDEBAR

with st.sidebar:

    st.markdown("# ðŸ¤– Federated AI")

    st.caption("Intelligent AI Assistant Platform")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "AI Assistant",
            "Personalization",
            "Federated Learning"
        ]
    )

    st.markdown("---")

    backend_status = check_backend()

    if backend_status:
        st.success("Backend Connected")
    else:
        st.error("Backend Disconnected")

    st.markdown("---")

    st.caption("Federated Meta-Learning Project")
    st.caption("Version 1.0")


# DASHBOARD

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Welcome to your Federated AI Platform</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Chat Messages",
        len(st.session_state.messages)
    )

    col2.metric(
        "Feedback Submitted",
        st.session_state.feedback_count
    )

    col3.metric(
        "Backend Status",
        "Online" if backend_status else "Offline"
    )

    st.markdown("---")

    st.subheader("System Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>ðŸ¤– AI Assistant</h3>
            <p>Ask questions and receive AI-generated responses.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>ðŸ§  Personalization</h3>
            <p>MAML-based preference recommendation.</p>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>ðŸŒ Federated Learning</h3>
            <p>Test the federated global model.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>ðŸ‘ User Feedback</h3>
            <p>Like and Dislike AI responses.</p>
        </div>
        """, unsafe_allow_html=True)


# AI ASSISTANT

elif page == "AI Assistant":

    st.markdown(
        '<div class="main-title">ðŸ¤– AI Assistant</div>',
        unsafe_allow_html=True
    )

    st.caption("Chat with your intelligent AI assistant.")

    col1, col2 = st.columns([4, 1])

    with col1:

        response_style = st.selectbox(
            "Response Preference",
            [
                "Balanced",
                "Concise",
                "Detailed",
                "Step-by-step",
                "Technical"
            ],
            key="response_style"
        )

    with col2:

        st.write("")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if st.session_state.recommended_preference:

        use_recommendation = st.checkbox(
            "Use MAML Recommended Preference",
            value=st.session_state.use_recommendation
        )

        st.session_state.use_recommendation = use_recommendation

        if use_recommendation:
            response_style = st.session_state.recommended_preference

            st.info(
                f"Using MAML recommendation: {response_style}"
            )

    st.markdown("---")

    for index, message in enumerate(st.session_state.messages):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                if message.get("user_message") is not None:

                    if not message.get("feedback_sent", False):

                        col1, col2 = st.columns(2)

                        with col1:

                            if st.button(
                                "ðŸ‘ Like",
                                key=f"like_{index}"
                            ):

                                result = send_feedback(
                                    message["user_message"],
                                    message["content"],
                                    message["preference"],
                                    1
                                )

                                if result:

                                    message["feedback_sent"] = True
                                    st.session_state.feedback_count += 1

                                    st.success(
                                        "Like feedback submitted!"
                                    )

                                    st.rerun()

                        with col2:

                            if st.button(
                                "ðŸ‘Ž Dislike",
                                key=f"dislike_{index}"
                            ):

                                result = send_feedback(
                                    message["user_message"],
                                    message["content"],
                                    message["preference"],
                                    0
                                )

                                if result:

                                    message["feedback_sent"] = True
                                    st.session_state.feedback_count += 1

                                    st.success(
                                        "Dislike feedback submitted!"
                                    )

                                    st.rerun()

                    else:
                        st.caption("âœ“ Feedback submitted")

    user_message = st.chat_input("Ask anything...")

    if user_message:

        st.session_state.messages.append({
            "role": "user",
            "content": user_message
        })

        with st.chat_message("user"):
            st.markdown(user_message)

        with st.chat_message("assistant"):

            with st.spinner("AI is thinking..."):

                result = get_chat_response(
                    user_message,
                    response_style
                )

                ai_response = result.get(
                    "response",
                    "No response received."
                )

            st.markdown(ai_response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": ai_response,
            "user_message": user_message,
            "preference": response_style,
            "feedback_sent": False
        })

        st.rerun()


# PERSONALIZATION

elif page == "Personalization":

    st.markdown(
        '<div class="main-title">ðŸ§  Personalization</div>',
        unsafe_allow_html=True
    )

    st.caption("MAML-based User Preference Adaptation")

    st.markdown("---")

    st.subheader("Available Response Styles")

    styles = [
        "Balanced",
        "Concise",
        "Detailed",
        "Step-by-step",
        "Technical"
    ]

    for style in styles:
        st.write(f"âœ“ {style}")

    st.markdown("---")

    st.subheader("Feedback Statistics")

    st.metric(
        "Feedback Submitted This Session",
        st.session_state.feedback_count
    )

    st.markdown("---")

    st.subheader("MAML Preference Recommendation")

    st.write(
        "Use collected feedback to calculate personalized preference scores."
    )

    if st.button(
        "Generate MAML Recommendation",
        use_container_width=True
    ):

        with st.spinner("MAML is adapting to user feedback..."):

            result = get_personalization()

        if result:

            if result.get("status") == "success":

                st.session_state.recommended_preference = (
                    result["recommended_preference"]
                )

                st.session_state.recommendation_scores = (
                    result["scores"]
                )

                st.session_state.recommendation_count = (
                    result["feedback_count"]
                )

                st.success(
                    "MAML Recommendation Generated Successfully!"
                )

            elif result.get("status") == "not_ready":

                st.warning(result.get("message"))

            else:

                st.error(result)

    if st.session_state.recommended_preference:

        st.markdown("---")

        st.success(
            f"Recommended Preference: "
            f"{st.session_state.recommended_preference}"
        )

        st.subheader("Preference Scores")

        for name, score in (
            st.session_state.recommendation_scores.items()
        ):

            st.write(f"**{name}** â€” {score:.4f}")

            st.progress(
                max(0.0, min(1.0, float(score)))
            )

        st.caption(
            f"Based on {st.session_state.recommendation_count} feedback records."
        )

        st.info(
            "Open AI Assistant and enable "
            "'Use MAML Recommended Preference' to apply it."
        )

    st.markdown("---")

    st.caption(
        "MAML recommendation is based on the available feedback "
        "and the trained meta-learning model."
    )


# FEDERATED LEARNING

elif page == "Federated Learning":

    st.markdown(
        '<div class="main-title">ðŸŒ Federated Learning</div>',
        unsafe_allow_html=True
    )

    st.caption("Test the trained Federated Global Model")

    st.markdown("---")

    st.subheader("Federated Model Prediction")

    st.write(
        "Enter 8 numerical features to test the global model."
    )

    features = []

    cols = st.columns(4)

    for i in range(8):

        with cols[i % 4]:

            value = st.number_input(
                f"Feature {i + 1}",
                value=0.5,
                step=0.1,
                key=f"feature_{i}"
            )

            features.append(float(value))

    st.markdown("---")

    if st.button(
        "Run Federated Prediction",
        use_container_width=True
    ):

        try:

            with st.spinner("Running federated model..."):

                response = requests.post(
                    f"{API_URL}/federated-predict",
                    json={"features": features},
                    timeout=30
                )

                response.raise_for_status()

                result = response.json()

            st.success("Prediction Completed")

            st.subheader("Prediction Result")

            st.json(result)

        except requests.RequestException as error:

            st.error(
                f"Prediction failed: {error}"
            )

    st.markdown("---")

    st.subheader("Federated Learning Information")

    st.markdown("""
    - Federated Global Model
    - Distributed Model Training
    - Multiple Client Support
    - Global Model Aggregation
    - Local Model Evaluation
    """)


# FOOTER

st.markdown("---")

st.caption(
    "Federated Meta-Learning AI Assistant | "
    f"Last Updated: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
)
