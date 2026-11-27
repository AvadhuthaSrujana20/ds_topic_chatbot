import os
import random
import time
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Data Science Topic Chatbot",
    page_icon="📊",
    layout="centered",
)

st.title("📊 Data Science Topic-Based AI Chatbot")
st.caption("Choose a Data Science topic and ask follow-up questions continuously without restarting.")

api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found. Set it in your environment variables or Streamlit Secrets.")
    st.stop()


@st.cache_resource
def get_genai_client(key: str) -> genai.Client:
    return genai.Client(api_key=key)


client = get_genai_client(api_key)

# Newer Gemini Flash models
PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"


def is_transient_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(code in msg for code in ("503", "unavailable", "429", "resource_exhausted", "504", "deadline"))


def build_system_instruction(active_topic: str) -> str:
    return f"""
You are an expert Data Science mentor and tutor.
Current active topic: '{active_topic}'.
Rules:
1. Answer every question clearly and step by step within the context of '{active_topic}'.
2. Maintain conversation context so follow-up questions build naturally on earlier answers.
3. If the user asks about an unrelated topic, briefly connect it to '{active_topic}' or ask them to update the topic in the sidebar.
4. Provide concise, runnable Python code snippets when helpful.
"""


def create_chat(model_name: str, active_topic: str):
    return client.chats.create(
        model=model_name,
        config=types.GenerateContentConfig(
            system_instruction=build_system_instruction(active_topic),
            temperature=0.6,
        ),
    )


def init_chat(active_topic: str) -> None:
    st.session_state.current_topic = active_topic
    st.session_state.active_model = PRIMARY_MODEL
    st.session_state.messages = []
    st.session_state.chat_session = create_chat(PRIMARY_MODEL, active_topic)


def build_context_prompt(messages: list[dict], new_prompt: str, max_turns: int = 6) -> str:
    """Include recent turns in the prompt if switching models so no extra replay calls are made."""
    recent = messages[-(max_turns * 2):-1]
    if not recent:
        return new_prompt
    transcript = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent)
    return f"Recent conversation:\n{transcript}\n\nCurrent question: {new_prompt}"


def send_message_resilient(active_topic: str, message: str, max_retries: int = 3):
    session = st.session_state.chat_session
    current_model = st.session_state.get("active_model", PRIMARY_MODEL)

    for attempt in range(1, max_retries + 1):
        try:
            return session.send_message(message)
        except Exception as err:
            if "closed" in str(err).lower():
                session = create_chat(current_model, active_topic)
                st.session_state.chat_session = session
                continue

            if not is_transient_error(err):
                raise

            if attempt < max_retries:
                time.sleep((1.5 * attempt) + random.uniform(0.1, 0.5))

    # Try fallback Flash model once without replaying full history
    st.toast(f"{current_model} is busy. Trying {FALLBACK_MODEL}...")
    fallback_session = create_chat(FALLBACK_MODEL, active_topic)
    prompt_with_context = build_context_prompt(st.session_state.messages, message)
    response = fallback_session.send_message(prompt_with_context)
    st.session_state.chat_session = fallback_session
    st.session_state.active_model = FALLBACK_MODEL
    return response


with st.sidebar:
    st.header("Topic Settings")
    raw_topic = st.text_input(
        "Enter a Data Science Topic:",
        value="Machine Learning & Scikit-Learn",
    )
    topic = raw_topic.strip() or "Data Science"

    if st.button("Start / Reset Topic Chat", use_container_width=True):
        init_chat(topic)
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**Suggested Topics:**\n"
        "- Python for Data Science\n"
        "- Pandas & NumPy\n"
        "- Exploratory Data Analysis (EDA)\n"
        "- Statistics & Probability\n"
        "- Classification & Regression\n"
        "- SQL for Data Analysts"
    )

if "chat_session" not in st.session_state or st.session_state.get("current_topic") != topic:
    init_chat(topic)

st.info(f"Active Topic: **{topic}**")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_prompt := st.chat_input(f"Ask anything about {topic}..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = send_message_resilient(topic, user_prompt)
                reply_text = response.text
                st.markdown(reply_text)
                st.session_state.messages.append({"role": "assistant", "content": reply_text})
            except Exception as e:
                if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                    st.session_state.messages.pop()
                if is_transient_error(e):
                    st.warning("Gemini Flash models are currently under heavy load (503). Please wait 15–30 seconds and try sending your message again.")
                else:
                    st.error(f"An error occurred: {e}")