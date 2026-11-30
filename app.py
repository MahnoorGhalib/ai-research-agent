"""Streamlit web UI. Run with:  streamlit run app.py"""

import uuid

import streamlit as st

from research_agent.cli import STEP_LABELS, build_agent, describe
from research_agent.config import Settings

st.set_page_config(page_title="AI Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 AI Research Agent")
st.caption("Plans searches, reads sources, writes a cited report, and fact-checks it before you see it.")

settings = Settings()
with st.sidebar:
    st.header("Settings")
    providers = ["gemini", "ollama", "demo"]
    settings.provider = st.selectbox("LLM provider", providers, index=providers.index(settings.provider))
    settings.max_sources = st.slider("Max sources", 2, 8, settings.max_sources)
    settings.max_revisions = st.slider("Max revisions", 0, 3, settings.max_revisions)
    st.info("Demo mode runs offline on 5 sample documents. No API key needed.")

topic = st.text_input("Research topic", "retrieval-augmented generation")
if st.button("Research", type="primary") and topic:
    agent = build_agent(settings)
    final = {}
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Agent steps")
        for node, update in agent.stream(topic, thread_id=str(uuid.uuid4())):
            icon = "⚠️" if node == "verify" and update.get("issues") else "✅"
            st.markdown(f"{icon} **{STEP_LABELS.get(node, node)}**  \n<small>{describe(node, update)}</small>",
                        unsafe_allow_html=True)
            final.update(update)
    with right:
        st.subheader("Report")
        st.markdown(final.get("report", ""))
        st.download_button("Download Markdown", final.get("report", ""), file_name="report.md")
