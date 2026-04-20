"""
app.py  —  Streamlit UI for the LLM Data Analysis Agent.
Run with:  streamlit run app.py
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from src.agent import run_turn

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Data Analysis Agent",
    page_icon="🤖",
    layout="wide",
)

st.title("LLM Data Analysis Agent")
st.caption(
    "Upload a CSV dataset and ask questions in plain English. "
    "The agent uses Claude to autonomously run Pandas code, generate charts, "
    "and explain its findings."
)

# ── Session state initialisation ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []

if "messages" not in st.session_state:
    st.session_state.messages: list[dict] = []   # display messages

if "df" not in st.session_state:
    st.session_state.df: pd.DataFrame | None = None

# ── Sidebar: dataset upload ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Dataset")

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.session_state.df = df
            # Reset conversation when a new file is uploaded
            st.session_state.history = []
            st.session_state.messages = []
            st.success(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

    if st.session_state.df is not None:
        df = st.session_state.df
        st.divider()
        st.caption("Dataset preview")
        st.dataframe(df.head(5), use_container_width=True)
        st.metric("Rows", f"{df.shape[0]:,}")
        st.metric("Columns", df.shape[1])

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.session_state.messages = []
        st.rerun()

    st.markdown("**Stack:** Python · Anthropic API · Pandas · Matplotlib · Streamlit")
    st.markdown("[GitHub](https://github.com/guilherme-simoes/llm-data-agent)")

    st.divider()
    st.caption("Try asking:")
    st.code("What are the main patterns in this dataset?", language=None)
    st.code("Show me a histogram of [column]", language=None)
    st.code("Which category has the highest average value?", language=None)

# ── Main: chat interface ──────────────────────────────────────────────────────

# Render message history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("charts"):
            for img_bytes in msg["charts"]:
                st.image(img_bytes)
        if msg.get("tool_calls"):
            with st.expander(f"Agent used {len(msg['tool_calls'])} tool(s)"):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**`{tc['name']}`**")
                    if tc["input"]:
                        st.json(tc["input"])
                    st.caption(f"Result: {tc['result'][:200]}…" if len(tc['result']) > 200 else f"Result: {tc['result']}")

# Chat input
if prompt := st.chat_input("Ask a question about your dataset…"):
    if st.session_state.df is None:
        st.warning("Please upload a CSV file first.")
        st.stop()

    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Analysing…"):
            turn = run_turn(
                user_message=prompt,
                df=st.session_state.df,
                history=st.session_state.history,
            )

        st.markdown(turn.answer)
        for img_bytes in turn.charts:
            st.image(img_bytes)

        if turn.tool_calls:
            with st.expander(f"Agent used {len(turn.tool_calls)} tool(s)"):
                for tc in turn.tool_calls:
                    st.markdown(f"**`{tc['name']}`**")
                    if tc["input"]:
                        st.json(tc["input"])
                    st.caption(f"Result: {tc['result'][:200]}…" if len(tc['result']) > 200 else f"Result: {tc['result']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": turn.answer,
        "charts": turn.charts,
        "tool_calls": turn.tool_calls,
    })
