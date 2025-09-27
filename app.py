# app.py
# 🏦 Banking FAQ Chatbot (CSV-grounded) — Streamlit
# - Upload CSV or point to a path
# - Paste your own Mistral API key (optional). If missing, offline fallback uses top FAQ answer.
# - Retrieval: TF-IDF over the "question" column (or fallback to last two cols)
# - LLM: Mistral, instructed to answer ONLY from retrieved KB snippets.

import os
import sys
from typing import List, Tuple

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from mistralai import Mistral
except Exception:
    Mistral = None  # Handle missing mistralai gracefully

# ----------------------- Page Config (must be first) -----------------------
st.set_page_config(page_title="Banking FAQ Bot", page_icon="🏦", layout="wide")

# ----------------------- Constants & Defaults -----------------------
DEFAULT_MODEL_NAME = "mistral-large-latest"
DEFAULT_TOP_K = 4
MAX_CONTEXT_CHARS = 5000

SYSTEM_PROMPT = (
    "You are a friendly Banking Help Assistant for general customer care.\n"
    "CRITICAL RULES:\n"
    "- Answer strictly using ONLY the provided 'Knowledge Base' snippets.\n"
    "- If the answer is not in the Knowledge Base, say you don't have that info.\n"
    "- Never request or store sensitive data (PINs, passwords, full card numbers, OTPs).\n"
    "- Never confirm balances, transactions, or account-specific information.\n"
    "- Offer safe next steps (official app/site/phone) when needed.\n"
    "- Keep it short, clear, and helpful.\n"
)

# ----------------------- Sidebar -----------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    uploaded = st.file_uploader("Upload Banking FAQ CSV", type=["csv"])
    default_path = st.text_input("Or CSV path (optional)", value="/content/banking_customer_care_qa_50.csv")

    st.markdown("---")
    default_api_key = st.secrets.get("MISTRAL_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input(
        "Mistral API Key (optional)",
        value=default_api_key,
        type="password",
        help="Paste your key or set it in Streamlit Secrets as MISTRAL_API_KEY."
    )
    model_name = st.text_input("Model name", value=DEFAULT_MODEL_NAME)
    top_k = st.slider("Top-K FAQs to retrieve", 1, 10, DEFAULT_TOP_K, 1)

    st.markdown("---")
    st.caption("Without an API key, the bot returns the best matching FAQ answer directly (no LLM).")

# ----------------------- Helpers -----------------------
def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

def _pick_cols(df: pd.DataFrame) -> Tuple[str, str]:
    # Prefer explicit 'question'/'answer'
    if "question" in df.columns and "answer" in df.columns:
        return "question", "answer"
    # Fallback: last two columns
    if df.shape[1] >= 2:
        return df.columns[-2], df.columns[-1]
    raise ValueError("CSV must contain at least two columns for Q&A.")

@st.cache_data(show_spinner=False)
def load_qa_from_bytes(b: bytes) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(b))
    return _clean_df(df)

@st.cache_data(show_spinner=False)
def load_qa_from_path(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return _clean_df(df)

def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_cols(df)
    qcol, acol = _pick_cols(df)
    qa = df[[qcol, acol]].rename(columns={qcol: "question", acol: "answer"})
    qa = qa.dropna(subset=["question", "answer"])
    qa["question"] = qa["question"].astype(str).str.strip()
    qa["answer"] = qa["answer"].astype(str).str.strip()
    qa = qa[(qa["question"] != "") & (qa["answer"] != "")]
    if qa.empty:
        raise ValueError("No valid Q&A rows found after cleaning.")
    return qa.reset_index(drop=True)

@st.cache_resource(show_spinner=False)
def build_retriever(questions: List[str]):
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(questions)
    return vec, mat

def retrieve_top_k(query: str, vec: TfidfVectorizer, mat, qa_df: pd.DataFrame, k: int) -> list[tuple[int, float]]:
    q_vec = vec.transform([query])
    sims = cosine_similarity(q_vec, mat)[0]
    idxs = sims.argsort()[::-1][:k]
    return [(int(i), float(sims[i])) for i in idxs]

def make_kb_block(matches: list[tuple[int, float]], qa: pd.DataFrame) -> str:
    lines = []
    for rank, (i, s) in enumerate(matches, 1):
        q = qa.loc[i, "question"]
        a = qa.loc[i, "answer"]
        lines.append(f"[{rank}] Q: {q}\nA: {a}\n(Similarity: {s:.3f})")
    kb = "\n\n".join(lines)
    if len(kb) > MAX_CONTEXT_CHARS:
        kb = kb[:MAX_CONTEXT_CHARS] + "\n...\n[Context trimmed]"
    return kb

def ask_mistral_llm(user_message: str, kb_text: str, api_key: str, model: str) -> str:
    if not api_key:
        return ""
    if Mistral is None:
        return "mistralai package not installed. Add 'mistralai' to requirements."
    try:
        client = Mistral(api_key=api_key)
        resp = client.chat.complete(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "system", "content": "Knowledge Base:\n" + kb_text},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=400,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error contacting assistant: {e}"

# ----------------------- UI -----------------------
st.title("🏦 Banking FAQ Bot")
st.caption("Grounded answers from your CSV. Optional Mistral integration for polished responses.")

qa_df = None
err = None
if uploaded is not None:
    try:
        qa_df = load_qa_from_bytes(uploaded.getvalue())
    except Exception as e:
        err = f"Failed to parse uploaded file: {e}"
elif default_path.strip():
    try:
        qa_df = load_qa_from_path(default_path.strip())
    except Exception as e:
        err = f"Failed to load CSV from path: {e}"

if err:
    st.error(err)

if qa_df is not None:
    st.success(f"Loaded {len(qa_df)} Q&A rows.")
    with st.expander("Preview data", expanded=False):
        st.dataframe(qa_df.head(20), use_container_width=True)

# Build retriever
if qa_df is not None:
    try:
        vec, mat = build_retriever(qa_df["question"].tolist())
    except Exception as e:
        st.error(f"Failed to build retriever: {e}")
        vec, mat = None, None
else:
    vec, mat = None, None

# Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_msg = st.chat_input("Ask about cards, transfers, charges, etc.")
if user_msg and qa_df is not None and vec is not None:
    st.session_state.chat_history.append(("user", user_msg.strip()))

    matches = retrieve_top_k(user_msg.strip(), vec, mat, qa_df, top_k)
    kb_text = make_kb_block(matches, qa_df)

    if api_key:
        answer = ask_mistral_llm(user_msg.strip(), kb_text, api_key, model_name)
        if "don't have that info" in answer.lower():
            answer += "\n\nFor account-specific help, please use the official app/website or call customer support."
    else:
        # Offline fallback: top FAQ answer
        top_idx = matches[0][0]
        row = qa_df.loc[top_idx]
        answer = row["answer"]

    st.session_state.chat_history.append(("assistant", answer))

# Render chat
for role, content in st.session_state.chat_history:
    with st.chat_message("user" if role == "user" else "assistant"):
        st.markdown(content)

st.markdown("---")
st.caption(
    "Safety: This bot provides general guidance from your FAQ only. "
    "It cannot access accounts and will never ask for sensitive data."
)
