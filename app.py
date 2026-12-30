import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BASE = os.getenv("DOCMIND_API", "http://127.0.0.1:8000").rstrip("/")


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="INSIGHT AI | Document Intelligence",
    page_icon="assets/docmind_icon.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background: #0B1020;
        color: #E8EDF7;
    }

    [data-testid="stSidebar"] {
        background: #111A30;
        border-right: 1px solid #263452;
    }

    [data-testid="stSidebar"] * {
        color: #E8EDF7;
    }

    h1, h2, h3 {
        color: #F4F7FF !important;
    }

    .block-container {
        padding-top: 4rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 28px 32px;
        border-radius: 18px;
        background: linear-gradient(
            115deg,
            #17264A,
            #10243B,
            #251A4B
        );
        border: 1px solid #31466B;
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: 36px;
        font-weight: 800;
        color: white;
        margin-bottom: 6px;
    }

    .hero-subtitle {
        color: #AABAD5;
        font-size: 15px;
    }

    [data-testid="stMetric"] {
        background: #151F36;
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #2B3B5B;
    }

    [data-testid="stMetricLabel"] {
        color: #AABAD5;
    }

    [data-testid="stMetricValue"] {
        color: #70D9FF;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(
            90deg,
            #276EF1,
            #7357E8
        );
        border: none;
        border-radius: 10px;
    }

    [data-testid="stChatMessage"] {
        background: #151F36;
        border: 1px solid #2B3B5B;
        border-radius: 12px;
    }

    .info-card {
        background: #151F36;
        border: 1px solid #2B3B5B;
        padding: 20px;
        border-radius: 14px;
        margin-bottom: 14px;
    }

    .info-card h3 {
        margin-top: 0;
        color: #70D9FF !important;
    }

    .info-card p {
        color: #C1CCE0;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)



def call(method, path, optional=False, **kwargs):
    try:
        response = requests.request(method, BASE + path, timeout=(3, 200), **kwargs)
        if response.status_code == 204:
            return True
        if response.status_code < 400:
            return response.json()
        detail = response.json().get("detail")
        message = detail if isinstance(detail, str) else "Check input length and settings."
    except (requests.RequestException, ValueError):
        message = "Cannot reach INSIGHT AI API. Check the local server and retry."
    st.error(message)
    if not optional:
        st.stop()


defaults = {
    "model_name": "qwen2.5:3b",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="padding:14px 0 6px">
      <div style="font-size:30px; font-weight:800; letter-spacing:1px">INSIGHT <span style="color:#70D9FF">AI</span></div>
      <div style="font-size:11px; letter-spacing:1.7px; opacity:.78">DOCUMENT INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "AI Workspace",
            "Document Explorer",
            "Semantic Search",
            "Model Evaluation",

        ],
        label_visibility="collapsed",
    )

    st.divider()


    try:
        online = requests.get(BASE + "/health", timeout=3).status_code == 200
    except requests.RequestException:
        online = False
    st.caption("● Backend connected" if online else "○ Backend offline")
    with st.expander("Configuration"):
        top_k = st.slider("Retrieved Chunks (Top K)", 1, 20, 4)
        size = st.slider("Chunk Size", 200, 1500, 800, 100)
        overlap = st.slider("Chunk Overlap", 0, min(300, size - 1), 150)
        st.caption("Chunk settings apply to new uploads.")
        if st.button("Rebuild index", disabled=not online):
            with st.spinner("Rebuilding index..."):
                st.success(f"{call('POST', '/index/rebuild')['vectors']} vectors ready")
    scope = None
    if online and page in ("AI Workspace", "Semantic Search"):
        choices = {d["id"]: d["name"] for d in call("GET", "/documents")}
        scope = st.selectbox("Document scope", [None, *choices],
                             format_func=lambda i: f"{choices[i]} · #{i}" if i else "All documents")
    if st.button("Clear library and chats"):
        st.session_state.confirm_clear = True
    if st.session_state.get("confirm_clear"):
        st.warning("Delete all library documents and conversations?")
        if st.button("Delete all", disabled=not online):
            for resource in ("documents", "conversations"):
                for item in call("GET", "/" + resource):
                    call("DELETE", f"/{resource}/{item['id']}")
            st.session_state.clear()
            st.rerun()
        if st.button("Cancel"):
            st.session_state.confirm_clear = False
            st.rerun()

if page != "Model Evaluation":
    stats = call("GET", "/statistics")

if page == "Overview":

    st.subheader("Intelligence Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Indexed Documents",
        stats["documents"],
    )

    col2.metric(
        "Text Chunks",
        stats["chunks"],
    )

    col3.metric(
        "Embedding Dimensions",
        384,
    )

    col4.metric(
        "Configured LLM",
        st.session_state.model_name,
    )

    st.divider()

    left, right = st.columns([1.4, 1])

    with left:
        st.subheader("System Architecture")

        st.markdown("""
        <div class="info-card">
            <h3>Document Intelligence Pipeline</h3>
            <p>
            Document Upload → Text Extraction →
            Chunking → Embeddings → FAISS →
            Semantic Retrieval → LLM → Answer
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>Retrieval-Augmented Generation</h3>
            <p>
            INSIGHT AI combines semantic document retrieval
            with a local language model to generate answers
            grounded in uploaded documents.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.subheader("Technology Stack")

        stack = pd.DataFrame({
            "Component": [
                "Language",
                "Embeddings",
                "Vector Database",
                "LLM",
                "Interface",
            ],
            "Technology": [
                "Python",
                "Sentence Transformers",
                "FAISS",
                st.session_state.model_name,
                "Streamlit",
            ],
        })

        st.dataframe(
            stack,
            width="stretch",
            hide_index=True,
        )


# --------------------------------------------------
# AI WORKSPACE
# --------------------------------------------------

elif page == "AI Workspace":

    st.subheader("AI Document Workspace")

    st.caption(
        "Upload documents and ask questions using "
        "retrieval-augmented generation."
    )

    with st.expander("📁 Document Upload", expanded=True):

        uploaded_files = st.file_uploader(
            "Select documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            max_upload_size=20,
        )

        if st.button(
            "Process Documents",
            type="primary",
            width="stretch",
        ):
            if not uploaded_files:
                st.warning("Upload at least one document.")

            else:

                for file in uploaded_files:
                    with st.spinner(f"Processing {file.name}..."):
                        result = call("POST", "/documents/upload", optional=True,
                                      files={"file": (file.name, file.getvalue())},
                                      data={"chunk_size": size, "overlap": overlap})
                    if result:
                        if result["duplicate"]:
                            st.info(f"{file.name} is already indexed.")
                        else:
                            st.success(f"{file.name} · {result['chunks']} chunks indexed")
                stats = call("GET", "/statistics")

    st.divider()
    st.subheader("AI Assistant")
    chats = {c["id"]: c["title"] for c in call("GET", "/conversations")}
    if st.button("New conversation"):
        st.session_state.active = call("POST", "/conversations", json={})["id"]
        st.rerun()
    cid = None
    if chats:
        ids = list(chats)
        current = st.session_state.get("active")
        cid = st.selectbox("Conversation", ids, index=ids.index(current) if current in ids else 0,
                           format_func=lambda i: f"{chats[i]} · #{i}")
        st.session_state.active = cid
        if st.button("Delete conversation"):
            call("DELETE", f"/conversations/{cid}")
            st.rerun()
        for message in call("GET", f"/conversations/{cid}/messages"):
            with st.chat_message(message["role"]):
                if message["role"] == "assistant" and "![" not in message["content"]:
                    st.markdown(message["content"])
                else:
                    st.text(message["content"])
                if message["sources"]:
                    with st.expander("Sources"):
                        for source in message["sources"]:
                            label = f"[{source['citation']}] {source['source']}"
                            if source["page"]:
                                label += f" · Page {source['page']}"
                            if source["chunk_id"] is None:
                                label += " (deleted)"
                            st.text(label)

    if not stats["documents"]:
        st.info("Upload and process documents to activate the AI assistant.")
    question = st.chat_input("Ask INSIGHT AI...", disabled=not stats["documents"])
    if question:
        with st.spinner("Generating answer..."):
            reply = call("POST", "/chat", json=dict(question=question, top_k=top_k,
                                                      conversation_id=cid, document_id=scope))
        st.session_state.active = reply["conversation_id"]
        st.rerun()

elif page == "Document Explorer":
    st.subheader("Document Explorer")
    library = {d["id"]: d["name"] for d in call("GET", "/documents")}
    if not library:
        st.info("No documents have been indexed.")
    else:
        selected = st.selectbox("Select document", list(library),
                                format_func=lambda i: f"{library[i]} · #{i}")
        if st.button("Delete document"):
            call("DELETE", f"/documents/{selected}")
            st.rerun()
        for number, document in enumerate(call("GET", f"/documents/{selected}")["pages"]):
            if document["page"]:
                st.caption(f"Page {document['page']}")
            st.text_area("Extracted Text", document["text"], height=350,
                         disabled=True, key=f"{selected}_{number}")

elif page == "Semantic Search":

    st.subheader("Semantic Search Engine")

    if not stats["documents"]:
        st.info("Index documents before searching.")

    else:
        query = st.text_input(
            "Enter a semantic search query"
        )

        if st.button("Search", type="primary") and query:
            with st.spinner("Searching..."):
                results = call("POST", "/search", json=dict(query=query, top_k=top_k, document_id=scope))
            for index, result in enumerate(
                results,
                start=1,
            ):

                st.markdown(
                    f"### Result {index}"
                )

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            result["similarity_score"],
                        ),
                    )
                )

                st.caption(
                    f"Source: {result['source']} | "
                    f"Similarity: "
                    f"{result['similarity_score']:.4f}"
                )

                if result["page"]:
                    st.caption(f"Page {result['page']}")
                st.text(result["text"])

                st.divider()


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":
    from src.dashboard.evaluation_page import render_evaluation_page
    render_evaluation_page()
    from pathlib import Path
    import json
    report = Path("data/evaluation/intelligence.json")
    if report.is_file():
        with st.expander("Answer quality · separate acceptance benchmark"):
            try:
                data = json.loads(report.read_text())
                cases = pd.DataFrame(data["details"])
                passed = (cases.status == "pass").sum()
                blocked = (cases.status == "blocked").sum()
                st.caption(f"{data['dataset']} · {passed}/{len(cases)} passed · {blocked} blocked")
                st.dataframe(cases[["question","status","answer","retrieval_s","chat_s"]], hide_index=True)
            except (ValueError, KeyError, OSError, AttributeError):
                st.warning("Run the answer benchmark again to refresh the report.")

# --------------------------------------------------
# COPYRIGHT FOOTER
# --------------------------------------------------

st.markdown("""
<style>
.docmind-footer {
    margin-top: 60px;
    padding: 22px 0;
    border-top: 1px solid rgba(255,255,255,0.12);
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
}
</style>

<div class="docmind-footer">
    © 2026 INSIGHT AI · All rights reserved.
</div>
""", unsafe_allow_html=True)