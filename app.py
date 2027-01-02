import hashlib
from datetime import datetime
from html import escape

import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.document_loader import extract_text
from src.text_preprocessing import clean_text
from src.chunking import create_chunks
from src.vector_store import store_chunks, search_chunks, delete_document
from src.rag_pipeline import generate_answer, get_llm, has_api_key
from src.llm_utils import extract_text as extract_response_text
from src.document_analysis import analyse_document
from src.conversations import (
    conversation_pdf,
    conversation_text,
    create_conversation,
    delete_conversation,
    rename_conversation,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="IntelliAssist AI | Document Intelligence",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --ia-bg: #0b1020;
        --ia-panel: #121a2d;
        --ia-panel-2: #172238;
        --ia-border: rgba(148, 163, 184, .16);
        --ia-muted: #94a3b8;
        --ia-text: #e8eefb;
        --ia-blue: #7cb7ff;
        --ia-violet: #a78bfa;
        --ia-green: #5ee0b5;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 80% 0%, rgba(76, 110, 245, .12), transparent 35%),
            var(--ia-bg);
        color: var(--ia-text);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, .72);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2.1rem;
        padding-bottom: 2.8rem;
    }

    [data-testid="stSidebar"] {
        background: #0e1628;
        border-right: 1px solid var(--ia-border);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    .brand-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 4px 0 8px 0;
    }

    .brand-mark {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        border-radius: 14px;
        background: linear-gradient(135deg, #4776e6, #8e54e9);
        box-shadow: 0 8px 28px rgba(87, 105, 230, .25);
        font-size: 23px;
    }

    .brand-name {
        color: #f8fbff;
        font-size: 19px;
        font-weight: 750;
        letter-spacing: -.45px;
        line-height: 1.15;
    }

    .brand-caption {
        color: var(--ia-muted);
        font-size: 11px;
        margin-top: 4px;
        letter-spacing: .35px;
    }

    .hero {
        padding: 28px 30px;
        border: 1px solid rgba(124, 183, 255, .20);
        border-radius: 22px;
        background:
            radial-gradient(circle at 85% 20%, rgba(139, 92, 246, .20), transparent 28%),
            linear-gradient(120deg, rgba(25, 43, 76, .96), rgba(18, 26, 45, .96));
        margin-bottom: 22px;
    }

    .eyebrow {
        color: #9cc8ff;
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero h1 {
        color: #f8fbff;
        font-size: clamp(28px, 3vw, 42px);
        font-weight: 780;
        letter-spacing: -1.4px;
        line-height: 1.12;
        margin: 0 0 10px 0;
    }

    .hero p {
        color: #b7c5dc;
        font-size: 15px;
        max-width: 760px;
        line-height: 1.65;
        margin: 0;
    }

    .section-heading {
        color: #f0f5ff;
        font-size: 21px;
        font-weight: 720;
        letter-spacing: -.4px;
        margin: 8px 0 4px 0;
    }

    .section-subtitle {
        color: var(--ia-muted);
        font-size: 13px;
        margin-bottom: 15px;
    }

    .metric-card {
        min-height: 112px;
        padding: 18px 19px;
        border-radius: 16px;
        border: 1px solid var(--ia-border);
        background: linear-gradient(145deg, #17243b, #121b2e);
    }

    .metric-label {
        color: #a8b6cc;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .metric-value {
        color: #f6f9ff;
        font-size: 29px;
        font-weight: 780;
        letter-spacing: -.8px;
    }

    .metric-note {
        color: #8fa4c3;
        font-size: 11px;
        margin-top: 4px;
    }

    .info-panel {
        background: rgba(20, 31, 52, .82);
        border: 1px solid var(--ia-border);
        border-radius: 16px;
        padding: 18px 20px;
    }

    .source-card {
        background: linear-gradient(145deg, #17243b, #121b2e);
        border: 1px solid rgba(124, 183, 255, .18);
        border-radius: 13px;
        padding: 13px 15px;
        margin: 8px 0;
    }

    .source-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 700;
    }

    .source-meta {
        color: #9fb0ca;
        font-size: 11px;
        margin-top: 5px;
    }

    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 99px;
        background: rgba(94, 224, 181, .10);
        border: 1px solid rgba(94, 224, 181, .22);
        color: #78e8c4;
        font-size: 11px;
        font-weight: 700;
    }

    .muted-small {
        color: #8494ad;
        font-size: 11px;
        line-height: 1.5;
    }

    .footer-wrap {
        margin-top: 48px;
        padding: 22px 8px 8px 8px;
        border-top: 1px solid var(--ia-border);
        text-align: center;
    }

    .footer-brand {
        color: #dbe7fa;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: .2px;
    }

    .footer-copy {
        color: #8090aa;
        font-size: 11px;
        line-height: 1.7;
        margin-top: 6px;
    }

    div[data-testid="stButton"] > button {
        border-radius: 11px;
        font-weight: 650;
        min-height: 42px;
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stChatInput"] textarea {
        border-radius: 12px;
    }

    div[data-testid="stExpander"] {
        border: 1px solid var(--ia-border);
        border-radius: 12px;
        background: rgba(18, 26, 45, .65);
    }

    div[data-testid="stFileUploader"] section {
        border: 1px dashed rgba(124, 183, 255, .35);
        border-radius: 15px;
        background: rgba(23, 34, 56, .45);
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "messages": [],
    "all_chunks": [],
    "processed_files": {},
    "indexed": False,
    "indexed_documents": set(),
    "indexed_chunks": 0,
    "last_search_results": None,
    "last_search_query": "",
    "document_summaries": {},
    "document_analyses": {},
    "conversations": {},
    "active_conversation_id": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value.copy() if isinstance(value, (list, dict, set)) else value

if not st.session_state.conversations and st.session_state.messages:
    migrated = create_conversation("Previous conversation", st.session_state.messages)
    st.session_state.conversations[migrated["id"]] = migrated
    st.session_state.active_conversation_id = migrated["id"]
    st.session_state.messages = migrated["messages"]


# ============================================================
# REUSABLE UI HELPERS
# ============================================================

def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources):
    if not sources:
        st.caption("No source references were returned.")
        return

    st.markdown("**📚 Sources used**")
    for index, source in enumerate(sources, start=1):
        file_name = source.get("file_name", "Unknown document")
        page = source.get("page_number", "Unknown")
        distance = source.get("distance")

        distance_text = (
            f" · Distance: {distance:.4f}"
            if isinstance(distance, (int, float))
            else ""
        )
        safe_file_name = escape(str(file_name))

        source_number = source.get("source_number", index)
        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-title">📄 {source_number}. {safe_file_name}</div>
                <div class="source-meta">Page {page}{distance_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if source.get("excerpt"):
            st.caption(source["excerpt"])


def render_footer():
    st.markdown(
        """
        <div class="footer-wrap">
            <div class="footer-brand">✦ IntelliAssist AI</div>
            <div class="footer-copy">
                Smart Document Intelligence Workspace<br>
                Built with Python · Streamlit · LangChain · ChromaDB · Hugging Face · Gemini<br>
                <span>Designed to help you understand documents faster. · Retrieval v2</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">✦</div>
            <div>
                <div class="brand-name">IntelliAssist AI</div>
                <div class="brand-caption">DOCUMENT INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Documents",
            "Semantic Search",
            "AI Assistant",
            "AI Summarisation",
            "Document Insights",
        ],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**WORKSPACE STATUS**")

    if st.session_state.indexed:
        st.markdown('<span class="status-pill">● Knowledge base indexed</span>', unsafe_allow_html=True)
    else:
        st.caption("○ No indexed knowledge base yet")

    st.caption(f"Chunks indexed: {st.session_state.indexed_chunks:,}")

    st.divider()

    conversations = st.session_state.conversations
    if conversations:
        conversation_ids = list(conversations)
        active_id = st.session_state.active_conversation_id
        if active_id not in conversations:
            active_id = conversation_ids[0]
            st.session_state.active_conversation_id = active_id
        selected_conversation_id = st.selectbox(
            "CONVERSATION",
            conversation_ids,
            index=conversation_ids.index(active_id),
            format_func=lambda item: conversations[item]["title"],
            key=f"conversation_selector_{active_id}",
        )
        if selected_conversation_id != active_id:
            st.session_state.active_conversation_id = selected_conversation_id
            st.session_state.messages = conversations[selected_conversation_id]["messages"]

        active_conversation = conversations[st.session_state.active_conversation_id]
        with st.expander("Manage conversation"):
            renamed_title = st.text_input(
                "Conversation title",
                value=active_conversation["title"],
                key=f"conversation_title_{active_conversation['id']}",
            )
            if st.button("Save title", key=f"rename_{active_conversation['id']}"):
                try:
                    rename_conversation(active_conversation, renamed_title)
                except ValueError:
                    st.warning("Enter a title before saving.")
                else:
                    st.rerun()
            if st.button("Delete conversation", key=f"delete_{active_conversation['id']}"):
                delete_conversation(conversations, active_conversation["id"])
                st.session_state.active_conversation_id = next(iter(conversations), None)
                st.session_state.messages = (
                    conversations[st.session_state.active_conversation_id]["messages"]
                    if st.session_state.active_conversation_id
                    else []
                )
                st.rerun()
            st.download_button(
                "Export conversation (.txt)",
                data=conversation_text(active_conversation),
                file_name=f"conversation_{active_conversation['id'][:8]}.txt",
                mime="text/plain",
                key=f"export_txt_{active_conversation['id']}",
            )
            st.download_button(
                "Export conversation (.pdf)",
                data=conversation_pdf(active_conversation),
                file_name=f"conversation_{active_conversation['id'][:8]}.pdf",
                mime="application/pdf",
                key=f"export_pdf_{active_conversation['id']}",
            )

    if st.button("＋ New conversation", use_container_width=True):
        conversation = create_conversation(
            document_ids=list(st.session_state.indexed_documents)
        )
        conversations[conversation["id"]] = conversation
        st.session_state.active_conversation_id = conversation["id"]
        st.session_state.messages = conversation["messages"]
        st.rerun()

    if st.button("Reset workspace session", use_container_width=True):
        st.session_state.all_chunks = []
        st.session_state.processed_files = {}
        st.session_state.document_summaries = {}
        st.session_state.document_analyses = {}
        st.session_state.conversations = {}
        st.session_state.active_conversation_id = None
        st.session_state.indexed = False
        st.session_state.indexed_documents = set()
        st.session_state.indexed_chunks = 0
        st.session_state.messages = []
        st.session_state.last_search_results = None
        st.rerun()

    st.markdown("---")
    st.caption("INTELLIASSIST AI · VERSION 1.0")
    st.caption("Academic Capstone Project")


# ============================================================
# GLOBAL HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">YOUR DOCUMENTS. UNDERSTOOD.</div>
        <h1>Knowledge at your fingertips.</h1>
        <p>
            Upload documents, discover relevant information with semantic search,
            and ask questions in natural language. Get clear answers grounded
            in your own files.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown('<div class="section-heading">Workspace overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">A quick look at your document intelligence workspace.</div>',
        unsafe_allow_html=True,
    )

    total_docs = len(st.session_state.processed_files)
    total_chunks = len(st.session_state.all_chunks)
    total_chars = sum(
        item.get("characters", 0)
        for item in st.session_state.processed_files.values()
    )
    total_questions = sum(
        1 for message in st.session_state.messages
        if message.get("role") == "user"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("DOCUMENTS PROCESSED", f"{total_docs:,}", "Files in this session")
    with c2:
        metric_card("TEXT EXTRACTED", f"{total_chars:,}", "Characters extracted")
    with c3:
        metric_card("KNOWLEDGE CHUNKS", f"{total_chunks:,}", "Prepared for retrieval")
    with c4:
        metric_card("QUESTIONS ASKED", f"{total_questions:,}", "Current conversation")

    st.write("")
    left, right = st.columns([1.25, 1])

    with left:
        st.markdown('<div class="section-heading">Get started</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-panel">
                <b>01 · Add your documents</b><br>
                <span class="muted-small">Upload PDF, DOCX or TXT files in the Documents workspace.</span>
                <br><br>
                <b>02 · Build your knowledge base</b><br>
                <span class="muted-small">Create vector embeddings and index the extracted content in ChromaDB.</span>
                <br><br>
                <b>03 · Ask and explore</b><br>
                <span class="muted-small">Search your files or chat with the assistant. Answers include source references.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="section-heading">System capabilities</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-panel">
                <span class="status-pill">● Core pipeline available</span>
                <br><br>
                <b>Document ingestion</b><br>
                <span class="muted-small">PDF · DOCX · TXT</span>
                <br><br>
                <b>Semantic retrieval</b><br>
                <span class="muted-small">Sentence embeddings · ChromaDB</span>
                <br><br>
                <b>Grounded generation</b><br>
                <span class="muted-small">LangChain · Gemini · source-aware answers</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info("Start in **Documents** to upload and index files. Resetting this workspace clears the current Streamlit session state; it does not delete records already stored in ChromaDB.")


# ============================================================
# DOCUMENTS
# ============================================================

elif page == "Documents":

    st.markdown('<div class="section-heading">Document workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Add documents and prepare their content for semantic retrieval.</div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Drop files here or browse",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX and TXT.",
        key="document_uploader",
    )

    if st.button("Process uploaded documents", type="primary", use_container_width=False):
        if not uploaded_files:
            st.warning("Choose at least one document before processing.")
        else:
            new_chunks = []
            processed_now = 0

            progress = st.progress(0, text="Preparing documents...")

            for index, uploaded_file in enumerate(uploaded_files):
                try:
                    file_bytes = uploaded_file.getvalue()
                    document_id = hashlib.sha256(file_bytes).hexdigest()[:16]

                    if document_id in st.session_state.processed_files:
                        st.info(f"{uploaded_file.name} is already processed in this session.")
                        progress.progress((index + 1) / len(uploaded_files))
                        continue

                    extracted_data = extract_text(uploaded_file.name, file_bytes)

                    cleaned_data = []
                    for item in extracted_data:
                        cleaned_text = clean_text(item.get("text", ""))
                        if cleaned_text.strip():
                            cleaned_data.append({
                                **item,
                                "text": cleaned_text,
                            })

                    if not cleaned_data:
                        st.warning(f"No extractable text was found in {uploaded_file.name}. It may be scanned or empty.")
                        progress.progress((index + 1) / len(uploaded_files))
                        continue

                    chunks = create_chunks(cleaned_data)

                    for chunk in chunks:
                        chunk["document_id"] = document_id

                    new_chunks.extend(chunks)
                    characters = sum(len(item["text"]) for item in cleaned_data)

                    st.session_state.processed_files[document_id] = {
                        "file_name": uploaded_file.name,
                        "characters": characters,
                        "pages": len(cleaned_data),
                        "chunks": len(chunks),
                        "full_text": "\n\n".join(item["text"] for item in cleaned_data),
                        "page_texts": cleaned_data,
                        "processed_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                    }

                    processed_now += 1

                except Exception as error:
                    st.error(f"Could not process {uploaded_file.name} ({type(error).__name__}). Check that it is a valid supported document under 25 MB.")

                progress.progress((index + 1) / len(uploaded_files))

            st.session_state.all_chunks.extend(new_chunks)
            if processed_now:
                # New content must be indexed before search/chat can use it.
                st.session_state.indexed = False

            if processed_now:
                st.success(f"Processed {processed_now} new document(s) and created {len(new_chunks)} chunks.")
            progress.empty()

    st.write("")
    d1, d2, d3 = st.columns(3)
    with d1:
        metric_card("DOCUMENTS", len(st.session_state.processed_files), "Processed in this session")
    with d2:
        metric_card("CHUNKS", len(st.session_state.all_chunks), "Text segments ready")
    with d3:
        metric_card("INDEX STATUS", "Ready" if st.session_state.indexed else "Pending", "ChromaDB knowledge base")

    st.write("")
    st.markdown('<div class="section-heading">Your documents</div>', unsafe_allow_html=True)

    if st.session_state.processed_files:
        for doc_id, info in st.session_state.processed_files.items():
            with st.container(border=True):
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.markdown(f"**📄 {info['file_name']}**")
                    st.caption(
                        f"{info['characters']:,} characters · "
                        f"{info['pages']} page/section records · "
                        f"{info['chunks']} chunks"
                    )
                    st.caption(f"Processed: {info['processed_at']}")
                with col_b:
                    st.markdown('<span class="status-pill">● Processed</span>', unsafe_allow_html=True)
                    if st.button("Remove", key=f"remove_document_{doc_id}"):
                        try:
                            delete_document(doc_id)
                        except Exception as error:
                            st.error(f"Document removal failed ({type(error).__name__}).")
                        else:
                            st.session_state.processed_files.pop(doc_id, None)
                            st.session_state.all_chunks = [
                                chunk for chunk in st.session_state.all_chunks
                                if chunk.get("document_id") != doc_id
                            ]
                            st.session_state.document_summaries.pop(doc_id, None)
                            st.session_state.document_analyses.pop(doc_id, None)
                            st.session_state.last_search_results = None
                            st.session_state.indexed_documents.discard(doc_id)
                            for conversation in st.session_state.conversations.values():
                                conversation["document_ids"] = [
                                    item for item in conversation.get("document_ids", [])
                                    if item != doc_id
                                ]
                            st.session_state.indexed = bool(st.session_state.processed_files) and all(
                                item in st.session_state.indexed_documents
                                for item in st.session_state.processed_files
                            )
                            st.session_state.indexed_chunks = sum(
                                info["chunks"]
                                for item, info in st.session_state.processed_files.items()
                                if item in st.session_state.indexed_documents
                            )
                            st.success("Document and its indexed passages were removed.")
                            st.rerun()
    else:
        st.markdown(
            '<div class="info-panel"><b>No documents yet</b><br><span class="muted-small">Upload a PDF, DOCX or TXT file above to begin.</span></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="section-heading">Build the searchable knowledge base</div>', unsafe_allow_html=True)
    st.caption("Indexing converts text chunks into embeddings and stores them in ChromaDB.")

    if st.button("⚡ Index documents in ChromaDB", type="primary", disabled=not st.session_state.all_chunks):
        try:
            with st.spinner("Generating embeddings and indexing document chunks..."):
                stored = store_chunks(st.session_state.all_chunks)

            st.session_state.indexed = True
            st.session_state.indexed_documents = set(st.session_state.processed_files.keys())
            st.session_state.indexed_chunks = sum(
                info["chunks"] for info in st.session_state.processed_files.values()
            )

            st.success(f"Indexing completed. The vector store reported {stored} stored chunk(s).")
        except Exception as error:
            st.error(f"Indexing failed ({type(error).__name__}). Check model availability and local storage permissions.")

    if st.session_state.all_chunks:
        with st.expander("Preview extracted chunks"):
            for index, chunk in enumerate(st.session_state.all_chunks[:30], start=1):
                title = (
                    f"{chunk.get('file_name', 'Document')} · "
                    f"Chunk {chunk.get('chunk_id', index)} · "
                    f"Page {chunk.get('page_number', 'N/A')}"
                )
                with st.expander(title):
                    st.write(chunk.get("text", ""))
            if len(st.session_state.all_chunks) > 30:
                st.caption("Showing the first 30 chunks. All chunks remain available to the indexer.")


# ============================================================
# SEMANTIC SEARCH
# ============================================================

elif page == "Semantic Search":

    st.markdown('<div class="section-heading">Semantic document search</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Search by meaning, not just exact keywords.</div>',
        unsafe_allow_html=True,
    )

    query = st.text_input(
        "What would you like to find?",
        placeholder="Example: Explain how a C program stores student records",
        key="semantic_query",
    )
    searchable_document_ids = [
        doc_id for doc_id in st.session_state.processed_files
        if doc_id in st.session_state.indexed_documents
    ]
    searchable_labels = {
        doc_id: st.session_state.processed_files[doc_id]["file_name"]
        for doc_id in searchable_document_ids
    }
    selected_search_documents = st.multiselect(
        "Limit search to documents",
        searchable_document_ids,
        default=searchable_document_ids,
        format_func=lambda doc_id: searchable_labels[doc_id],
        key="semantic_document_filter_" + "_".join(searchable_document_ids),
    )

    search_col, hint_col = st.columns([1, 2])
    with search_col:
        run_search = st.button("🔎 Search knowledge base", type="primary", use_container_width=True)
    with hint_col:
        st.caption("Tip: Ask a natural-language question or describe the information you need.")

    if run_search:
        if not query.strip():
            st.warning("Enter a search query first.")
        elif not selected_search_documents:
            st.warning("Select at least one indexed document to search.")
        elif not st.session_state.indexed:
            st.warning("Please process and index documents in the Documents workspace first.")
        else:
            try:
                with st.spinner("Finding the most relevant passages..."):
                    st.session_state.last_search_results = search_chunks(
                        query,
                        top_k=5,
                        document_ids=selected_search_documents,
                    )
                    st.session_state.last_search_query = query
            except Exception as error:
                st.error(f"Search failed ({type(error).__name__}). Check that the documents are indexed and try again.")

    results = st.session_state.last_search_results
    if results:
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        st.markdown(f"### Results for “{st.session_state.last_search_query}”")

        if not documents:
            st.info("No matching passages were found.")
        else:
            st.caption(f"{len(documents)} relevant passage(s) retrieved.")
            for index, text in enumerate(documents):
                metadata = metadatas[index] if index < len(metadatas) else {}
                distance = distances[index] if index < len(distances) else None
                file_name = metadata.get("file_name", "Unknown document")
                page_number = metadata.get("page_number", "Unknown")
                distance_label = f"{distance:.4f}" if isinstance(distance, (int, float)) else "N/A"

                with st.expander(f"Result {index + 1} · {file_name} · Page {page_number}", expanded=(index == 0)):
                    st.write(text)
                    st.caption(f"Source: {file_name} · Page: {page_number} · Vector distance: {distance_label}")

    elif not st.session_state.indexed:
        st.markdown(
            '<div class="info-panel"><b>Your knowledge base is waiting</b><br><span class="muted-small">Process and index at least one document to enable semantic search.</span></div>',
            unsafe_allow_html=True,
        )


# ============================================================
# AI ASSISTANT
# ============================================================

elif page == "AI Assistant":

    st.markdown('<div class="section-heading">IntelliAssist AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Ask questions about your documents and receive grounded answers with source references.</div>',
        unsafe_allow_html=True,
    )

    top_a, top_b = st.columns([4, 1])
    with top_a:
        if st.session_state.indexed:
            st.markdown('<span class="status-pill">● Knowledge base connected</span>', unsafe_allow_html=True)
        else:
            st.warning("Your knowledge base has not been indexed yet. Visit Documents to process and index files.")
    with top_b:
        if st.button("＋ New chat", use_container_width=True):
            conversation = create_conversation(
                document_ids=list(st.session_state.indexed_documents)
            )
            st.session_state.conversations[conversation["id"]] = conversation
            st.session_state.active_conversation_id = conversation["id"]
            st.session_state.messages = conversation["messages"]
            st.rerun()

    available_document_ids = [
        doc_id for doc_id in st.session_state.processed_files
        if doc_id in st.session_state.indexed_documents
    ]
    active_conversation = st.session_state.conversations.get(
        st.session_state.active_conversation_id
    )
    current_document_ids = (
        active_conversation.get("document_ids", available_document_ids)
        if active_conversation
        else available_document_ids
    )
    document_labels = {
        doc_id: st.session_state.processed_files[doc_id]["file_name"]
        for doc_id in available_document_ids
    }
    selection_key = "chat_documents_" + (
        st.session_state.active_conversation_id or "new"
    ) + "_" + "_".join(available_document_ids)
    selected_document_ids = st.multiselect(
        "Documents for this conversation",
        available_document_ids,
        default=[doc_id for doc_id in current_document_ids if doc_id in available_document_ids],
        format_func=lambda doc_id: document_labels[doc_id],
        key=selection_key,
        help="Choose which indexed documents the assistant can use in this conversation.",
    )
    if active_conversation:
        active_conversation["document_ids"] = selected_document_ids

    starter_questions = [
        "Summarise the main topics in my documents.",
        "Explain a difficult concept in simple language.",
        "What are the key points I should remember?",
    ]

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="info-panel">
                <b>Welcome to your document assistant.</b><br>
                <span class="muted-small">Ask a question below, or use one of these examples to get started.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        suggestion_cols = st.columns(3)
        for index, suggestion in enumerate(starter_questions):
            with suggestion_cols[index]:
                if st.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    pending_question = st.session_state.pop("pending_question", None)
    user_question = st.chat_input("Ask anything about your uploaded documents...")

    question_to_process = user_question or pending_question

    if question_to_process:
        if not st.session_state.indexed:
            st.warning("Please index your documents before asking the AI assistant.")
        else:
            active_id = st.session_state.active_conversation_id
            if active_id not in st.session_state.conversations:
                conversation = create_conversation(
                    document_ids=selected_document_ids
                )
                st.session_state.conversations[conversation["id"]] = conversation
                active_id = conversation["id"]
                st.session_state.active_conversation_id = active_id
                st.session_state.messages = conversation["messages"]
            conversation = st.session_state.conversations[active_id]
            if not conversation["messages"]:
                conversation["title"] = question_to_process.strip()[:60] or "New conversation"
            if not conversation.get("document_ids"):
                conversation["document_ids"] = selected_document_ids

            st.session_state.messages.append({
                "role": "user",
                "content": question_to_process,
            })

            with st.chat_message("user"):
                st.markdown(question_to_process)

            history = st.session_state.messages[:-1]

            with st.chat_message("assistant"):
                with st.spinner("Searching your documents and composing an answer..."):
                    try:
                        result = generate_answer(
                            question_to_process,
                            chat_history=history,
                            document_ids=[
                                doc_id for doc_id in conversation["document_ids"]
                                if doc_id in st.session_state.processed_files
                                and doc_id in st.session_state.indexed_documents
                            ],
                        )

                        answer = result.get("answer", "I could not generate an answer.")
                        sources = result.get("sources", [])

                        st.markdown(answer)
                        render_sources(sources)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })

                    except Exception as error:
                        st.error("The assistant could not complete this request.")
                        st.caption(f"Technical error: {type(error).__name__}")


# ============================================================
# AI DOCUMENT SUMMARISATION
# ============================================================

elif page == "AI Summarisation":

    st.markdown('<div class="section-heading">AI document summarisation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Create summaries from the complete extracted document, not only retrieved search chunks.</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.processed_files:
        st.info("Upload and process a PDF, DOCX or TXT file in the Documents workspace first.")
    else:
        document_options = {
            info["file_name"] + " · " + doc_id[:8]: doc_id
            for doc_id, info in st.session_state.processed_files.items()
        }
        selected_label = st.selectbox(
            "Select a document to summarise",
            list(document_options.keys()),
            key="summary_document_select",
        )
        selected_id = document_options[selected_label]
        selected_info = st.session_state.processed_files[selected_id]
        full_text = selected_info.get("full_text", "")

        st.markdown(
            f"**Selected document:** {selected_info['file_name']}\n\n"
            f"{selected_info['characters']:,} characters · {selected_info['pages']} page/section records"
        )

        summary_style = st.selectbox(
            "Summary style",
            ["Concise overview", "Detailed summary", "Key points for revision"],
        )

        style_instructions = {
            "Concise overview": "Write a concise overview in clear language. Use headings where helpful.",
            "Detailed summary": "Write a detailed, well-structured summary covering all major sections, concepts, facts and conclusions.",
            "Key points for revision": "Create study notes with the most important concepts, definitions, facts and takeaways in bullet points.",
        }

        if not full_text.strip():
            st.error("The full extracted text is not available for this document. Re-upload and process it using the updated application.")
        else:
            st.caption("The summariser reads all extracted page/section text. Long documents are summarised in overlapping sections and then combined.")

            if st.button("✨ Generate full-document summary", type="primary"):
                if not has_api_key():
                    st.error("Gemini credentials are not configured. Set GOOGLE_API_KEY in .env or deployment secrets.")
                else:
                    try:
                        llm = get_llm()

                        # Keep requests bounded while covering the entire document.
                        # A small overlap reduces the chance of losing context at boundaries.
                        window_size = 12000
                        overlap = 800
                        step = window_size - overlap
                        segments = [full_text[i:i + window_size] for i in range(0, len(full_text), step)]
                        partial_summaries = []
                        progress = st.progress(0, text="Reading the complete document...")

                        for segment_index, segment in enumerate(segments, start=1):
                            prompt = f"""You are an accurate document analyst. Summarise only the information in the supplied document section. Do not invent facts. Preserve important names, numbers, dates, definitions and technical terms. If something is unclear, say so.

DOCUMENT: {selected_info['file_name']}
SECTION: {segment_index} of {len(segments)}

TASK: {style_instructions[summary_style]}

DOCUMENT TEXT:
{segment}"""
                            response = llm.invoke(prompt)
                            partial_summaries.append(extract_response_text(response))
                            progress.progress(segment_index / len(segments), text=f"Summarising section {segment_index} of {len(segments)}...")

                        if len(partial_summaries) == 1:
                            final_summary = partial_summaries[0]
                        else:
                            combine_prompt = f"""Combine the following section summaries into one coherent summary of the complete document. Remove repetition, retain all important information, preserve factual accuracy, and do not add facts that are not present.

STYLE: {style_instructions[summary_style]}
DOCUMENT: {selected_info['file_name']}

SECTION SUMMARIES:
""" + "\n\n---\n\n".join(partial_summaries)
                            final_summary = extract_response_text(llm.invoke(combine_prompt))

                        st.session_state.document_summaries[selected_id] = {
                            "summary": final_summary,
                            "style": summary_style,
                            "generated_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                            "sections_covered": len(segments),
                        }
                        progress.empty()
                        st.success(f"Summary generated from the complete document ({len(segments)} section(s) analysed).")
                    except Exception as error:
                        st.error("Summary generation failed. Check the API key and Gemini model setting, then try again.")
                        st.caption(f"Technical error: {type(error).__name__}")

            saved_summary = st.session_state.document_summaries.get(selected_id)
            if saved_summary:
                st.divider()
                st.markdown("### Document summary")
                st.caption(f"{saved_summary['style']} · Generated {saved_summary['generated_at']} · {saved_summary['sections_covered']} section(s) analysed")
                st.markdown(saved_summary["summary"])
                st.download_button(
                    "⬇️ Download summary (.txt)",
                    data=(f"INTELLIASSIST AI — DOCUMENT SUMMARY\nDocument: {selected_info['file_name']}\nStyle: {saved_summary['style']}\nGenerated: {saved_summary['generated_at']}\n\n{saved_summary['summary']}"),
                    file_name=f"{Path(selected_info['file_name']).stem}_summary.txt",
                    mime="text/plain",
                )


# ============================================================
# DOCUMENT INSIGHTS
# ============================================================

elif page == "Document Insights":

    st.markdown('<div class="section-heading">Document insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">A quick overview of the content currently processed in this workspace.</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.processed_files:
        st.markdown(
            '<div class="info-panel"><b>No document insights available yet</b><br><span class="muted-small">Upload and process documents to see document-level statistics here.</span></div>',
            unsafe_allow_html=True,
        )
    else:
        total_docs = len(st.session_state.processed_files)
        total_chars = sum(info["characters"] for info in st.session_state.processed_files.values())
        total_pages = sum(info["pages"] for info in st.session_state.processed_files.values())
        total_chunks = sum(info["chunks"] for info in st.session_state.processed_files.values())

        a, b, c, d = st.columns(4)
        with a:
            metric_card("DOCUMENTS", total_docs, "Files processed")
        with b:
            metric_card("TEXT LENGTH", f"{total_chars:,}", "Characters extracted")
        with c:
            metric_card("PAGES / SECTIONS", total_pages, "Extracted records")
        with d:
            metric_card("CHUNKS", total_chunks, "Retrieval segments")

        st.write("")
        st.markdown("### Document breakdown")
        for info in st.session_state.processed_files.values():
            with st.container(border=True):
                st.markdown(f"**📄 {info['file_name']}**")
                st.progress(min(info["characters"] / max(total_chars, 1), 1.0))
                st.caption(
                    f"{info['characters']:,} characters · "
                    f"{info['pages']} page/section records · "
                    f"{info['chunks']} chunks"
                )

        st.write("")
        st.markdown("### Sentiment and intent analysis")
        st.caption(
            "Classify the tone and purpose of representative passages from an uploaded document. "
            "Long documents are sampled across their full text to keep analysis responsive."
        )
        analysis_options = {
            f"{info['file_name']} · {doc_id[:8]}": doc_id
            for doc_id, info in st.session_state.processed_files.items()
        }
        selected_analysis_label = st.selectbox(
            "Document to analyse",
            list(analysis_options),
            key="insights_document_select",
        )
        selected_analysis_id = analysis_options[selected_analysis_label]
        selected_analysis_info = st.session_state.processed_files[selected_analysis_id]

        if st.button("Analyse document tone and intent", type="primary"):
            try:
                with st.spinner("Reviewing representative passages with Gemini..."):
                    st.session_state.document_analyses[selected_analysis_id] = analyse_document(
                        selected_analysis_info.get("full_text", ""),
                        get_llm(),
                    )
            except Exception as error:
                st.error("Document analysis failed. Check your Gemini API key and model setting, then try again.")
                st.caption(f"Technical error: {type(error).__name__}")

        analysis = st.session_state.document_analyses.get(selected_analysis_id)
        if analysis:
            st.success(
                f"Overall tone: **{analysis['sentiment']}** · "
                f"Overall intent: **{analysis['intent']}**"
            )
            st.caption(
                f"Classified {analysis['analysed_excerpt_count']} of "
                f"{analysis['sampled_excerpt_count']} sampled passages. "
                "These labels describe the sampled text and may not capture every viewpoint in a long document."
            )
            sentiment_col, intent_col = st.columns(2)
            with sentiment_col:
                st.markdown("#### Sentiment")
                for label, count in analysis["sentiment_counts"].items():
                    if count:
                        st.markdown(f"**{label}** · {count} passage(s)")
            with intent_col:
                st.markdown("#### Intent")
                for label, count in analysis["intent_counts"].items():
                    if count:
                        st.markdown(f"**{label}** · {count} passage(s)")

            st.markdown("#### Representative passages")
            for row in analysis["excerpts"]:
                with st.expander(
                    f"Passage {row['index']} · {row['sentiment']} · {row['intent']}"
                ):
                    st.write(row["excerpt"])
                    st.caption(row["explanation"] or "The model did not provide an explanation for this passage.")


# ============================================================
# FOOTER
# ============================================================

render_footer()
