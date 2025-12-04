"""
Professional RAG System - Clean Modern UI
"""

import os
from dotenv import load_dotenv
import streamlit as st
import time

# Load environment variables
load_dotenv()

from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM CSS FOR PROFESSIONAL STYLING
# ============================================================================
st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        margin: 0;
        font-weight: 700;
    }

    .main-header p {
        color: rgba(255, 255, 255, 0.9);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }

    /* Card styling */
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
        border: 1px solid #e5e7eb;
    }

    /* Answer box styling */
    .answer-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
        font-size: 1.05rem;
        line-height: 1.6;
    }

    /* Source box styling */
    .source-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 3px solid #28a745;
        margin: 0.5rem 0;
        font-size: 0.95rem;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: 600;
        border-radius: 25px;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    /* Text input styling */
    .stTextInput > div > div > input {
        border-radius: 25px;
        border: 2px solid #e5e7eb;
        padding: 0.75rem 1.25rem;
        font-size: 1rem;
    }

    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }

    /* Success message styling */
    .success-message {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        color: #0c5460;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }

    /* Info box styling */
    .info-box {
        background: #e7f3ff;
        border-left: 4px solid #2196F3;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }

    /* Metrics styling */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
        text-align: center;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }

    .metric-label {
        color: #6b7280;
        font-size: 0.9rem;
        margin-top: 0.25rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Spinner styling */
    .stSpinner > div {
        border-color: #667eea;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Knowledge Assistant</h1>
    <p>Intelligent Q&A System Powered by Advanced RAG Technology</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# CHECK API KEY
# ============================================================================
if not os.getenv("OPENAI_API_KEY"):
    st.markdown("""
    <div class="card">
        <h3>⚠️ Configuration Required</h3>
        <p>Please set your OpenAI API key in the <code>.env</code> file to continue.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ============================================================================
# INITIALIZE SYSTEM
# ============================================================================
if "rag_initialized" not in st.session_state:
    with st.spinner("🚀 Initializing AI System..."):
        progress = st.progress(0)
        status = st.empty()

        try:
            # Step 1: Load documents
            status.info("📚 Loading knowledge base...")
            progress.progress(20)

            urls = [
                "https://basecamp.com/handbook/benefits-and-perks",
                "https://basecamp.com/handbook/work-life-balance",
                "https://basecamp.com/handbook/how-we-work"
            ]

            loader = WebBaseLoader(urls)
            documents = loader.load()

            # Step 2: Process documents
            status.info("🔄 Processing documents...")
            progress.progress(40)

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )
            chunks = text_splitter.split_documents(documents)

            # Step 3: Create embeddings
            status.info("🧠 Creating semantic embeddings...")
            progress.progress(60)

            embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
            vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            # Step 4: Setup retrieval system
            status.info("⚡ Configuring retrieval system...")
            progress.progress(80)

            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

            prompt_template = ChatPromptTemplate.from_template("""
You are a professional AI assistant. Use the provided context to answer questions accurately and comprehensively.
If the information is not in the context, politely indicate that you don't have that information.

Context:
{context}

Question: {question}

Provide a clear, well-structured answer:
""")

            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)

            rag_chain = (
                {
                    "context": retriever | (lambda docs: format_docs(docs)),
                    "question": RunnablePassthrough(),
                }
                | prompt_template
                | llm
                | StrOutputParser()
            )

            # Store in session state
            st.session_state.rag_chain = rag_chain
            st.session_state.retriever = retriever
            st.session_state.rag_initialized = True
            st.session_state.total_chunks = len(chunks)
            st.session_state.total_docs = len(documents)

            progress.progress(100)
            status.success("✅ System Ready!")
            time.sleep(1)
            progress.empty()
            status.empty()

        except Exception as e:
            st.error(f"Initialization Error: {str(e)}")
            st.stop()

# ============================================================================
# METRICS DISPLAY
# ============================================================================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">✅</div>
        <div class="metric-label">System Status</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{st.session_state.get('total_docs', 0)}</div>
        <div class="metric-label">Documents Loaded</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{st.session_state.get('total_chunks', 0)}</div>
        <div class="metric-label">Knowledge Chunks</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">🚀</div>
        <div class="metric-label">FAISS Engine</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# MAIN QUERY INTERFACE
# ============================================================================
st.markdown("<br>", unsafe_allow_html=True)

# Create the main card for Q&A
st.markdown("""
<div class="card">
    <h2 style="color: #1f2937; margin-top: 0;">💬 Ask Your Question</h2>
</div>
""", unsafe_allow_html=True)

# Query input
col1, col2 = st.columns([5, 1])

with col1:
    user_query = st.text_input(
        "",
        placeholder="Enter your question here...",
        key="query_input",
        label_visibility="collapsed"
    )

with col2:
    search_button = st.button("🔍 Search", use_container_width=True)

# ============================================================================
# QUICK ACTIONS
# ============================================================================
st.markdown("""
<div style="margin: 1.5rem 0;">
    <p style="color: #6b7280; font-size: 0.9rem;">Quick questions:</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

quick_questions = [
    ("💼 Benefits", "What benefits does Basecamp offer employees?"),
    ("⚖️ Work-Life", "How does Basecamp support work-life balance?"),
    ("🗣️ Communication", "What is Basecamp's approach to internal communication?")
]

for col, (label, question) in zip([col1, col2, col3], quick_questions):
    with col:
        if st.button(label, use_container_width=True):
            user_query = question
            search_button = True

# ============================================================================
# PROCESS QUERY
# ============================================================================
if search_button and user_query:
    # Create placeholder for results
    with st.container():
        # Show query
        st.markdown(f"""
        <div class="info-box">
            <strong>Your Question:</strong> {user_query}
        </div>
        """, unsafe_allow_html=True)

        # Process with spinner
        with st.spinner("🔍 Searching knowledge base..."):
            try:
                # Get answer
                start_time = time.time()
                answer = st.session_state.rag_chain.invoke(user_query)
                response_time = time.time() - start_time

                # Get source chunks
                retrieved_docs = st.session_state.retriever.invoke(user_query)

                # Display answer
                st.markdown("""
                <div class="card">
                    <h3 style="color: #1f2937;">📝 Answer</h3>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="answer-box">
                    {answer}
                </div>
                """, unsafe_allow_html=True)

                # Display metadata
                st.markdown(f"""
                <p style="color: #6b7280; font-size: 0.85rem; text-align: right;">
                    ⏱️ Response time: {response_time:.2f}s | 📄 Sources: {len(retrieved_docs)} documents
                </p>
                """, unsafe_allow_html=True)

                # Display sources
                with st.expander("📚 View Source Documents"):
                    for i, doc in enumerate(retrieved_docs, 1):
                        st.markdown(f"""
                        <div class="source-box">
                            <strong>Source {i}</strong><br>
                            <span style="color: #4b5563; font-size: 0.9rem;">
                                {doc.page_content[:500]}{'...' if len(doc.page_content) > 500 else ''}
                            </span>
                        </div>
                        """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #9ca3af; font-size: 0.85rem; padding: 2rem 0; border-top: 1px solid #e5e7eb;">
    <p>Powered by FAISS • LangChain • OpenAI GPT-3.5 • Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)