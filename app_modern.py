"""
Modern RAG System - Clean UI with Effects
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
# CUSTOM CSS WITH ANIMATIONS
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    /* Main container */
    .main {
        padding: 0rem 1rem;
        font-family: 'Inter', sans-serif;
    }

    /* Animated gradient header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-size: 200% 200%;
        animation: gradient 5s ease infinite;
        padding: 3rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 3rem;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
    }

    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .main-header h1 {
        color: white;
        font-size: 3rem;
        margin: 0;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
        animation: fadeInDown 1s ease;
    }

    .main-header p {
        color: rgba(255, 255, 255, 0.95);
        font-size: 1.2rem;
        margin-top: 0.5rem;
        animation: fadeInUp 1s ease;
    }

    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Question card with glass effect */
    .question-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.18);
        margin-bottom: 2rem;
        animation: slideIn 0.5s ease;
    }

    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(-20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    /* Answer box with better contrast */
    .answer-box {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #667eea;
        margin: 1.5rem 0;
        font-size: 1.1rem;
        line-height: 1.8;
        color: #1a1a2e;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.1);
        animation: fadeIn 0.8s ease;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .answer-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.2);
    }

    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Source box with hover effect */
    .source-box {
        background: #f8f9fa;
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 3px solid #28a745;
        margin: 1rem 0;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        color: #2c3e50;
    }

    .source-box:hover {
        background: #e9ecef;
        transform: translateX(5px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
    }

    /* Animated button */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border: none;
        padding: 0.75rem 2.5rem;
        font-weight: 600;
        border-radius: 50px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0% {
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }
        50% {
            box-shadow: 0 4px 25px rgba(102, 126, 234, 0.5);
        }
        100% {
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }
    }

    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.5);
    }

    /* Text input with glow effect */
    .stTextInput > div > div > input {
        border-radius: 50px;
        border: 2px solid #e5e7eb;
        padding: 1rem 1.5rem;
        font-size: 1.05rem;
        transition: all 0.3s ease;
        background: white;
    }

    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1),
                    0 0 20px rgba(102, 126, 234, 0.2);
        transform: translateY(-2px);
    }

    /* Loading animation */
    .loading-wave {
        display: inline-block;
        animation: wave 1.5s ease-in-out infinite;
    }

    @keyframes wave {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }

    /* Quick action buttons */
    .quick-button {
        background: rgba(102, 126, 234, 0.1);
        border: 2px solid rgba(102, 126, 234, 0.3);
        padding: 0.5rem 1rem;
        border-radius: 25px;
        transition: all 0.3s ease;
        cursor: pointer;
    }

    .quick-button:hover {
        background: rgba(102, 126, 234, 0.2);
        border-color: #667eea;
        transform: scale(1.05);
    }

    /* Response time badge */
    .time-badge {
        display: inline-block;
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        color: #0c5460;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        animation: slideInRight 0.5s ease;
    }

    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Spinner styling */
    .stSpinner > div {
        border-color: #667eea !important;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(102, 126, 234, 0.1);
        border-radius: 10px;
        transition: all 0.3s ease;
    }

    .streamlit-expanderHeader:hover {
        background: rgba(102, 126, 234, 0.2);
    }

    /* Success animation */
    @keyframes success {
        0% {
            transform: scale(0);
            opacity: 0;
        }
        50% {
            transform: scale(1.1);
        }
        100% {
            transform: scale(1);
            opacity: 1;
        }
    }

    .success-icon {
        animation: success 0.5s ease;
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
    <div class="question-card">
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
            time.sleep(0.5)  # Visual effect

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
            time.sleep(0.5)

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )
            chunks = text_splitter.split_documents(documents)

            # Step 3: Create embeddings
            status.info("🧠 Creating semantic embeddings...")
            progress.progress(60)
            time.sleep(0.5)

            embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
            vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            # Step 4: Setup retrieval system
            status.info("⚡ Configuring retrieval system...")
            progress.progress(80)
            time.sleep(0.5)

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

            progress.progress(100)
            status.success("✅ System Ready! Ask me anything!")
            time.sleep(1.5)
            progress.empty()
            status.empty()

        except Exception as e:
            st.error(f"Initialization Error: {str(e)}")
            st.stop()

# ============================================================================
# MAIN QUERY INTERFACE
# ============================================================================

# Create the main card for Q&A
st.markdown("""
<div class="question-card">
    <h2 style="color: #1f2937; margin-top: 0; font-size: 1.8rem;">💬 Ask Your Question</h2>
</div>
""", unsafe_allow_html=True)

# Query input
col1, col2 = st.columns([5, 1])

with col1:
    user_query = st.text_input(
        "",
        placeholder="What would you like to know? Type your question here...",
        key="query_input",
        label_visibility="collapsed"
    )

with col2:
    search_button = st.button("🔍 Search", use_container_width=True, type="primary")

# ============================================================================
# QUICK ACTIONS
# ============================================================================
st.markdown("""
<div style="margin: 2rem 0;">
    <p style="color: #6b7280; font-size: 1rem; font-weight: 600;">✨ Try these questions:</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

quick_questions = [
    ("💼 Employee Benefits", "What benefits does Basecamp offer employees?"),
    ("⚖️ Work-Life Balance", "How does Basecamp support work-life balance?"),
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
        # Show query with animation
        st.markdown(f"""
        <div style="background: rgba(102, 126, 234, 0.1); padding: 1rem; border-radius: 10px; margin: 1rem 0;">
            <strong style="color: #667eea;">📝 Your Question:</strong>
            <span style="color: #1a1a2e; font-size: 1.05rem;">{user_query}</span>
        </div>
        """, unsafe_allow_html=True)

        # Process with animated spinner
        with st.spinner("🔍 Searching knowledge base and generating answer..."):
            try:
                # Get answer
                start_time = time.time()
                answer = st.session_state.rag_chain.invoke(user_query)
                response_time = time.time() - start_time

                # Get source chunks
                retrieved_docs = st.session_state.retriever.invoke(user_query)

                # Display answer with animation
                st.markdown("""
                <h3 style="color: #1f2937; margin-top: 2rem;">
                    <span class="success-icon">✨</span> Answer
                </h3>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="answer-box">
                    {answer}
                </div>
                """, unsafe_allow_html=True)

                # Display response time with badge
                st.markdown(f"""
                <div style="text-align: right; margin: 1rem 0;">
                    <span class="time-badge">
                        ⏱️ Response time: {response_time:.2f}s | 📚 Sources: {len(retrieved_docs)}
                    </span>
                </div>
                """, unsafe_allow_html=True)

                # Display sources with animation
                with st.expander("📖 View Source Documents", expanded=False):
                    for i, doc in enumerate(retrieved_docs, 1):
                        st.markdown(f"""
                        <div class="source-box">
                            <strong style="color: #28a745;">Source {i}</strong><br>
                            <p style="color: #2c3e50; margin-top: 0.5rem; line-height: 1.6;">
                                {doc.page_content[:500]}{'...' if len(doc.page_content) > 500 else ''}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                # Success animation
                st.balloons()

            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")
                st.markdown("""
                <div style="background: #fee; padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                    <p style="color: #c00; margin: 0;">
                        Please check your API key and try again. If the problem persists,
                        contact support.
                    </p>
                </div>
                """, unsafe_allow_html=True)

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #9ca3af; font-size: 0.9rem; padding: 2rem 0; border-top: 1px solid #e5e7eb;">
    <p style="margin: 0;">
        <span class="loading-wave">🚀</span>
        Powered by FAISS • LangChain • OpenAI GPT-3.5
        <span class="loading-wave" style="animation-delay: 0.2s;">•</span>
        Built with Streamlit
        <span class="loading-wave" style="animation-delay: 0.4s;">💜</span>
    </p>
</div>
""", unsafe_allow_html=True)