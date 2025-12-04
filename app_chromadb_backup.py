"""
RAG System Frontend - Streamlit Web UI (Fixed Version)
Interactive interface for the Basecamp Handbook Q&A RAG system
"""

import os
from dotenv import load_dotenv
import streamlit as st

# Load environment variables from .env file
load_dotenv()

from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Basecamp RAG Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS STYLING
# ============================================================================
st.markdown("""
<style>
    .header {
        text-align: center;
        padding: 20px;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 30px;
    }
    .answer-box {
        background-color: #f0f8ff;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        margin: 15px 0;
    }
    .source-box {
        background-color: #f5f5f5;
        padding: 10px;
        border-radius: 3px;
        margin: 10px 0;
        border-left: 4px solid #28a745;
    }
    .chunk-text {
        font-size: 0.9em;
        line-height: 1.5;
        color: #333;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="header">
    <h1>📚 Basecamp Handbook Q&A</h1>
    <p><em>Powered by RAG (Retrieval-Augmented Generation)</em></p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR - INFORMATION & CONTROLS
# ============================================================================
with st.sidebar:
    st.header("ℹ️ About This System")

    st.markdown("""
    ### What is RAG?
    **Retrieval-Augmented Generation** combines:
    - 🔍 **Semantic Search**: Find relevant handbook sections
    - 🤖 **LLM Generation**: Answer based on actual documents

    ### How It Works
    1. **Loads** Basecamp handbook pages
    2. **Chunks** text into 500-char pieces
    3. **Embeds** using OpenAI's ada-002 model
    4. **Retrieves** top 3 most relevant chunks
    5. **Generates** answers with gpt-3.5-turbo
    """)

    st.divider()

    st.header("🔧 Configuration")
    api_key_status = "✅ Set" if os.getenv("OPENAI_API_KEY") else "❌ Not Set"
    st.write(f"**OpenAI API Key**: {api_key_status}")

    st.divider()

    st.header("📖 Example Questions")
    example_questions = [
        "What benefits does Basecamp offer employees?",
        "How does Basecamp support work-life balance?",
        "What is Basecamp's approach to internal communication?"
    ]
    for i, q in enumerate(example_questions, 1):
        st.caption(f"{i}. {q}")

# ============================================================================
# MAIN CONTENT AREA
# ============================================================================

# Initialize session state
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
    st.session_state.retriever = None
    st.session_state.loading_complete = False

# ============================================================================
# INITIALIZATION - LOAD AND PREPARE RAG SYSTEM
# ============================================================================

@st.cache_resource
def initialize_rag_system():
    """Initialize the RAG system with caching to avoid reloading"""
    import chromadb
    from chromadb.config import Settings

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        return None, None, "API key not set"

    try:
        # Load Documents
        urls = [
            "https://basecamp.com/handbook",
            "https://basecamp.com/handbook/benefits-and-perks",
            "https://basecamp.com/handbook/work-life-balance",
        ]

        loader = WebBaseLoader(urls)
        documents = loader.load()

        # Split Documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)

        # Create Embeddings & Vector Store with ephemeral client
        embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

        # Create ephemeral client that doesn't persist to disk
        client = chromadb.EphemeralClient()

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="basecamp-handbook",
            client=client
        )

        # Setup Retriever
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})

        # Setup LLM & Chain
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

        prompt_template = ChatPromptTemplate.from_template("""
You are a helpful assistant that answers questions about Basecamp's employee handbook.
Use the following context from the handbook to answer the question.
If the answer is not in the context, say "I don't have information about that in the handbook."

Context from the handbook:
{context}

Question: {question}

Answer:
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

        return rag_chain, retriever, None

    except Exception as e:
        return None, None, str(e)

# Initialize the system
if not st.session_state.loading_complete:
    with st.spinner("🚀 Initializing RAG System..."):
        rag_chain, retriever, error = initialize_rag_system()

        if error:
            st.error(f"❌ **Error**: {error}")
            if "API key not set" in error:
                st.info("Please set your OpenAI API key in the .env file and restart the app.")
            st.stop()
        else:
            st.session_state.rag_chain = rag_chain
            st.session_state.retriever = retriever
            st.session_state.loading_complete = True
            st.success("✅ **RAG System Ready!** You can now ask questions.")

# ============================================================================
# QUERY INTERFACE
# ============================================================================

st.markdown("---")
st.header("❓ Ask a Question")

# Create columns for input
col1, col2 = st.columns([4, 1])

# Check if we have an example query to use
default_value = st.session_state.get('example_query', '')

with col1:
    user_query = st.text_input(
        "Enter your question about Basecamp:",
        placeholder="e.g., What are Basecamp's core values?",
        key="query_input",
        value=default_value
    )

with col2:
    search_button = st.button("🔍 Search", use_container_width=True)

# Clear the example query after using it
if 'example_query' in st.session_state:
    del st.session_state['example_query']

# ============================================================================
# PROCESS QUERY AND DISPLAY RESULTS
# ============================================================================

if search_button and user_query:
    with st.spinner("🤖 Searching and generating answer..."):
        try:
            # Get the answer
            answer = st.session_state.rag_chain.invoke(user_query)

            # Get the source chunks
            retrieved_docs = st.session_state.retriever.invoke(user_query)

            # Display Answer
            st.markdown("### ✅ Answer")
            st.markdown(f"""
<div class="answer-box">
    {answer}
</div>
""", unsafe_allow_html=True)

            # Display Source Chunks
            st.markdown("### 📚 Source Chunks (Top 3 Retrieved)")

            for i, doc in enumerate(retrieved_docs, 1):
                with st.expander(f"📄 Chunk {i}", expanded=(i == 1)):
                    st.markdown(f"""
<div class="source-box">
    <div class="chunk-text">
        {doc.page_content}
    </div>
</div>
""", unsafe_allow_html=True)

            st.success("✅ Done!")

        except Exception as e:
            st.error(f"❌ **Error generating answer**: {str(e)}")
            if "insufficient_quota" in str(e):
                st.warning("⚠️ Your OpenAI API key has insufficient quota. Please check your billing.")
            elif "401" in str(e) or "invalid" in str(e):
                st.warning("⚠️ Your OpenAI API key is invalid. Please check your key.")

# ============================================================================
# QUICK EXAMPLE QUERIES
# ============================================================================

st.markdown("---")
st.header("⚡ Quick Examples")

col1, col2, col3 = st.columns(3)

example_queries = [
    "What benefits does Basecamp offer employees?",
    "How does Basecamp support work-life balance?",
    "What is Basecamp's approach to internal communication?"
]

with col1:
    if st.button(example_queries[0], use_container_width=True):
        st.session_state['example_query'] = example_queries[0]
        st.rerun()

with col2:
    if st.button(example_queries[1], use_container_width=True):
        st.session_state['example_query'] = example_queries[1]
        st.rerun()

with col3:
    if st.button(example_queries[2], use_container_width=True):
        st.session_state['example_query'] = example_queries[2]
        st.rerun()

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9em; margin-top: 20px;">
    <p>🤖 Powered by LangChain, ChromaDB, and OpenAI</p>
    <p>Tutorial: <a href="https://www.youtube.com/watch?v=sVcwVQRHIc8">Learn RAG From Scratch</a></p>
</div>
""", unsafe_allow_html=True)