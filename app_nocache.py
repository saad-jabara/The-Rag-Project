"""
RAG System Frontend - Streamlit Web UI (No Cache Version)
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
import chromadb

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
# HEADER
# ============================================================================
st.title("📚 Basecamp Handbook Q&A")
st.caption("Powered by RAG (Retrieval-Augmented Generation)")

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("ℹ️ About This System")
    st.markdown("""
    ### What is RAG?
    **Retrieval-Augmented Generation** combines:
    - 🔍 **Semantic Search**: Find relevant handbook sections
    - 🤖 **LLM Generation**: Answer based on actual documents
    """)

    st.divider()

    st.header("🔧 Configuration")
    api_key_status = "✅ Set" if os.getenv("OPENAI_API_KEY") else "❌ Not Set"
    st.write(f"**OpenAI API Key**: {api_key_status}")

# ============================================================================
# INITIALIZATION - NO CACHING!
# ============================================================================

# Check API key
if not os.getenv("OPENAI_API_KEY"):
    st.error("❌ Please set your OpenAI API key in the .env file")
    st.stop()

# Initialize RAG system without caching
if "rag_initialized" not in st.session_state:
    with st.spinner("🚀 Initializing RAG System (this takes ~30 seconds)..."):
        try:
            # Load a smaller set of documents for faster loading
            urls = [
                "https://basecamp.com/handbook/benefits-and-perks",
            ]

            loader = WebBaseLoader(urls)
            documents = loader.load()
            st.success(f"✅ Loaded {len(documents)} document")

            # Create chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )
            chunks = text_splitter.split_documents(documents)
            st.success(f"✅ Created {len(chunks)} chunks")

            # Create embeddings with EphemeralClient - NO PERSISTENCE!
            client = chromadb.EphemeralClient()
            embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name="basecamp-handbook",
                client=client
            )
            st.success("✅ Embeddings created")

            # Setup retriever
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})

            # Setup LLM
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

            # Create RAG chain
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

            st.success("✅ **RAG System Ready!**")

        except Exception as e:
            st.error(f"❌ Error during initialization: {str(e)}")
            st.stop()

# ============================================================================
# QUERY INTERFACE
# ============================================================================

st.markdown("---")
st.header("❓ Ask a Question")

user_query = st.text_input(
    "Enter your question about Basecamp:",
    placeholder="e.g., What benefits does Basecamp offer employees?"
)

if st.button("🔍 Search", type="primary"):
    if user_query:
        with st.spinner("🤖 Searching and generating answer..."):
            try:
                # Get answer
                answer = st.session_state.rag_chain.invoke(user_query)

                # Get source chunks
                retrieved_docs = st.session_state.retriever.invoke(user_query)

                # Display answer
                st.markdown("### ✅ Answer")
                st.info(answer)

                # Display sources
                st.markdown("### 📚 Source Chunks")
                for i, doc in enumerate(retrieved_docs, 1):
                    with st.expander(f"Chunk {i}"):
                        st.write(doc.page_content)

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# ============================================================================
# QUICK EXAMPLES
# ============================================================================

st.markdown("---")
st.markdown("### ⚡ Quick Examples")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Benefits"):
        st.session_state.example_query = "What benefits does Basecamp offer employees?"
        st.rerun()

with col2:
    if st.button("Work-Life Balance"):
        st.session_state.example_query = "How does Basecamp support work-life balance?"
        st.rerun()

with col3:
    if st.button("Communication"):
        st.session_state.example_query = "What is Basecamp's approach to internal communication?"
        st.rerun()

# Handle example queries
if "example_query" in st.session_state:
    user_query = st.session_state.example_query
    del st.session_state.example_query

    with st.spinner("🤖 Processing example query..."):
        try:
            answer = st.session_state.rag_chain.invoke(user_query)
            st.markdown(f"**Question:** {user_query}")
            st.success(f"**Answer:** {answer}")
        except Exception as e:
            st.error(f"Error: {str(e)}")