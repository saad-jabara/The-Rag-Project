"""
RAG System Frontend - Using FAISS (No ChromaDB Issues!)
"""

import os
from dotenv import load_dotenv
import streamlit as st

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
    page_title="Basecamp RAG Q&A (FAISS)",
    page_icon="🚀",
    layout="wide"
)

# ============================================================================
# HEADER
# ============================================================================
st.title("🚀 Basecamp Handbook Q&A (FAISS Version)")
st.caption("Using FAISS - Fast, Reliable, No Database Issues!")

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.success("✅ Using FAISS Vector Store")
    st.info("""
    **Why FAISS?**
    - 100% in-memory
    - No database files
    - No cache issues
    - Fast and reliable
    """)

    api_key_status = "✅ Set" if os.getenv("OPENAI_API_KEY") else "❌ Not Set"
    st.write(f"**API Key**: {api_key_status}")

# ============================================================================
# CHECK API KEY
# ============================================================================
if not os.getenv("OPENAI_API_KEY"):
    st.error("❌ Please set your OpenAI API key in the .env file")
    st.stop()

# ============================================================================
# INITIALIZE FAISS RAG SYSTEM
# ============================================================================
if "faiss_initialized" not in st.session_state:
    with st.spinner("🚀 Initializing FAISS RAG System (30 seconds)..."):
        try:
            # Step 1: Load documents
            st.write("📥 Loading documents...")
            urls = [
                "https://basecamp.com/handbook/benefits-and-perks",
                "https://basecamp.com/handbook/work-life-balance",
            ]

            loader = WebBaseLoader(urls)
            documents = loader.load()
            st.success(f"✅ Loaded {len(documents)} documents")

            # Step 2: Split into chunks
            st.write("✂️ Creating chunks...")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )
            chunks = text_splitter.split_documents(documents)
            st.success(f"✅ Created {len(chunks)} chunks")

            # Step 3: Create FAISS vector store
            st.write("🔢 Creating FAISS vector store...")
            embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

            # Create FAISS vector store - pure in-memory, no database!
            vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )
            st.success("✅ FAISS vector store created!")

            # Step 4: Setup retriever
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})

            # Step 5: Setup LLM and chain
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

            # Create the RAG chain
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
            st.session_state.faiss_initialized = True

            st.success("✅ **FAISS RAG System Ready! No database issues!**")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.stop()

# ============================================================================
# QUERY INTERFACE
# ============================================================================
st.markdown("---")
st.header("❓ Ask a Question")

# Query input
col1, col2 = st.columns([5, 1])
with col1:
    user_query = st.text_input(
        "Enter your question about Basecamp:",
        placeholder="e.g., What benefits does Basecamp offer employees?"
    )
with col2:
    search_button = st.button("🔍 Search", type="primary", use_container_width=True)

# Process query
if search_button and user_query:
    with st.spinner("🤖 Generating answer..."):
        try:
            # Get answer
            answer = st.session_state.rag_chain.invoke(user_query)

            # Get source chunks
            retrieved_docs = st.session_state.retriever.invoke(user_query)

            # Display results
            st.markdown("### ✅ Answer")
            st.success(answer)

            # Display sources
            st.markdown("### 📚 Source Chunks")
            for i, doc in enumerate(retrieved_docs, 1):
                with st.expander(f"📄 Chunk {i}"):
                    st.text(doc.page_content)

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.write("Debug info:", str(e))

# ============================================================================
# QUICK TEST BUTTONS
# ============================================================================
st.markdown("---")
st.markdown("### ⚡ Quick Test Questions")

col1, col2, col3 = st.columns(3)

test_questions = [
    "What benefits does Basecamp offer employees?",
    "How does Basecamp support work-life balance?",
    "What perks are available at Basecamp?"
]

for col, question in zip([col1, col2, col3], test_questions):
    with col:
        if st.button(question[:20] + "...", use_container_width=True):
            with st.spinner("Processing..."):
                try:
                    answer = st.session_state.rag_chain.invoke(question)
                    st.info(f"**Q:** {question}")
                    st.success(f"**A:** {answer}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.caption("🚀 Powered by FAISS, LangChain, and OpenAI - No ChromaDB, No Database Errors!")