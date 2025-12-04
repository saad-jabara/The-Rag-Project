"""
ChatGPT/Claude Style RAG System - Dark/Light Mode
"""

import os
from dotenv import load_dotenv
import streamlit as st
import time
from datetime import datetime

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
    page_title="RAG Assistant | Saad Jabara",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# DARK/LIGHT MODE TOGGLE
# ============================================================================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

# Toggle button in the top right
col1, col2, col3 = st.columns([6, 1, 1])
with col3:
    if st.button("🌙" if not st.session_state.dark_mode else "☀️", key="theme_toggle", help="Toggle dark/light mode"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

# ============================================================================
# DYNAMIC CSS BASED ON THEME
# ============================================================================
if st.session_state.dark_mode:
    # DARK MODE
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

        /* Dark mode colors */
        :root {
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-chat: #1c2128;
            --text-primary: #e6edf3;
            --text-secondary: #8b949e;
            --border-color: #30363d;
            --input-bg: #0d1117;
            --input-text: #e6edf3;
            --user-msg-bg: #1f6feb;
            --assistant-msg-bg: #161b22;
            --hover-bg: #21262d;
        }

        /* Main app background */
        .stApp {
            background-color: var(--bg-primary);
            font-family: 'Inter', sans-serif;
        }

        /* Chat container */
        .chat-container {
            background-color: var(--bg-chat);
            border-radius: 12px;
            padding: 20px;
            margin: 20px 0;
            border: 1px solid var(--border-color);
            max-height: 600px;
            overflow-y: auto;
        }

        /* Message bubbles */
        .user-message {
            background: linear-gradient(135deg, #1f6feb 0%, #58a6ff 100%);
            color: white;
            padding: 12px 18px;
            border-radius: 18px;
            margin: 10px 0;
            max-width: 80%;
            margin-left: auto;
            text-align: left;
            animation: slideInRight 0.3s ease;
        }

        .assistant-message {
            background-color: var(--assistant-msg-bg);
            color: var(--text-primary);
            padding: 12px 18px;
            border-radius: 18px;
            margin: 10px 0;
            max-width: 80%;
            border: 1px solid var(--border-color);
            animation: slideInLeft 0.3s ease;
        }

        /* Input field */
        .stTextInput > div > div > input {
            background-color: var(--input-bg) !important;
            color: var(--input-text) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 24px;
            padding: 12px 20px;
            font-size: 15px;
        }

        .stTextInput > div > div > input:focus {
            border-color: #1f6feb !important;
            box-shadow: 0 0 0 3px rgba(31, 111, 235, 0.2) !important;
        }

        .stTextInput > div > div > input::placeholder {
            color: var(--text-secondary) !important;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #1f6feb 0%, #58a6ff 100%);
            color: white;
            border: none;
            border-radius: 24px;
            padding: 8px 20px;
            font-weight: 500;
            transition: all 0.2s ease;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(31, 111, 235, 0.3);
        }

        /* Header */
        .main-header {
            text-align: center;
            padding: 30px 0;
            color: var(--text-primary);
        }

        .main-header h1 {
            font-size: 2rem;
            font-weight: 600;
            margin: 0;
        }

        /* Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }

        ::-webkit-scrollbar-track {
            background: var(--bg-secondary);
        }

        ::-webkit-scrollbar-thumb {
            background: var(--border-color);
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: #484f58;
        }

        /* Link styles */
        a.portfolio-link {
            color: #58a6ff !important;
            text-decoration: none;
            transition: all 0.2s ease;
            border-bottom: 1px solid transparent;
        }

        a.portfolio-link:hover {
            color: #79c0ff !important;
            border-bottom: 1px solid #79c0ff;
        }

        /* Hide Streamlit elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        /* Animations */
        @keyframes slideInLeft {
            from { opacity: 0; transform: translateX(-20px); }
            to { opacity: 1; transform: translateX(0); }
        }

        @keyframes slideInRight {
            from { opacity: 0; transform: translateX(20px); }
            to { opacity: 1; transform: translateX(0); }
        }

        /* Typing indicator */
        .typing-indicator {
            display: inline-flex;
            align-items: center;
            padding: 12px 18px;
            background-color: var(--assistant-msg-bg);
            border-radius: 18px;
            border: 1px solid var(--border-color);
        }

        .typing-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--text-secondary);
            margin: 0 2px;
            animation: typing 1.4s infinite;
        }

        .typing-dot:nth-child(2) {
            animation-delay: 0.2s;
        }

        .typing-dot:nth-child(3) {
            animation-delay: 0.4s;
        }

        @keyframes typing {
            0%, 60%, 100% { opacity: 0.3; }
            30% { opacity: 1; }
        }
    </style>
    """, unsafe_allow_html=True)
else:
    # LIGHT MODE
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

        /* Light mode colors */
        :root {
            --bg-primary: #ffffff;
            --bg-secondary: #f6f8fa;
            --bg-chat: #ffffff;
            --text-primary: #24292f;
            --text-secondary: #57606a;
            --border-color: #d1d9e0;
            --input-bg: #ffffff;
            --input-text: #24292f;
            --user-msg-bg: #0969da;
            --assistant-msg-bg: #f6f8fa;
            --hover-bg: #f6f8fa;
        }

        /* Main app background */
        .stApp {
            background-color: var(--bg-primary);
            font-family: 'Inter', sans-serif;
        }

        /* Chat container */
        .chat-container {
            background-color: var(--bg-chat);
            border-radius: 12px;
            padding: 20px;
            margin: 20px 0;
            border: 1px solid var(--border-color);
            max-height: 600px;
            overflow-y: auto;
        }

        /* Message bubbles */
        .user-message {
            background: linear-gradient(135deg, #0969da 0%, #58a6ff 100%);
            color: white;
            padding: 12px 18px;
            border-radius: 18px;
            margin: 10px 0;
            max-width: 80%;
            margin-left: auto;
            text-align: left;
            animation: slideInRight 0.3s ease;
        }

        .assistant-message {
            background-color: var(--assistant-msg-bg);
            color: var(--text-primary);
            padding: 12px 18px;
            border-radius: 18px;
            margin: 10px 0;
            max-width: 80%;
            border: 1px solid var(--border-color);
            animation: slideInLeft 0.3s ease;
        }

        /* Input field - HIGH CONTRAST FIX */
        .stTextInput > div > div > input {
            background-color: var(--input-bg) !important;
            color: var(--input-text) !important;
            border: 2px solid var(--border-color) !important;
            border-radius: 24px;
            padding: 12px 20px;
            font-size: 15px;
            font-weight: 400;
        }

        .stTextInput > div > div > input:focus {
            border-color: #0969da !important;
            box-shadow: 0 0 0 3px rgba(9, 105, 218, 0.1) !important;
        }

        .stTextInput > div > div > input::placeholder {
            color: var(--text-secondary) !important;
            opacity: 0.7;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #0969da 0%, #58a6ff 100%);
            color: white;
            border: none;
            border-radius: 24px;
            padding: 8px 20px;
            font-weight: 500;
            transition: all 0.2s ease;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(9, 105, 218, 0.2);
        }

        /* Header */
        .main-header {
            text-align: center;
            padding: 30px 0;
            color: var(--text-primary);
        }

        .main-header h1 {
            font-size: 2rem;
            font-weight: 600;
            margin: 0;
        }

        /* Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }

        ::-webkit-scrollbar-track {
            background: var(--bg-secondary);
        }

        ::-webkit-scrollbar-thumb {
            background: var(--border-color);
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: #a8b1ba;
        }

        /* Link styles */
        a.portfolio-link {
            color: #58a6ff !important;
            text-decoration: none;
            transition: all 0.2s ease;
            border-bottom: 1px solid transparent;
        }

        a.portfolio-link:hover {
            color: #79c0ff !important;
            border-bottom: 1px solid #79c0ff;
        }

        /* Hide Streamlit elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        /* Animations */
        @keyframes slideInLeft {
            from { opacity: 0; transform: translateX(-20px); }
            to { opacity: 1; transform: translateX(0); }
        }

        @keyframes slideInRight {
            from { opacity: 0; transform: translateX(20px); }
            to { opacity: 1; transform: translateX(0); }
        }

        /* Typing indicator */
        .typing-indicator {
            display: inline-flex;
            align-items: center;
            padding: 12px 18px;
            background-color: var(--assistant-msg-bg);
            border-radius: 18px;
            border: 1px solid var(--border-color);
        }

        .typing-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--text-secondary);
            margin: 0 2px;
            animation: typing 1.4s infinite;
        }

        .typing-dot:nth-child(2) {
            animation-delay: 0.2s;
        }

        .typing-dot:nth-child(3) {
            animation-delay: 0.4s;
        }

        @keyframes typing {
            0%, 60%, 100% { opacity: 0.3; }
            30% { opacity: 1; }
        }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="main-header">
    <h1>🧠 AI Knowledge Assistant</h1>
    <p style="font-size: 14px; opacity: 0.9; margin-top: 8px;">
        RAG System with Semantic Search | Built by
        <a href="https://saad-jabara.github.io/" target="_blank" class="portfolio-link">Saad Jabara</a>
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# CHECK API KEY
# ============================================================================
if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ Please set your OpenAI API key in the `.env` file to continue.")
    st.stop()

# ============================================================================
# INITIALIZE SYSTEM
# ============================================================================
if "rag_initialized" not in st.session_state:
    # Initialize silently without any visible spinner or container
    try:
        # Load documents
        urls = [
            "https://basecamp.com/handbook/benefits-and-perks",
            "https://basecamp.com/handbook/work-life-balance",
            "https://basecamp.com/handbook/how-we-work"
        ]

        loader = WebBaseLoader(urls)
        documents = loader.load()

        # Process documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)

        # Create embeddings
        embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        # Setup retrieval system
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

        prompt_template = ChatPromptTemplate.from_template("""
You are a helpful AI assistant. Use the provided context to answer questions accurately.
If the information is not in the context, politely indicate that you don't have that information.

Context:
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

        # Store in session state
        st.session_state.rag_chain = rag_chain
        st.session_state.retriever = retriever
        st.session_state.rag_initialized = True

        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Removed the success message - not needed
        st.rerun()

    except Exception as e:
        st.error(f"Initialization Error: {str(e)}")
        st.stop()

# ============================================================================
# CHAT HISTORY DISPLAY
# ============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat container
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Show chat history
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f'''
        <div class="user-message">
            <div style="font-size: 12px; opacity: 0.7; margin-bottom: 4px;">You</div>
            {message["content"]}
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="assistant-message">
            <div style="font-size: 12px; opacity: 0.7; margin-bottom: 4px;">Assistant</div>
            {message["content"]}
        </div>
        ''', unsafe_allow_html=True)

# Welcome message if no messages
if not st.session_state.messages:
    st.markdown('''
    <div class="assistant-message">
        <div style="font-size: 12px; opacity: 0.7; margin-bottom: 4px;">Assistant</div>
        Welcome! I'm an intelligent RAG assistant demonstrating advanced retrieval-augmented generation capabilities.
        I can answer questions about Basecamp's company handbook using semantic search and contextual understanding.
        How may I assist you today?
    </div>
    ''', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# INPUT AREA (CHATGPT STYLE)
# ============================================================================
with st.container():
    col1, col2 = st.columns([5, 1])

    with col1:
        user_input = st.text_input(
            "",
            placeholder="Message AI Assistant...",
            key="user_input",
            label_visibility="collapsed"
        )

    with col2:
        send_button = st.button("Send", type="primary", use_container_width=True)

# ============================================================================
# QUICK ACTIONS
# ============================================================================
if not st.session_state.messages:
    st.markdown("<div style='margin-top: 20px;'>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    suggestions = [
        "What benefits does Basecamp offer?",
        "Tell me about work-life balance",
        "How does Basecamp communicate?"
    ]

    for col, suggestion in zip([col1, col2, col3], suggestions):
        with col:
            if st.button(suggestion, key=f"suggestion_{suggestion}", use_container_width=True):
                user_input = suggestion
                send_button = True
    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# PROCESS MESSAGE
# ============================================================================
if send_button and user_input:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Show typing indicator
    with st.spinner(""):
        st.markdown('''
        <div class="typing-indicator">
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        </div>
        ''', unsafe_allow_html=True)

        try:
            # Get response
            response = st.session_state.rag_chain.invoke(user_input)

            # Add assistant message to history
            st.session_state.messages.append({"role": "assistant", "content": response})

            # Refresh to show new messages
            st.rerun()

        except Exception as e:
            st.error(f"Error: {str(e)}")

# ============================================================================
# CLEAR CHAT BUTTON
# ============================================================================
if st.session_state.messages:
    if st.button("🗑️ Clear Chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("""
<div style="text-align: center; margin-top: 50px; padding: 20px 0; border-top: 1px solid var(--border-color);">
    <p style="color: var(--text-secondary); font-size: 12px; margin: 0;">
        Powered by FAISS • LangChain • OpenAI GPT-3.5
    </p>
    <p style="color: var(--text-secondary); font-size: 11px; margin-top: 5px;">
        © 2024 <a href="https://saad-jabara.github.io/" target="_blank" class="portfolio-link">Saad Jabara</a> | AI Engineering Portfolio Project
    </p>
</div>
""", unsafe_allow_html=True)