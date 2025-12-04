#!/usr/bin/env python3
"""
Quick test of the RAG system
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# Load environment variables
load_dotenv()

print("🚀 Quick RAG System Test")
print("=" * 50)

# Check API key
if not os.getenv("OPENAI_API_KEY"):
    print("❌ API key not found!")
    exit(1)

print("✅ API key loaded successfully")
print("🔄 Loading sample document...")

# Load just one page for quick test
urls = ["https://basecamp.com/handbook/benefits-and-perks"]
loader = WebBaseLoader(urls)
documents = loader.load()

print(f"✅ Loaded {len(documents)} document")
print("🔄 Creating embeddings...")

# Quick chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Create embeddings and vector store
embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="quick-test"
)

print(f"✅ Created {len(chunks)} embeddings")
print("🔄 Setting up RAG chain...")

# Setup retriever and LLM
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

prompt_template = ChatPromptTemplate.from_template("""
Use the following context to answer the question.
Context: {context}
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

print("✅ RAG chain ready!")
print("=" * 50)

# Test with a simple question
question = "What benefits does Basecamp offer?"
print(f"\n❓ Question: {question}")
print("🤖 Generating answer...")

answer = rag_chain.invoke(question)
print(f"\n✅ Answer:\n{answer}")
print("\n" + "=" * 50)
print("✨ Test complete! Your RAG system is working perfectly!")