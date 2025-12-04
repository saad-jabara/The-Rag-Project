#!/usr/bin/env python3
"""
Test ChromaDB with in-memory configuration
"""

import os
from dotenv import load_dotenv
import chromadb
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# Load environment variables
load_dotenv()

print("🧪 Testing ChromaDB Configuration")
print("=" * 50)

try:
    # Create in-memory ChromaDB client
    print("1. Creating in-memory ChromaDB client...")
    client = chromadb.Client()
    print("✅ Client created successfully")

    # Load a test document
    print("\n2. Loading test document...")
    urls = ["https://basecamp.com/handbook/benefits-and-perks"]
    loader = WebBaseLoader(urls)
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} document")

    # Create chunks
    print("\n3. Creating chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")

    # Create embeddings and vector store
    print("\n4. Creating embeddings and vector store...")
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="test-collection",
        client=client  # Using in-memory client
    )
    print("✅ Vector store created successfully")

    # Test retrieval
    print("\n5. Testing retrieval...")
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    results = retriever.invoke("What benefits does Basecamp offer?")
    print(f"✅ Retrieved {len(results)} chunks")

    print("\n" + "=" * 50)
    print("✨ All tests passed! ChromaDB is working correctly!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("Please check your configuration.")