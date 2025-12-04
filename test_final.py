#!/usr/bin/env python3
"""
Final test - simulating exact Streamlit app behavior
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("🧪 Final Test - Simulating Streamlit App Behavior")
print("=" * 50)

try:
    import chromadb
    from langchain_community.document_loaders import WebBaseLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_chroma import Chroma
    from langchain.prompts import ChatPromptTemplate
    from langchain.schema.runnable import RunnablePassthrough
    from langchain.schema.output_parser import StrOutputParser

    print("1. Loading documents...")
    urls = [
        "https://basecamp.com/handbook",
        "https://basecamp.com/handbook/benefits-and-perks",
        "https://basecamp.com/handbook/work-life-balance",
    ]
    loader = WebBaseLoader(urls)
    documents = loader.load()
    print(f"   ✅ Loaded {len(documents)} documents")

    print("2. Creating chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks")

    print("3. Creating EphemeralClient (no persistence)...")
    client = chromadb.EphemeralClient()
    print("   ✅ EphemeralClient created")

    print("4. Creating embeddings and vector store...")
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="basecamp-handbook",
        client=client
    )
    print("   ✅ Vector store created successfully")

    print("5. Setting up retriever and RAG chain...")
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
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
    print("   ✅ RAG chain ready")

    print("\n6. Testing the problematic query...")
    print("   Question: 'How does Basecamp support work-life balance?'")
    answer = rag_chain.invoke("How does Basecamp support work-life balance?")

    print("\n" + "=" * 50)
    print("✅ SUCCESS! No 'no such table: collections' error!")
    print("\nAnswer:")
    print(answer)
    print("=" * 50)

    print("\n✨ The app is working correctly!")
    print("🌐 You can now use it at: http://localhost:8501")

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()