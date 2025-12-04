#!/usr/bin/env python3
"""
Test FAISS implementation - No ChromaDB!
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("🧪 Testing FAISS Implementation")
print("=" * 50)

try:
    from langchain_community.document_loaders import WebBaseLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_community.vectorstores import FAISS
    from langchain.prompts import ChatPromptTemplate
    from langchain.schema.runnable import RunnablePassthrough
    from langchain.schema.output_parser import StrOutputParser

    print("1. Loading documents...")
    urls = ["https://basecamp.com/handbook/benefits-and-perks"]
    loader = WebBaseLoader(urls)
    documents = loader.load()
    print(f"   ✅ Loaded {len(documents)} document")

    print("2. Creating chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks")

    print("3. Creating FAISS vector store (no database!)...")
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    print("   ✅ FAISS vector store created successfully!")

    print("4. Setting up RAG chain...")
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

    prompt_template = ChatPromptTemplate.from_template("""
Use the context to answer the question.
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
    print("   ✅ RAG chain ready")

    print("\n5. Testing the query that was failing...")
    question = "What benefits does Basecamp offer employees?"
    print(f"   Question: '{question}'")
    answer = rag_chain.invoke(question)

    print("\n" + "=" * 50)
    print("✅ SUCCESS! NO DATABASE ERRORS!")
    print("\nAnswer:")
    print(answer)
    print("=" * 50)
    print("\n✨ FAISS is working perfectly!")
    print("🚀 No ChromaDB, No 'no such table' errors!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()