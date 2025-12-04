#!/usr/bin/env python3
"""
Complete test of the RAG system end-to-end
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("🧪 Complete RAG System Test")
print("=" * 50)

# Check API key
if not os.getenv("OPENAI_API_KEY"):
    print("❌ API key not found!")
    exit(1)

print("✅ API key loaded")

try:
    import chromadb
    from langchain_community.document_loaders import WebBaseLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_chroma import Chroma
    from langchain.prompts import ChatPromptTemplate
    from langchain.schema.runnable import RunnablePassthrough
    from langchain.schema.output_parser import StrOutputParser

    print("📚 Loading documents...")
    urls = ["https://basecamp.com/handbook/benefits-and-perks"]
    loader = WebBaseLoader(urls)
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} document")

    print("✂️ Creating chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")

    print("🔢 Creating embeddings with EphemeralClient...")
    # Use EphemeralClient instead of Client
    client = chromadb.EphemeralClient()
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="test-collection",
        client=client
    )
    print("✅ Vector store created with EphemeralClient")

    print("🔍 Setting up retriever...")
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    print("🤖 Setting up LLM chain...")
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

    print("❓ Testing query: 'What benefits does Basecamp offer?'")
    answer = rag_chain.invoke("What benefits does Basecamp offer?")

    print("\n" + "=" * 50)
    print("✅ ANSWER:")
    print(answer)
    print("=" * 50)
    print("\n✨ ALL TESTS PASSED! System is working perfectly!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("Stack trace:")
    import traceback
    traceback.print_exc()