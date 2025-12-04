# RAG Project Setup Instructions

## Quick Start Guide

### 1. Add Your OpenAI API Key

**IMPORTANT: You need to add your OpenAI API key before the system will work!**

1. Open the `.env` file in this directory
2. Replace `your_api_key_here` with your actual OpenAI API key
3. Save the file

Example:
```
OPENAI_API_KEY=sk-proj-abc123xyz...  # Your actual key here
```

Get your API key from: https://platform.openai.com/api-keys

### 2. Test Your API Connection

Run this command to verify your API key is working:
```bash
source venv/bin/activate
python test_api_connection.py
```

You should see: "✅ Success! OpenAI API is connected and working."

### 3. Run the Streamlit Frontend

Start the web interface:
```bash
source venv/bin/activate
streamlit run app.py
```

The app will open in your browser at http://localhost:8501

### 4. Test the RAG System

Once the app is running:
1. Wait for the system to initialize (loads documents, creates embeddings)
2. Try asking questions like:
   - "What benefits does Basecamp offer employees?"
   - "How does Basecamp support work-life balance?"
   - "What is Basecamp's approach to internal communication?"

### Alternative: Run the CLI Version

You can also test the system via command line:
```bash
source venv/bin/activate
python rag_system.py
```

## Troubleshooting

### "OPENAI_API_KEY environment variable is not set!"
- Make sure you've added your key to the `.env` file
- Ensure the `.env` file is in the same directory as the scripts

### "insufficient_quota" error
- Your OpenAI account has run out of credits
- Add credits at: https://platform.openai.com/account/billing

### "Invalid API key" error
- Double-check your API key is correct
- Make sure there are no extra spaces or quotes around the key

## Features

This RAG system:
- Loads content from Basecamp's employee handbook
- Chunks text into 500-character pieces with 100-character overlap
- Creates embeddings using OpenAI's text-embedding-ada-002
- Stores vectors in ChromaDB for fast retrieval
- Uses GPT-3.5-turbo to generate answers based on retrieved context
- Provides a user-friendly Streamlit interface

## Project Structure

```
The-Rag-Project/
├── .env                    # Your API key goes here
├── .env.example            # Template for environment variables
├── app.py                  # Streamlit web interface
├── rag_system.py           # Core RAG implementation
├── test_api_connection.py  # API connection tester
├── requirements.txt        # Python dependencies
└── venv/                   # Virtual environment
```