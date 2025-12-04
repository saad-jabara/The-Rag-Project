#!/usr/bin/env python3
"""
Test script to verify OpenAI API connection
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

def test_openai_connection():
    """Test if the OpenAI API key is valid and working"""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key or api_key == "your_api_key_here":
        print("❌ Error: Please set your OpenAI API key in the .env file")
        print("   1. Open the .env file in this directory")
        print("   2. Replace 'your_api_key_here' with your actual API key")
        print("   3. Save the file and run this test again")
        return False

    try:
        print("🔍 Testing OpenAI API connection...")
        client = OpenAI(api_key=api_key)

        # Make a simple test request
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Say 'API connection successful!' in 5 words or less"}],
            max_tokens=20
        )

        print("✅ Success! OpenAI API is connected and working.")
        print(f"📝 Test response: {response.choices[0].message.content}")
        return True

    except Exception as e:
        print(f"❌ Error connecting to OpenAI API: {str(e)}")
        if "insufficient_quota" in str(e):
            print("   Your API key has insufficient quota. Please check your OpenAI billing.")
        elif "Invalid" in str(e) or "Incorrect" in str(e):
            print("   Your API key appears to be invalid. Please check it's correct.")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("OpenAI API Connection Test")
    print("=" * 60)
    print()
    test_openai_connection()
    print()
    print("=" * 60)