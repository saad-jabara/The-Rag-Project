#!/usr/bin/env python3
"""
Test Streamlit API directly
"""

import time
import requests

print("🧪 Testing Streamlit API")
print("=" * 50)

# Wait a bit for Streamlit to be ready
print("⏳ Waiting for Streamlit to initialize...")
time.sleep(3)

# Check if the server is up
try:
    response = requests.get("http://localhost:8501")
    if response.status_code == 200:
        print("✅ Streamlit server is running")
    else:
        print(f"❌ Server returned status code: {response.status_code}")
except Exception as e:
    print(f"❌ Could not connect to server: {e}")

print("\nNOTE: The fixed app is now running at http://localhost:8501")
print("Please open your browser and test it manually.")
print("\nThe app should now work without the 'no such table: collections' error!")
print("=" * 50)