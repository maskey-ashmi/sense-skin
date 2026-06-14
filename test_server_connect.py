#!/usr/bin/env python3
"""
Test server connection
"""
try:
    import requests
    response = requests.get("http://127.0.0.1:5000/")
    print(f"✅ Server responded! Status code: {response.status_code}")
    print(f"Response length: {len(response.text)}")
except Exception as e:
    print(f"❌ Error connecting to server: {e}")
    import traceback
    traceback.print_exc()
