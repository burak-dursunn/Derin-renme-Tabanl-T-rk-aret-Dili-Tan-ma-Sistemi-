"""
API Test Script
"""

import requests
import json
import time

def test_api():
    """API'yi test et"""
    base_url = "http://localhost:5000"
    
    print("Testing API endpoints...")
    
    # Health check
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        print(f"Health check: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")
        return False
    
    # Classes endpoint
    try:
        response = requests.get(f"{base_url}/classes", timeout=5)
        print(f"Classes endpoint: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Classes endpoint failed: {e}")
    
    # Home endpoint
    try:
        response = requests.get(f"{base_url}/", timeout=5)
        print(f"Home endpoint: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Home endpoint failed: {e}")
    
    return True

if __name__ == "__main__":
    print("Waiting for API to start...")
    time.sleep(3)
    test_api()

