#!/usr/bin/env python3
"""
Test script for session management and streaming functionality.
"""

import requests
import json
import time
import sys

BASE_URL = "http://localhost:8000/api/v1/qa"

def test_regular_endpoint():
    """Test the regular Q&A endpoint with session management."""
    print("🔍 Testing regular endpoint with session management...")
    
    # Test 1: First request without session_id (should create new session)
    payload1 = {
        "question": "What is the capital of France?",
        "context": "I'm learning about European geography",
        "max_tokens": 100,
        "temperature": 0.7
    }
    
    response1 = requests.post(f"{BASE_URL}/ask", json=payload1)
    if response1.status_code == 200:
        data1 = response1.json()
        print(f"✅ First request successful")
        print(f"   Session ID: {data1.get('session_id')}")
        print(f"   Answer: {data1.get('answer', '')[:50]}...")
        
        # Test 2: Second request with same session_id
        session_id = data1.get('session_id')
        payload2 = {
            "question": "What about Italy?",
            "session_id": session_id,
            "max_tokens": 100,
            "temperature": 0.7
        }

        response2 = requests.post(f"{BASE_URL}/ask", json=payload2)
        if response2.status_code == 200:
            data2 = response2.json()
            print(f"✅ Second request with session successful")
            print(f"   Session ID: {data2.get('session_id')}")
            print(f"   Same session: {session_id == data2.get('session_id')}")
            print(f"   Answer: {data2.get('answer', '')[:50]}...")
        else:
            print(f"❌ Second request failed: {response2.status_code}")
    else:
        print(f"❌ First request failed: {response1.status_code}")

def test_streaming_endpoint():
    """Test the streaming Q&A endpoint."""
    print("\n🌊 Testing streaming endpoint...")
    
    payload = {
        "question": "Tell me a short story about a cat",
        "max_tokens": 150,
        "temperature": 0.8
    }
    
    try:
        with requests.post(f"{BASE_URL}/ask/stream", json=payload, stream=True) as response:
            if response.status_code == 200:
                print("✅ Streaming request successful")
                session_id = None
                full_content = ""
                
                for line in response.iter_lines(decode_unicode=True):
                    if line and line.startswith("data: "):
                        data_part = line[6:]  # Remove "data: " prefix
                        if data_part == "[DONE]":
                            print("\n✅ Streaming completed")
                            break
                        
                        try:
                            chunk = json.loads(data_part)
                            chunk_type = chunk.get("type")
                            
                            if chunk_type == "session":
                                session_id = chunk.get("session_id")
                                print(f"   Session ID: {session_id}")
                            elif chunk_type == "token":
                                content = chunk.get("content", "")
                                full_content += content
                                print(content, end="", flush=True)
                            elif chunk_type == "complete":
                                metadata = chunk.get("metadata", {})
                                print(f"\n   Tokens used: {metadata.get('tokens_used')}")
                                print(f"   Processing time: {metadata.get('processing_time')}s")
                                print(f"   Session ID: {chunk.get('session_id')}")
                            elif chunk_type == "error":
                                print(f"\n❌ Error in stream: {chunk.get('error')}")
                                
                        except json.JSONDecodeError:
                            print(f"\n⚠️  Could not parse chunk: {data_part}")
            else:
                print(f"❌ Streaming request failed: {response.status_code}")
                print(f"   Response: {response.text}")
                
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")

def test_session_info():
    """Test session info endpoint."""
    print("\n📊 Testing session info endpoint...")
    
    # First create a session
    payload = {
        "question": "Hello, how are you?",
    }
    
    response = requests.post(f"{BASE_URL}/ask", json=payload)
    if response.status_code == 200:
        data = response.json()
        session_id = data.get('session_id')
        print(f"✅ Created session: {session_id}")
        
        # Now get session info
        info_response = requests.get(f"{BASE_URL}/sessions/{session_id}")
        if info_response.status_code == 200:
            info_data = info_response.json()
            print(f"✅ Session info retrieved:")
            print(f"   Created: {info_data.get('created_at')}")
            print(f"   Last used: {info_data.get('last_used')}")
            print(f"   Conversations: {info_data.get('conversation_count')}")
        else:
            print(f"❌ Session info request failed: {info_response.status_code}")
    else:
        print(f"❌ Failed to create session: {response.status_code}")

def main():
    print("🚀 Testing Session Management and Streaming Functionality")
    print("=" * 60)
    
    # Check if server is running
    try:
        health_response = requests.get(f"{BASE_URL}/health", timeout=5)
        if health_response.status_code == 200:
            health_data = health_response.json()
            print(f"✅ Server is running")
            print(f"   Model loaded: {health_data.get('model_loaded')}")
            print(f"   Status: {health_data.get('status')}")
        else:
            print(f"⚠️  Server health check returned: {health_response.status_code}")
    except requests.exceptions.RequestException:
        print("❌ Server is not running or not accessible")
        print("   Please start the server with: .venv/bin/python main.py")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    
    # Run tests
    test_regular_endpoint()
    test_streaming_endpoint() 
    test_session_info()
    
    print("\n" + "=" * 60)
    print("🎉 All tests completed!")

if __name__ == "__main__":
    main()