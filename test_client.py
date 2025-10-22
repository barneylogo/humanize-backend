"""
Simple test client for the Humanizer Chat API
Tests both streaming and non-streaming endpoints with and without humanization
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8000"

def test_streaming(message: str, humanize: bool):
    """Test the streaming endpoint"""
    print(f"\n{'='*60}")
    print(f"STREAMING TEST (humanize={humanize})")
    print(f"{'='*60}")
    print(f"Message: {message}")
    print(f"\nResponse:\n")
    
    try:
        response = requests.post(
            f"{BASE_URL}/chat/stream",
            json={
                "message": message,
                "humanize": humanize,
                "persona": "You are a friendly companion in a role-play chat"
            },
            stream=True,
            timeout=30
        )
        
        response.raise_for_status()
        
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    try:
                        data = json.loads(line[6:])
                        if 'content' in data:
                            print(data['content'], end='', flush=True)
                        elif 'error' in data:
                            print(f"\n❌ Error: {data['error']}")
                        elif data.get('done'):
                            print(f"\n\n✅ Stream completed (humanized: {data.get('humanized', False)})")
                    except json.JSONDecodeError:
                        pass
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")

def test_non_streaming(message: str, humanize: bool):
    """Test the non-streaming endpoint"""
    print(f"\n{'='*60}")
    print(f"NON-STREAMING TEST (humanize={humanize})")
    print(f"{'='*60}")
    print(f"Message: {message}")
    print(f"\nResponse:\n")
    
    try:
        response = requests.post(
            f"{BASE_URL}/chat",
            json={
                "message": message,
                "humanize": humanize,
                "persona": "You are a friendly companion in a role-play chat"
            },
            timeout=30
        )
        
        response.raise_for_status()
        data = response.json()
        
        print(data['response'])
        print(f"\n✅ Completed (humanized: {data['humanized']})")
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")

def check_server():
    """Check if server is running"""
    try:
        response = requests.get(f"{BASE_URL}/", timeout=5)
        response.raise_for_status()
        print("✅ Server is online")
        print(f"Response: {response.json()}")
        return True
    except requests.exceptions.RequestException:
        print("❌ Server is not running!")
        print(f"Please start the server first: python main.py")
        return False

def main():
    print("\n" + "="*60)
    print("HUMANIZER CHAT API - TEST CLIENT")
    print("="*60)
    
    # Check server status
    if not check_server():
        sys.exit(1)
    
    # Test message
    test_message = "Hello! How are you doing today? Can you tell me about yourself?"
    
    # Run tests
    print("\n" + "🔍 Running comparison tests...\n")
    
    # Test 1: Non-humanized streaming
    test_streaming(test_message, humanize=False)
    
    # Test 2: Humanized streaming
    test_streaming(test_message, humanize=True)
    
    # Test 3: Non-streaming comparison (optional)
    print("\n" + "📝 Testing non-streaming endpoint...\n")
    test_non_streaming("What's your favorite hobby?", humanize=False)
    test_non_streaming("What's your favorite hobby?", humanize=True)
    
    print("\n" + "="*60)
    print("✅ All tests completed!")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrupted by user")
        sys.exit(0)
