#!/usr/bin/env python3
"""
Test script for Grounding DINO + SAM Detection Server
"""

import requests
import base64
import sys
import os

TEST_IMAGE_PATH = "/home/mox22/nav2_ws/src/ai_decision_core/scripts/models/111.jpg"
SERVER_URL = "http://localhost:8001"

def test_health():
    """Test the health endpoint"""
    print("\n=== Testing Health Endpoint ===")
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=5)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"[ERROR] Health check failed: {e}")
        return False

def test_detection(image_path, text_prompt="table . chair"):
    """Test the detection endpoint"""
    print(f"\n=== Testing Detection Endpoint ===")
    print(f"Prompt: {text_prompt}")
    
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return False
    
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    print(f"Using image: {image_path}")
    
    payload = {
        "image": image_data,
        "text_prompt": text_prompt,
        "box_threshold": 0.3,
        "text_threshold": 0.25
    }
    
    try:
        print("[INFO] Sending detection request...")
        response = requests.post(
            f"{SERVER_URL}/detect",
            json=payload,
            timeout=60
        )
        
        print(f"Status Code: {response.status_code}")
        result = response.json()
        
        if result.get("success"):
            print(f"[SUCCESS] {result.get('message')}")
            detections = result.get("detections", [])
            print(f"Number of detections: {len(detections)}")
            
            for i, det in enumerate(detections):
                print(f"\n  Detection {i+1}:")
                print(f"    Label: {det.get('label')}")
                print(f"    Confidence: {det.get('confidence'):.2%}")
                print(f"    BBox: {det.get('bbox')}")
                if det.get('mask_center'):
                    print(f"    Mask Center: {det.get('mask_center')}")
            
            return True
        else:
            print(f"[ERROR] Detection failed: {result.get('error')}")
            return False
            
    except Exception as e:
        print(f"[ERROR] Detection request failed: {e}")
        return False

def main():
    print("=" * 50)
    print("Grounding DINO + SAM Server Test")
    print("=" * 50)
    
    if not test_health():
        print("\n[FAILED] Server is not healthy. Is it running?")
        print("Start the server with: python3 grounding_sam_server.py")
        sys.exit(1)
    
    print("\n[SUCCESS] Server is healthy!")
    
    image_path = sys.argv[1] if len(sys.argv) > 1 else TEST_IMAGE_PATH
    prompt = sys.argv[2] if len(sys.argv) > 2 else "table . chair . door"
    
    test_detection(image_path=image_path, text_prompt=prompt)
    
    print("\n" + "=" * 50)
    print("Test completed!")
    print("=" * 50)

if __name__ == "__main__":
    main()
