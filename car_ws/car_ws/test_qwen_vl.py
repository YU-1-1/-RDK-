#!/usr/bin/env python3
"""
Test script for Qwen VL Server
"""

import os
import sys
import json
import base64
import requests
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

def image_to_base64(image_path):
    """Convert image to base64 string"""
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    return base64.b64encode(image_bytes).decode("utf-8")

def depth_to_base64(depth_path, width, height):
    """Convert depth image to base64 string"""
    depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_image is None:
        raise ValueError(f"Could not load depth image: {depth_path}")
    
    depth_bytes = depth_image.tobytes()
    return base64.b64encode(depth_bytes).decode("utf-8")

def load_camera_info(camera_info_path):
    """Load camera info from file"""
    info = {}
    with open(camera_info_path, "r") as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                key, value = line.split(":", 1)
                info[key.strip()] = value.strip()
    return info

def test_detection():
    """Test detection with sample images"""
    base_path = "/home/fjj/car_ws/captured_images"
    
    rgb_path = os.path.join(base_path, "rgb_20260504_122803.jpg")
    depth_path = os.path.join(base_path, "depth_20260504_122803.png")
    camera_info_path = os.path.join(base_path, "camera_info_20260504_122803.txt")
    
    if not os.path.exists(rgb_path):
        print(f"[ERROR] RGB image not found: {rgb_path}")
        return False
    
    if not os.path.exists(depth_path):
        print(f"[ERROR] Depth image not found: {depth_path}")
        return False
    
    if not os.path.exists(camera_info_path):
        print(f"[ERROR] Camera info not found: {camera_info_path}")
        return False
    
    camera_info = load_camera_info(camera_info_path)
    width = int(camera_info.get("Width", 640))
    height = int(camera_info.get("Height", 480))
    
    print(f"[INFO] Image size: {width}x{height}")
    
    rgb_base64 = image_to_base64(rgb_path)
    
    depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_image is None:
        print(f"[ERROR] Could not load depth image")
        return False
    
    depth_base64 = base64.b64encode(depth_image.tobytes()).decode("utf-8")
    
    server_url = "http://localhost:8001/detect"
    
    request_data = {
        "image": rgb_base64,
        "depth_image": depth_base64,
        "depth_width": width,
        "depth_height": height,
        "text_prompt": "person . chair",
        "box_threshold": 0.4,
        "text_threshold": 0.3
    }
    
    print(f"[INFO] Sending request to {server_url}")
    print(f"[INFO] Text prompt: {request_data['text_prompt']}")
    
    try:
        response = requests.post(server_url, json=request_data, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print(f"[INFO] Success: {result.get('success')}")
            print(f"[INFO] Message: {result.get('message')}")
            print(f"[INFO] Image size: {result.get('image_size')}")
            print(f"[INFO] Depth size: {result.get('depth_size')}")
            
            detections = result.get("detections", [])
            print(f"[INFO] Number of detections: {len(detections)}")
            
            for i, detection in enumerate(detections):
                print(f"\n[INFO] Detection {i+1}:")
                print(f"  Label: {detection.get('label')}")
                print(f"  Confidence: {detection.get('confidence')}")
                print(f"  Bbox: {detection.get('bbox')}")
                print(f"  Bbox normalized: {detection.get('bbox_normalized')}")
                print(f"  Mask center: {detection.get('mask_center')}")
                print(f"  Depth distance (m): {detection.get('depth_distance_m')}")
                print(f"  Distance (m): {detection.get('distance_m')}")
                print(f"  Angle (deg): {detection.get('angle_deg')}")
                print(f"  Forward (m): {detection.get('forward_m')}")
                print(f"  Left (m): {detection.get('left_m')}")
                
                if "depth_stats" in detection:
                    depth_stats = detection["depth_stats"]
                    print(f"  Depth stats:")
                    print(f"    Min depth (m): {depth_stats.get('min_depth_m')}")
                    print(f"    Max depth (m): {depth_stats.get('max_depth_m')}")
                    print(f"    Mean depth (m): {depth_stats.get('mean_depth_m')}")
                    print(f"    Median depth (m): {depth_stats.get('median_depth_m')}")
                    print(f"    Valid pixels: {depth_stats.get('valid_pixels')}")
                
                if "position_3d" in detection:
                    pos_3d = detection["position_3d"]
                    print(f"  3D position: x={pos_3d.get('x')}, y={pos_3d.get('y')}, z={pos_3d.get('z')}")
                
                if "robot_frame" in detection:
                    robot_frame = detection["robot_frame"]
                    print(f"  Robot frame: x={robot_frame.get('x')}, y={robot_frame.get('y')}, distance={robot_frame.get('distance')}, angle={robot_frame.get('angle_deg')}")
            
            return True
        else:
            print(f"[ERROR] Request failed with status code: {response.status_code}")
            print(f"[ERROR] Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print(f"[ERROR] Could not connect to server at {server_url}")
        print("[INFO] Please make sure the server is running")
        return False
    except Exception as e:
        print(f"[ERROR] Request failed: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("Testing Qwen VL Server")
    print("=" * 50)
    
    success = test_detection()
    
    if success:
        print("\n[INFO] Test completed successfully!")
    else:
        print("\n[ERROR] Test failed!")
    
    sys.exit(0 if success else 1)