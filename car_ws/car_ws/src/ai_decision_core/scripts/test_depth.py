#!/usr/bin/env python3
"""
Test script for Grounding DINO + SAM Detection Server with Depth
"""

import requests
import base64
import sys
import os
import numpy as np
import cv2

TEST_IMAGE_PATH = "/home/mox22/nav2_ws/src/ai_decision_core/scripts/models/111.jpg"
SERVER_URL = "http://localhost:8001"

def test_detection_with_depth():
    """Test detection with simulated depth image"""
    print("\n=== Testing Detection with Depth ===")
    
    # Load test image
    with open(TEST_IMAGE_PATH, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    
    # Create a simulated depth image (32FC1 format, in meters)
    # Simulate a table at ~2 meters distance
    img_h, img_w = 480, 640
    depth_image = np.full((img_h, img_w), 2.5, dtype=np.float32)  # 2.5 meters everywhere
    
    # Encode depth as raw float32 bytes
    depth_bytes = depth_image.tobytes()
    depth_base64 = base64.b64encode(depth_bytes).decode("utf-8")
    
    payload = {
        "image": image_data,
        "text_prompt": "table . chair . door",
        "box_threshold": 0.3,
        "text_threshold": 0.25,
        "depth_image": depth_base64,
        "depth_width": img_w,
        "depth_height": img_h
    }
    
    print(f"[INFO] Sending request with depth image {img_w}x{img_h}...")
    
    response = requests.post(
        f"{SERVER_URL}/detect",
        json=payload,
        timeout=60
    )
    
    print(f"Status Code: {response.status_code}")
    result = response.json()
    
    if result.get("success"):
        print(f"[SUCCESS] {result.get('message')}")
        for i, det in enumerate(result.get("detections", [])):
            print(f"\n  Detection {i+1}:")
            print(f"    Label: {det.get('label')}")
            print(f"    Confidence: {det.get('confidence'):.2%}")
            print(f"    BBox: {det.get('bbox')}")
            if det.get('depth_stats'):
                print(f"    Depth Stats: {det['depth_stats']}")
            if det.get('distance_m'):
                print(f"    Distance: {det['distance_m']} m")
            if det.get('depth_distance_m'):
                print(f"    Depth Distance: {det['depth_distance_m']} m")
    else:
        print(f"[ERROR] {result.get('error')}")

def test_with_ros_depth():
    """Test with real ROS depth image"""
    print("\n=== Testing with Real ROS Depth ===")
    
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image
        
        rclpy.init()
        node = rclpy.create_node('depth_test')
        
        rgb_msg = None
        depth_msg = None
        
        def rgb_callback(m):
            nonlocal rgb_msg
            rgb_msg = m
        
        def depth_callback(m):
            nonlocal depth_msg
            depth_msg = m
        
        rgb_sub = node.create_subscription(Image, '/camera/image_raw', rgb_callback, 10)
        depth_sub = node.create_subscription(Image, '/camera/depth/image_raw', depth_callback, 10)
        
        print("[INFO] Waiting for camera messages...")
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=1.0)
            if rgb_msg and depth_msg:
                break
        
        if not rgb_msg or not depth_msg:
            print("[WARN] No camera messages received")
            node.destroy_node()
            rclpy.shutdown()
            return
        
        print(f"[INFO] RGB: {rgb_msg.width}x{rgb_msg.height}, encoding: {rgb_msg.encoding}")
        print(f"[INFO] Depth: {depth_msg.width}x{depth_msg.height}, encoding: {depth_msg.encoding}")
        
        # Encode RGB
        rgb_data = base64.b64encode(bytes(rgb_msg.data)).decode("utf-8")
        
        # Encode depth as raw bytes
        depth_data = base64.b64encode(bytes(depth_msg.data)).decode("utf-8")
        
        payload = {
            "image": rgb_data,
            "text_prompt": "table . chair . door",
            "box_threshold": 0.3,
            "text_threshold": 0.25,
            "depth_image": depth_data,
            "depth_width": depth_msg.width,
            "depth_height": depth_msg.height
        }
        
        print("[INFO] Sending request to detection server...")
        response = requests.post(f"{SERVER_URL}/detect", json=payload, timeout=60)
        
        result = response.json()
        if result.get("success"):
            print(f"[SUCCESS] {result.get('message')}")
            for i, det in enumerate(result.get("detections", [])):
                print(f"\n  Detection {i+1}:")
                print(f"    Label: {det.get('label')}")
                print(f"    Confidence: {det.get('confidence'):.2%}")
                if det.get('depth_stats'):
                    ds = det['depth_stats']
                    print(f"    Depth: min={ds['min_depth_m']:.2f}m, max={ds['max_depth_m']:.2f}m, median={ds['median_depth_m']:.2f}m")
                    print(f"    Depth Unit Detected: {ds.get('depth_unit_detected', 'unknown')}")
                if det.get('distance_m'):
                    print(f"    Final Distance: {det['distance_m']} m")
        else:
            print(f"[ERROR] {result.get('error')}")
        
        node.destroy_node()
        rclpy.shutdown()
        
    except ImportError:
        print("[WARN] rclpy not available, skipping ROS test")

def main():
    print("=" * 50)
    print("Grounding DINO + SAM Depth Test")
    print("=" * 50)
    
    # Test health
    response = requests.get(f"{SERVER_URL}/health", timeout=5)
    if response.status_code != 200:
        print("[ERROR] Server not healthy")
        return
    
    print("[SUCCESS] Server is healthy")
    
    # Test with simulated depth
    test_detection_with_depth()
    
    # Test with real ROS depth
    test_with_ros_depth()
    
    print("\n" + "=" * 50)
    print("Test completed!")
    print("=" * 50)

if __name__ == "__main__":
    main()
