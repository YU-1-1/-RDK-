#!/usr/bin/env python3
"""
Test detection with captured RGB and Depth images
"""

import requests
import base64
import numpy as np
import cv2
import os

MODELS_DIR = "/home/mox22/nav2_ws/src/ai_decision_core/scripts/models"
SERVER_URL = "http://localhost:8001"

def main():
    # Load metadata
    meta = {}
    meta_path = os.path.join(MODELS_DIR, "test_meta.txt")
    with open(meta_path, 'r') as f:
        for line in f:
            if '=' in line:
                key, value = line.strip().split('=')
                meta[key] = value
    
    print("=" * 50)
    print("Testing with captured images")
    print("=" * 50)
    print(f"RGB: {meta['rgb_width']}x{meta['rgb_height']}, {meta['rgb_encoding']}")
    print(f"Depth: {meta['depth_width']}x{meta['depth_height']}, {meta['depth_encoding']}")
    
    # Load RGB image
    rgb_path = os.path.join(MODELS_DIR, "test_rgb.jpg")
    with open(rgb_path, 'rb') as f:
        rgb_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    # Load raw depth data
    depth_width = int(meta['depth_width'])
    depth_height = int(meta['depth_height'])
    depth_raw_path = os.path.join(MODELS_DIR, "test_depth_raw.bin")
    
    if meta['depth_encoding'] == '32FC1':
        depth_image = np.fromfile(depth_raw_path, dtype=np.float32).reshape(depth_height, depth_width)
    else:
        depth_image = np.fromfile(depth_raw_path, dtype=np.uint16).reshape(depth_height, depth_width)
    
    print(f"\n[INFO] Depth image shape: {depth_image.shape}, dtype: {depth_image.dtype}")
    
    # Filter valid depths
    if meta['depth_encoding'] == '32FC1':
        valid = np.isfinite(depth_image) & (depth_image > 0.1) & (depth_image < 20)
    else:
        valid = (depth_image > 100) & (depth_image < 20000)
    
    valid_depths = depth_image[valid]
    if len(valid_depths) > 0:
        print(f"[INFO] Depth range: {np.min(valid_depths):.2f}m - {np.max(valid_depths):.2f}m")
        print(f"[INFO] Depth median: {np.median(valid_depths):.2f}m")
    
    # Encode depth as raw bytes base64
    depth_bytes = depth_image.tobytes()
    depth_base64 = base64.b64encode(depth_bytes).decode('utf-8')
    
    # Send request
    payload = {
        "image": rgb_base64,
        "text_prompt": "table . chair . door . desk",
        "box_threshold": 0.3,
        "text_threshold": 0.25,
        "depth_image": depth_base64,
        "depth_width": depth_width,
        "depth_height": depth_height
    }
    
    print("\n[INFO] Sending request to detection server...")
    
    try:
        response = requests.post(f"{SERVER_URL}/detect", json=payload, timeout=120)
        
        print(f"Status Code: {response.status_code}")
        result = response.json()
        
        if result.get("success"):
            print(f"\n[SUCCESS] {result.get('message')}")
            
            for i, det in enumerate(result.get("detections", [])):
                print(f"\n{'='*40}")
                print(f"Detection {i+1}:")
                print(f"  Label: {det.get('label')}")
                print(f"  Confidence: {det.get('confidence'):.2%}")
                print(f"  BBox: {det.get('bbox')}")
                
                if det.get('depth_stats'):
                    ds = det['depth_stats']
                    print(f"  Depth Stats:")
                    print(f"    Min: {ds['min_depth_m']:.2f}m")
                    print(f"    Max: {ds['max_depth_m']:.2f}m")
                    print(f"    Median: {ds['median_depth_m']:.2f}m")
                    print(f"    Valid Pixels: {ds['valid_pixels']}")
                    print(f"    Unit Detected: {ds.get('depth_unit_detected', 'unknown')}")
                
                if det.get('distance_m') is not None:
                    print(f"  Final Distance: {det['distance_m']} m")
                
                if det.get('angle_deg') is not None:
                    print(f"  Angle: {det['angle_deg']} deg")
                
                if det.get('robot_frame'):
                    rf = det['robot_frame']
                    print(f"  Robot Frame: x={rf['x']:.2f}, y={rf['y']:.2f}, z={rf['z']:.2f}")
        else:
            print(f"[ERROR] {result.get('error')}")
    
    except Exception as e:
        print(f"[ERROR] Request failed: {e}")

if __name__ == "__main__":
    main()
