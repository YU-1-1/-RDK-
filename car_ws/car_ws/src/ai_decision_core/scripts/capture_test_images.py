#!/usr/bin/env python3
"""
Capture RGB and Depth images from ROS topics for testing
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
import cv2
import os

OUTPUT_DIR = "/home/mox22/nav2_ws/src/ai_decision_core/scripts/models"

def main():
    rclpy.init()
    node = rclpy.create_node('image_capture')
    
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
    print("[INFO] Make sure Gazebo simulation is running!")
    
    for i in range(20):
        rclpy.spin_once(node, timeout_sec=1.0)
        if rgb_msg and depth_msg:
            break
        print(f"  Waiting... ({i+1}/20)")
    
    if not rgb_msg:
        print("[ERROR] No RGB image received!")
        node.destroy_node()
        rclpy.shutdown()
        return
    
    if not depth_msg:
        print("[ERROR] No depth image received!")
        node.destroy_node()
        rclpy.shutdown()
        return
    
    print(f"\n[INFO] RGB: {rgb_msg.width}x{rgb_msg.height}, encoding: {rgb_msg.encoding}")
    print(f"[INFO] Depth: {depth_msg.width}x{depth_msg.height}, encoding: {depth_msg.encoding}")
    
    # Convert RGB
    if rgb_msg.encoding == 'rgb8':
        rgb_image = np.frombuffer(bytes(rgb_msg.data), dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    elif rgb_msg.encoding == 'bgr8':
        rgb_image = np.frombuffer(bytes(rgb_msg.data), dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
    else:
        print(f"[WARN] Unknown RGB encoding: {rgb_msg.encoding}")
        rgb_image = np.frombuffer(bytes(rgb_msg.data), dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
    
    # Convert Depth
    if depth_msg.encoding == '32FC1':
        depth_image = np.frombuffer(bytes(depth_msg.data), dtype=np.float32).reshape(depth_msg.height, depth_msg.width)
        print(f"[INFO] Depth is 32FC1 (float32, meters)")
    elif depth_msg.encoding == '16UC1':
        depth_image = np.frombuffer(bytes(depth_msg.data), dtype=np.uint16).reshape(depth_msg.height, depth_msg.width)
        print(f"[INFO] Depth is 16UC1 (uint16, millimeters)")
    else:
        print(f"[WARN] Unknown depth encoding: {depth_msg.encoding}")
        depth_image = np.frombuffer(bytes(depth_msg.data), dtype=np.uint16).reshape(depth_msg.height, depth_msg.width)
    
    # Print depth statistics
    valid_depths = depth_image[np.isfinite(depth_image) & (depth_image > 0.1) & (depth_image < 20)]
    if len(valid_depths) > 0:
        print(f"[INFO] Depth range: {np.min(valid_depths):.2f}m - {np.max(valid_depths):.2f}m")
        print(f"[INFO] Depth median: {np.median(valid_depths):.2f}m")
    
    # Save images
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    rgb_path = os.path.join(OUTPUT_DIR, "test_rgb.jpg")
    depth_raw_path = os.path.join(OUTPUT_DIR, "test_depth_raw.bin")
    depth_vis_path = os.path.join(OUTPUT_DIR, "test_depth_vis.png")
    
    # Save RGB
    cv2.imwrite(rgb_path, rgb_image)
    print(f"\n[INFO] Saved RGB: {rgb_path}")
    
    # Save depth as raw binary (for accurate testing)
    depth_image.tofile(depth_raw_path)
    print(f"[INFO] Saved depth raw: {depth_raw_path}")
    
    # Save depth visualization
    if depth_msg.encoding == '32FC1':
        # Normalize for visualization
        depth_vis = (depth_image * 1000).astype(np.uint16)  # Convert to mm for visualization
        cv2.imwrite(depth_vis_path, depth_vis)
    else:
        cv2.imwrite(depth_vis_path, depth_image)
    print(f"[INFO] Saved depth vis: {depth_vis_path}")
    
    # Save metadata
    meta_path = os.path.join(OUTPUT_DIR, "test_meta.txt")
    with open(meta_path, 'w') as f:
        f.write(f"rgb_width={rgb_msg.width}\n")
        f.write(f"rgb_height={rgb_msg.height}\n")
        f.write(f"rgb_encoding={rgb_msg.encoding}\n")
        f.write(f"depth_width={depth_msg.width}\n")
        f.write(f"depth_height={depth_msg.height}\n")
        f.write(f"depth_encoding={depth_msg.encoding}\n")
        f.write(f"depth_dtype={'float32' if depth_msg.encoding == '32FC1' else 'uint16'}\n")
    print(f"[INFO] Saved metadata: {meta_path}")
    
    print("\n[DONE] Images captured successfully!")
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
