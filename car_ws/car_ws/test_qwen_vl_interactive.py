#!/usr/bin/env python3
"""
交互式测试脚本：获取D435相机图像并调用Qwen VL进行物体检测
按回车键获取一帧图像并进行识别
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import base64
import requests
import json
import time
import threading

class QwenVLInteractiveTester(Node):
    def __init__(self):
        super().__init__('qwen_vl_interactive_tester')
        
        self.bridge = CvBridge()
        
        self.rgb_image = None
        self.depth_image = None
        self.camera_info = None
        
        self.rgb_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.rgb_callback,
            10
        )
        
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/aligned_depth_to_color/image_raw',
            self.depth_callback,
            10
        )
        
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/color/camera_info',
            self.camera_info_callback,
            10
        )
        
        self.server_url = "http://localhost:8001/detect"
        
        self.get_logger().info("Qwen VL Interactive Tester initialized")
        self.get_logger().info("Waiting for camera data...")
        
        self.wait_for_data()
    
    def rgb_callback(self, msg):
        try:
            self.rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"Failed to convert RGB image: {e}")
    
    def depth_callback(self, msg):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        except Exception as e:
            self.get_logger().error(f"Failed to convert depth image: {e}")
    
    def camera_info_callback(self, msg):
        self.camera_info = {
            'width': msg.width,
            'height': msg.height,
            'fx': msg.k[0],
            'fy': msg.k[4],
            'cx': msg.k[2],
            'cy': msg.k[5]
        }
    
    def wait_for_data(self):
        timeout = 10.0
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.rgb_image is not None and self.depth_image is not None:
                self.get_logger().info("Camera data received!")
                return True
        
        self.get_logger().warn("Timeout waiting for camera data")
        return False
    
    def image_to_base64(self, image):
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')
    
    def depth_to_base64(self, depth_image):
        return base64.b64encode(depth_image.tobytes()).decode('utf-8')
    
    def detect_objects(self, text_prompt="person . chair"):
        if self.rgb_image is None or self.depth_image is None:
            self.get_logger().error("No image data available")
            return None
        
        try:
            rgb_base64 = self.image_to_base64(self.rgb_image)
            depth_base64 = self.depth_to_base64(self.depth_image)
            
            request_data = {
                "image": rgb_base64,
                "depth_image": depth_base64,
                "depth_width": self.depth_image.shape[1],
                "depth_height": self.depth_image.shape[0],
                "text_prompt": text_prompt,
                "box_threshold": 0.4,
                "text_threshold": 0.3
            }
            
            self.get_logger().info(f"Sending request to detect: {text_prompt}")
            response = requests.post(self.server_url, json=request_data, timeout=30)
            
            if response.status_code == 200:
                return response.json()
            else:
                self.get_logger().error(f"Request failed with status code: {response.status_code}")
                return None
                
        except Exception as e:
            self.get_logger().error(f"Detection failed: {e}")
            return None
    
    def display_results(self, result):
        if result is None:
            self.get_logger().warn("No detection results")
            return
        
        self.get_logger().info(f"Success: {result.get('success')}")
        self.get_logger().info(f"Message: {result.get('message')}")
        
        detections = result.get('detections', [])
        self.get_logger().info(f"Number of detections: {len(detections)}")
        
        for i, detection in enumerate(detections):
            self.get_logger().info(f"\nDetection {i+1}:")
            self.get_logger().info(f"  Label: {detection.get('label')}")
            self.get_logger().info(f"  Confidence: {detection.get('confidence')}")
            self.get_logger().info(f"  Bbox: {detection.get('bbox')}")
            self.get_logger().info(f"  Depth distance (m): {detection.get('depth_distance_m')}")
            self.get_logger().info(f"  Distance (m): {detection.get('distance_m')}")
            self.get_logger().info(f"  Angle (deg): {detection.get('angle_deg')}")
            self.get_logger().info(f"  Forward (m): {detection.get('forward_m')}")
            self.get_logger().info(f"  Left (m): {detection.get('left_m')}")
            
            if "depth_stats" in detection:
                depth_stats = detection["depth_stats"]
                self.get_logger().info(f"  Depth stats:")
                self.get_logger().info(f"    Min depth (m): {depth_stats.get('min_depth_m')}")
                self.get_logger().info(f"    Max depth (m): {depth_stats.get('max_depth_m')}")
                self.get_logger().info(f"    Mean depth (m): {depth_stats.get('mean_depth_m')}")
            
            if "position_3d" in detection:
                pos_3d = detection["position_3d"]
                self.get_logger().info(f"  3D position: x={pos_3d.get('x')}, y={pos_3d.get('y')}, z={pos_3d.get('z')}")
            
            if "robot_frame" in detection:
                robot_frame = detection["robot_frame"]
                self.get_logger().info(f"  Robot frame: x={robot_frame.get('x')}, y={robot_frame.get('y')}, distance={robot_frame.get('distance')}, angle={robot_frame.get('angle_deg')}")
    
    def save_images(self, prefix="test"):
        if self.rgb_image is not None:
            rgb_path = f"/home/fjj/car_ws/captured_images/{prefix}_rgb.jpg"
            cv2.imwrite(rgb_path, self.rgb_image)
            self.get_logger().info(f"RGB image saved to: {rgb_path}")
        
        if self.depth_image is not None:
            depth_path = f"/home/fjj/car_ws/captured_images/{prefix}_depth.png"
            cv2.imwrite(depth_path, self.depth_image)
            self.get_logger().info(f"Depth image saved to: {depth_path}")

def main():
    rclpy.init()
    
    tester = QwenVLInteractiveTester()
    
    print("\n" + "="*50)
    print("Qwen VL Interactive Tester")
    print("="*50)
    print("Press ENTER to capture and detect objects")
    print("Type 'quit' to exit")
    print("Type 'person' to detect only persons")
    print("Type 'chair' to detect only chairs")
    print("="*50 + "\n")
    
    try:
        while rclpy.ok():
            rclpy.spin_once(tester, timeout_sec=0.1)
            
            user_input = input("Press ENTER to detect (or type command): ").strip().lower()
            
            if user_input == 'quit':
                print("Exiting...")
                break
            elif user_input == 'person':
                text_prompt = "person"
            elif user_input == 'chair':
                text_prompt = "chair"
            elif user_input == '':
                text_prompt = "person . chair"
            else:
                text_prompt = user_input
            
            print(f"\nDetecting: {text_prompt}")
            result = tester.detect_objects(text_prompt)
            
            if result:
                tester.display_results(result)
                tester.save_images(f"test_{int(time.time())}")
            else:
                print("Detection failed!")
            
            print("\n" + "="*50 + "\n")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        tester.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()