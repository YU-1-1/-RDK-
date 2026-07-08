import rclpy
from rclpy.node import Node
from ai_decision_msgs.msg import YoloDetections, YoloDetection # Reusing existing msg types for simplicity or I can create new ones
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
from std_msgs.msg import String
import json

# Import GroundingSAM from the copied navchat project
import sys
import os
sys.path.append('/home/mox22/nav2_ws/src/navchat-main')
from orion.perception.detector.groundingSAM import GroundingSAM
from orion.abstract.interfaces import TextQuery

class GroundingSAMNode(Node):
    def __init__(self):
        super().__init__('grounding_sam_node')
        self.bridge = CvBridge()
        
        # Initialize GroundingSAM
        self.get_logger().info('Initializing GroundingSAM (this may take a while)...')
        self.detector = GroundingSAM()
        self.get_logger().info('GroundingSAM initialized.')
        
        self.image_sub = self.create_subscription(
            Image, '/camera/color/image_raw', self.image_callback, 10)
        self.latest_image = None
        
        # Service or Action for detection
        # For now, let's use a simple topic-based trigger or a service
        # Using a service is better for request-response
        self.srv = self.create_service(String, '/ai_decision/detect_object', self.detect_callback)
        
    def image_callback(self, msg):
        self.latest_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        
    def detect_callback(self, request, response):
        # Request is a JSON string with text_prompt and target_object
        try:
            data = json.loads(request.data)
            text_prompt = data.get('text_prompt', '')
            target_object = data.get('target_object', '')
            
            if self.latest_image is None:
                response.data = json.dumps({'success': False, 'message': 'No image available'})
                return response
            
            self.get_logger().info(f'Detecting: {text_prompt} (target: {target_object})')
            
            # Convert BGR to RGB for GroundingSAM
            rgb_image = cv2.cvtColor(self.latest_image, cv2.COLOR_BGR2RGB)
            
            query = TextQuery(prompt=text_prompt, target=target_object)
            result = self.detector.predict(rgb_image, query)
            
            if not result.exists:
                response.data = json.dumps({'success': True, 'found': False, 'message': 'Object not found'})
                return response
            
            # Pack results
            detections = []
            for bbox, text, mask in zip(result.bboxes, result.texts, result.masks):
                # bbox is [x1, y1, x2, y2]
                detections.append({
                    'bbox': bbox.tolist(),
                    'label': text,
                    'confidence': 1.0 # GroundingSAM doesn't always provide raw scores in this wrapper
                })
            
            response.data = json.dumps({
                'success': True,
                'found': True,
                'detections': detections
            })
            
        except Exception as e:
            self.get_logger().error(f'Detection failed: {str(e)}')
            response.data = json.dumps({'success': False, 'message': str(e)})
            
        return response

def main(args=None):
    rclpy.init(args=args)
    node = GroundingSAMNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
