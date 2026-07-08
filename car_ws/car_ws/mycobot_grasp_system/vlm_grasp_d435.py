#!/usr/bin/env python3
"""
VLM视觉抓取程序 - D435深度相机版本
功能：
1. 使用Qwen VL视觉语言模型检测目标物体
2. 获取精确的边界框用于定位
3. 计算物体相对于相机的3D位置
4. 执行一次抓取动作

================================================================================
使用说明：
================================================================================

1. 启动程序后，输入要抓取的物体名称（英文）
2. 程序会使用VLM检测物体并显示边界框
3. 检测到物体后，按 's' 键开始抓取
4. 抓取完成后程序自动退出

================================================================================
"""

import cv2
import numpy as np
import time
import argparse
import sys
import os
import threading
import base64
import io
import re
from PIL import Image

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.d435_camera import D435Camera
from control.robot_arm import RobotArmController
from control.gripper import GripperController
from utils.logger import GraspLogger

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as ROSImage
    from std_msgs.msg import String
    from cv_bridge import CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    HAS_ROS = True
except ImportError:
    HAS_ROS = False
    print("Warning: ROS2 not available, image publishing disabled")


class VLMDetector:
    def __init__(self, target_object: str, logger: GraspLogger = None):
        self.target_object = target_object
        self.logger = logger or GraspLogger()
        
        from openai import OpenAI
        self.client = OpenAI(
            api_key='sk-46278726b1ec4c56bab7deaa0ce716a6',
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.logger.info("Qwen VL client initialized")
        
        self.detection_history = []
        self.history_size = 3
        self.detection_threshold = 2

    def detect(self, image: np.ndarray, draw: bool = True) -> list:
        detected_objects = []
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        buffered = io.BytesIO()
        pil_image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        h, w = image.shape[:2]
        
        prompt = f"""Detect objects matching: {self.target_object}

Rules:
- Bounding box MUST tightly fit the object edges, no background included
- Normalized coordinates 0-1000
- Each object labeled once only
- Skip occluded/tiny/blurry objects

Output format (one per line):
label: [x1,y1,x2,y2], angle: N

angle = long axis angle relative to horizontal, 0-180 degrees. 0=horizontal, 90=vertical. For round/square objects use 0.

If nothing found, reply "未检测到"."""

        try:
            response = self.client.chat.completions.create(
                model="qwen3.6-plus",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}"
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                max_tokens=1024,
            )
            
            response_text = response.choices[0].message.content
            self.logger.info(f"VLM response: {response_text}")
            
            parsed_detections = self._parse_bounding_boxes(response_text, w, h)
            
            if not parsed_detections:
                self.logger.warning("No bounding boxes parsed from response")
                self.detection_history.append(False)
                if len(self.detection_history) > self.history_size:
                    self.detection_history.pop(0)
                return []
            
            self.detection_history.append(True)
            if len(self.detection_history) > self.history_size:
                self.detection_history.pop(0)
            
            for detection in parsed_detections:
                x1, y1, box_width, box_height = detection['bbox']
                center_x = x1 + box_width / 2
                center_y = y1 + box_height / 2
                
                detected_objects.append({
                    'center': np.array([center_x, center_y]),
                    'bbox': [x1, y1, x1 + box_width, y1 + box_height],
                    'area': box_width * box_height,
                    'label': detection['label'],
                    'angle': detection['angle'],
                })
            
            return detected_objects
            
        except Exception as e:
            self.logger.error(f"VLM detection failed: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _parse_bounding_boxes(self, response_text: str, image_width: int, image_height: int) -> list:
        detections = []
        
        box_pattern = r'\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]'
        angle_pattern = r'angle[:\s]*(\d+(?:\.\d+)?)'
        
        lines = response_text.strip().split('\n')
        
        for line in lines:
            matches = re.findall(box_pattern, line)
            
            if matches:
                label_match = re.search(r'^([^:：\[]+)', line)
                label = label_match.group(1).strip() if label_match else self.target_object
                
                if label.startswith('"') or label.startswith("'"):
                    label = label[1:]
                if label.endswith('"') or label.endswith("'"):
                    label = label[:-1]
                
                angle_match = re.search(angle_pattern, line, re.IGNORECASE)
                angle = float(angle_match.group(1)) if angle_match else 0.0
                
                self.logger.info(f"解析到角度: {angle}°")
                
                for match in matches:
                    coords = [float(x) for x in match]
                    
                    self.logger.info(f"原始坐标: {coords}, 图像尺寸: {image_width}x{image_height}")
                    
                    if all(0 <= c <= 1000 for c in coords):
                        self.logger.info("检测到0-1000范围坐标，转换中...")
                        x1 = int(coords[0] / 1000 * image_width)
                        y1 = int(coords[1] / 1000 * image_height)
                        x2 = int(coords[2] / 1000 * image_width)
                        y2 = int(coords[3] / 1000 * image_height)
                    elif all(0 <= c <= 1 for c in coords):
                        self.logger.info("检测到0-1范围坐标，转换中...")
                        x1 = int(coords[0] * image_width)
                        y1 = int(coords[1] * image_height)
                        x2 = int(coords[2] * image_width)
                        y2 = int(coords[3] * image_height)
                    else:
                        self.logger.info("检测到原始像素坐标，直接使用")
                        x1 = int(coords[0])
                        y1 = int(coords[1])
                        x2 = int(coords[2])
                        y2 = int(coords[3])
                    
                    self.logger.info(f"转换后像素坐标: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                    
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(image_width - 1, x2)
                    y2 = min(image_height - 1, y2)
                    
                    box_width = x2 - x1
                    box_height = y2 - y1
                    
                    if box_width <= 0 or box_height <= 0:
                        self.logger.warning(f"边界框尺寸无效: {box_width}x{box_height}")
                        continue
                    
                    if box_width * box_height < image_width * image_height * 0.005:
                        self.logger.warning(f"边界框太小: {box_width}x{box_height}")
                        continue
                    
                    self.logger.info(f"最终边界框: [{x1}, {y1}, {box_width}, {box_height}], 角度: {angle}°")
                    
                    detections.append({
                        "label": label,
                        "bbox": [x1, y1, box_width, box_height],
                        "angle": angle,
                    })
        
        return detections


class VLMGraspD435:
    def __init__(self,
                 target_object: str,
                 port: str = "/dev/ttyACM_mycobot",
                 baudrate: int = 115200,
                 x_direction: int = 1,
                 y_direction: int = 1,
                 enable_ros: bool = True,
                 detect_interval: float = 3.0):

        self.target_object = target_object
        self.x_direction = x_direction
        self.y_direction = y_direction
        self.detect_interval = detect_interval

        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager("/home/fjj/car_ws/mycobot_grasp_system/config")

        self.ros_node = None
        self.image_pub = None
        self.status_pub = None
        self.bridge = None
        self.ros_thread = None
        self.enable_ros = enable_ros and HAS_ROS

        if self.enable_ros:
            try:
                rclpy.init(args=None)
                self.ros_node = Node('vlm_grasp')
                self.bridge = CvBridge()

                qos = QoSProfile(depth=1)
                qos.reliability = ReliabilityPolicy.BEST_EFFORT

                self.image_pub = self.ros_node.create_publisher(ROSImage, '/arm_camera/image_raw', qos)
                self.status_pub = self.ros_node.create_publisher(String, '/arm_status', 10)

                self.ros_thread = threading.Thread(target=self._ros_spin, daemon=True)
                self.ros_thread.start()
                self.logger.info("ROS2 node initialized for image publishing")
            except Exception as e:
                self.logger.warning(f"ROS2 initialization failed: {e}")
                self.enable_ros = False
        
        if not self.config_manager.is_calibrated():
            self.logger.error("系统未标定!")
            self.logger.error("请先完成手眼标定:")
            self.logger.error("  python3 run_d435_calibration.py")
            sys.exit(1)
        
        self.logger.info("初始化D435相机...")
        try:
            self.camera = D435Camera(
                logger=self.logger,
                width=640,
                height=480,
                fps=30,
                serial_number='152222070872'
            )
            self.logger.info("D435相机初始化成功")
        except Exception as e:
            self.logger.error(f"D435相机初始化失败: {e}")
            sys.exit(1)
        
        self.detector = VLMDetector(
            target_object=target_object,
            logger=self.logger
        )
        
        self.logger.info("连接机械臂...")
        self.robot_arm = RobotArmController(port, baudrate, self.logger)
        result = self.robot_arm.connect()
        if result.status.value != "success":
            self.logger.error(f"机械臂连接失败: {result.message}")
            self.camera.stop()
            sys.exit(1)
        self.logger.info("机械臂连接成功")
        
        self.gripper = GripperController(self.robot_arm.mycobot, self.logger)
        self.logger.info("夹爪控制器已初始化")
        
        self.logger.info("初始化夹爪关闭...")
        self.gripper.close()
        time.sleep(1)
        
        self.home_coords = [190.0, 60, 260.0, -180.0, 0.00, -90.0]
        
        self.logger.info(f"移动到初始位置: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("初始位置命令已发送，等待到达...")
            time.sleep(3)
        else:
            self.logger.warning(f"移动失败: {result.message}")
        
        current = self.robot_arm.get_coords()
        if current:
            self.logger.info(f"当前位置: {current}")
        
        self.running = True
        self.grasp_in_progress = False

        self.gripper_install_angle = 45.0
        self.angle_direction = -1

        self.pump_x = 15
        self.pump_y = -55

        self.x_error_offset = -26.0
        self.y_error_offset = 70.0
        
        self.mm_per_pixel = 0.3
        self.gripper_angle_offset = 45.0

        self._frame_lock = threading.Lock()
        self._latest_frame = None

        self._det_lock = threading.Lock()
        self._det_result = {
            'detected': False,
            'offset': None,
            'angle': 0.0,
            'bbox': None,
            'label': '',
            'center': (0, 0),
            'timestamp': 0.0,
        }
        self._vlm_thread = None
        self._vlm_running = False

    def _ros_spin(self):
        if self.ros_node:
            rclpy.spin(self.ros_node)

    def publish_image(self, cv_image):
        if self.enable_ros and self.image_pub and self.bridge:
            try:
                ros_image = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
                ros_image.header.stamp = self.ros_node.get_clock().now().to_msg()
                ros_image.header.frame_id = 'arm_camera'
                self.image_pub.publish(ros_image)
            except Exception as e:
                pass

    def publish_status(self, status_text):
        if self.enable_ros and self.status_pub and self.ros_node:
            try:
                msg = String()
                msg.data = status_text
                self.status_pub.publish(msg)
            except Exception as e:
                pass

    def _start_vlm_thread(self):
        if self._vlm_thread and self._vlm_thread.is_alive():
            return
        self._vlm_running = True
        self._vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
        self._vlm_thread.start()
        self.logger.info(f"VLM后台检测线程已启动 (间隔: {self.detect_interval}s)")

    def _stop_vlm_thread(self):
        self._vlm_running = False
        if self._vlm_thread:
            self._vlm_thread.join(timeout=5)
            self._vlm_thread = None

    def _vlm_worker(self):
        self.logger.info("VLM工作线程启动")
        while self._vlm_running and self.running:
            try:
                if self.grasp_in_progress:
                    time.sleep(0.5)
                    continue

                with self._frame_lock:
                    if self._latest_frame is None:
                        time.sleep(0.5)
                        continue
                    frame = self._latest_frame.copy()

                objects = self.detector.detect(frame, draw=False)

                with self._det_lock:
                    if objects:
                        obj = objects[0]
                        bbox = obj['bbox']
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        center_x = int(obj['center'][0])
                        center_y = int(obj['center'][1])
                        obj_angle = obj.get('angle', 0.0)

                        h, w = frame.shape[:2]
                        cam_x_mm = (center_x - w / 2) * self.mm_per_pixel
                        cam_y_mm = (center_y - h / 2) * self.mm_per_pixel

                        x = cam_x_mm + self.pump_y - self.x_error_offset
                        y = cam_y_mm + self.pump_x - self.y_error_offset

                        if abs(x) <= 500 and abs(y) <= 500:
                            self._det_result = {
                                'detected': True,
                                'offset': [x, y],
                                'angle': obj_angle,
                                'bbox': [x1, y1, x2, y2],
                                'label': obj['label'],
                                'center': (center_x, center_y),
                                'timestamp': time.time(),
                            }
                            self.logger.info(f"VLM检测成功: bbox=[{x1},{y1},{x2},{y2}], angle={obj_angle}°, offset=({x:.1f},{y:.1f})")
                        else:
                            self._det_result['detected'] = False
                            self._det_result['timestamp'] = time.time()
                            self.logger.warning(f"VLM检测到物体但偏移异常: ({x:.1f},{y:.1f})")
                    else:
                        self._det_result['detected'] = False
                        self._det_result['timestamp'] = time.time()

            except Exception as e:
                self.logger.error(f"VLM工作线程异常: {e}")
                import traceback
                traceback.print_exc()

            time.sleep(self.detect_interval)

    def _get_cached_detection(self):
        with self._det_lock:
            return dict(self._det_result)

    def _draw_overlay(self, frame, det):
        display = frame.copy()
        h, w = display.shape[:2]

        if det['detected'] and det['bbox']:
            x1, y1, x2, y2 = det['bbox']
            cx, cy = det['center']
            angle = det['angle']
            offset = det['offset']

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(display, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(display, det['label'], (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            arrow_len = 40
            angle_rad = np.radians(angle)
            arrow_x = int(cx + arrow_len * np.cos(angle_rad))
            arrow_y = int(cy + arrow_len * np.sin(angle_rad))
            cv2.arrowedLine(display, (cx, cy), (arrow_x, arrow_y), (255, 0, 0), 2, tipLength=0.3)

            perp_rad = angle_rad + np.pi / 2
            perp_x = int(cx + arrow_len * np.cos(perp_rad))
            perp_y = int(cy + arrow_len * np.sin(perp_rad))
            cv2.arrowedLine(display, (cx, cy), (perp_x, perp_y), (0, 255, 255), 2, tipLength=0.3)

            grasp_rz = self.home_coords[5] + angle + self.gripper_angle_offset
            info_texts = [
                f"TARGET: {self.target_object}",
                f"BBox: [{x1}, {y1}, {x2}, {y2}]",
                f"Center: ({cx}, {cy})",
                f"Angle: {angle:.1f} deg",
                f"Offset: X={offset[0]:.1f} Y={offset[1]:.1f} mm",
                f"Grasp RZ: {grasp_rz:.1f} (offset={self.gripper_angle_offset})",
                f"Press 's' to grasp"
            ]
            for i, text in enumerate(info_texts):
                color = (0, 255, 0) if i == 0 else (255, 255, 0)
                cv2.putText(display, text, (10, 30 + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            cv2.putText(display, f"NO {self.target_object} DETECTED",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(display, "Searching...", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return display

    def cleanup(self):
        self.logger.info("\n清理资源...")
        self._stop_vlm_thread()
        if hasattr(self, 'camera'):
            self.camera.stop()
        if hasattr(self, 'robot_arm'):
            self.logger.info("打开夹爪...")
            if hasattr(self, 'gripper'):
                self.gripper.open()
                time.sleep(0.5)
            self.logger.info("回到初始位置...")
            self.robot_arm.send_coords(self.home_coords, 30, mode=1)
            time.sleep(2)
            self.robot_arm.disconnect()
        if self.enable_ros and self.ros_node:
            self.ros_node.destroy_node()
            rclpy.shutdown()
        cv2.destroyAllWindows()
    
    def approach_object(self, object_offset, obj_angle=0.0):
        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始靠近物体")
        self.logger.info("=" * 60)
        
        x, y = object_offset
        self.logger.info(f"物体偏移: X={x:.1f}, Y={y:.1f} mm")
        self.logger.info(f"物体角度: {obj_angle}°, 夹爪偏移: {self.gripper_angle_offset}°")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info(f"方向系数: X={self.x_direction}, Y={self.y_direction}")
        
        target_x = self.home_coords[0] + self.x_direction * (-y)
        target_y = self.home_coords[1] + self.y_direction * (-x)
        
        self.logger.info(f"计算目标位置: home_x={self.home_coords[0]}, home_y={self.home_coords[1]}")
        self.logger.info(f"目标位置计算: X={self.home_coords[0]} + {self.x_direction} * (-{y}) = {target_x}")
        self.logger.info(f"目标位置计算: Y={self.home_coords[1]} + {self.y_direction} * (-{x}) = {target_y}")
        
        if abs(target_x) > 300 or abs(target_y) > 300:
            self.logger.error(f"目标位置超出安全范围: X={target_x:.1f}, Y={target_y:.1f}")
            return False
        
        target_rx = self.home_coords[3]
        target_ry = self.home_coords[4]
        target_rz = self.home_coords[5] + obj_angle + self.gripper_angle_offset
        
        self.logger.info(f"抓取旋转: home_rz={self.home_coords[5]} + angle={obj_angle} + offset={self.gripper_angle_offset} = rz={target_rz}")
        
        self.logger.info(f"\n步骤1: 旋转末端 + 打开夹爪")
        
        current = self.robot_arm.get_coords()
        if current:
            rotate_pos = [current[0], current[1], current[2], current[3], current[4], target_rz]
            self.logger.info(f"  先旋转末端到: rz={target_rz}, 当前位置={current}")
            result = self.robot_arm.send_coords(rotate_pos, 30, mode=1)
            self.logger.info(f"  旋转结果: status={result.status.value}, message={result.message}")
            if result.status.value != "success":
                self.logger.warning(f"  旋转失败: {result.message}")
            time.sleep(2)
        
        result = self.gripper.open()
        self.logger.info(f"  夹爪打开结果: {result.status.value}, 消息: {result.message}")
        if result.status.value == "success":
            self.logger.info("  夹爪已打开")
        else:
            self.logger.warning(f"  打开夹爪失败: {result.message}")
        time.sleep(1)
        
        self.logger.info(f"\n步骤2: 移动到目标上方")
        target_high = [target_x, target_y, 235.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_high}")
        self.logger.info(f"  调用 send_coords 前...")
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        self.logger.info(f"  send_coords 返回: status={result.status.value}, message={result.message}")
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        self.logger.info(f"  等待3秒...")
        time.sleep(3)
        
        self.logger.info(f"\n步骤3: 下降到接近高度")
        target_mid = [target_x, target_y, 200.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_mid}")
        result = self.robot_arm.send_coords(target_mid, 25, mode=1)
        self.logger.info(f"  send_coords 返回: status={result.status.value}, message={result.message}")
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        self.logger.info(f"  等待2秒...")
        time.sleep(2)
        
        self.logger.info(f"\n步骤4: 下降到抓取高度")
        target_low = [target_x, target_y, 180.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_low}")
        result = self.robot_arm.send_coords(target_low, 25, mode=1)
        self.logger.info(f"  send_coords 返回: status={result.status.value}, message={result.message}")
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        self.logger.info(f"  等待2秒...")
        time.sleep(2)
        
        self.logger.info(f"\n步骤5: 关闭夹爪抓取")
        result = self.gripper.close()
        self.logger.info(f"  夹爪关闭结果: {result.status.value}, 消息: {result.message}")
        if result.status.value == "success":
            self.logger.info("  夹爪已关闭")
        else:
            self.logger.warning(f"  关闭夹爪失败: {result.message}")
        time.sleep(1.5)
        
        self.logger.info("\n✓ 抓取完成")
        return True
    
    def return_to_home(self):
        self.logger.info("\n" + "=" * 60)
        self.logger.info("回到初始位置")
        self.logger.info("=" * 60)
        
        self.logger.info("步骤1: 提升到安全高度")
        current = self.robot_arm.get_coords()
        if current:
            safe_pos = [current[0], current[1], 240.0, current[3], current[4], current[5]]
            self.robot_arm.send_coords(safe_pos, 30, mode=1)
            time.sleep(2)
        
        self.logger.info("步骤2: 回到初始位置")
        self.logger.info(f"  目标: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("✓ 回到初始位置命令已发送")
            time.sleep(3)
            

            
            return True
        else:
            self.logger.error(f"失败: {result.message}")
            return False
    
    def run(self):
        self.logger.info("\n" + "=" * 60)
        self.logger.info("VLM视觉抓取程序已启动（异步模式）")
        self.logger.info("=" * 60)
        self.logger.info(f"目标物体: {self.target_object}")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info(f"VLM检测间隔: {self.detect_interval}s")
        self.logger.info("")
        self.logger.info("操作说明:")
        self.logger.info("  - 程序会在后台持续检测物体")
        self.logger.info("  - 当检测到物体时，按 's' 键开始抓取")
        self.logger.info("  - 抓取后会自动回到初始位置并释放物体")
        self.logger.info("  - 按 'q' 或 ESC 键退出")
        self.logger.info("=" * 60)
        
        window_name = f"VLM Grasp - {self.target_object}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1000, 750)
        
        self._start_vlm_thread()
        grasp_completed = False
        
        try:
            while self.running and not grasp_completed:
                color_image, _ = self.camera.get_frames()
                if color_image is None:
                    time.sleep(0.05)
                    continue

                with self._frame_lock:
                    self._latest_frame = color_image.copy()

                det = self._get_cached_detection()
                display = self._draw_overlay(color_image, det)

                self.publish_image(display)

                if det['detected']:
                    self.publish_status(f"检测到 {self.target_object} | 角度: {det['angle']:.1f}°")
                else:
                    self.publish_status("等待检测物体...")

                cv2.imshow(window_name, display)

                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == 27:
                    self.logger.info("\n用户退出")
                    break

                elif key == ord('s'):
                    if det['detected'] and det['offset'] is not None:
                        self.grasp_in_progress = True
                        self.publish_status("开始抓取...")
                        success = self.approach_object(det['offset'], det['angle'])

                        if success:
                            time.sleep(1)
                            self.return_to_home()
                            grasp_completed = True
                            self.logger.info("\n抓取任务完成！程序将在3秒后退出...")
                            time.sleep(3)
                        else:
                            self.grasp_in_progress = False
                            self.logger.error("靠近失败")
                    else:
                        self.logger.warning("\n未检测到物体，无法靠近")

                time.sleep(0.01)
        
        except KeyboardInterrupt:
            self.logger.info("\n程序被中断")
        finally:
            self.cleanup()
            
            self.logger.info("\n" + "=" * 60)
            self.logger.info("程序结束")
            self.logger.info("=" * 60)

    def run_auto(self, max_detect_attempts: int = 10, detect_interval: float = 1.0) -> dict:
        self.logger.info("\n" + "=" * 60)
        self.logger.info("VLM自动抓取模式已启动（异步模式）")
        self.logger.info("=" * 60)
        self.logger.info(f"目标物体: {self.target_object}")
        self.logger.info(f"最大检测等待: {max_detect_attempts * detect_interval}秒")
        self.logger.info("=" * 60)
        
        result = {"success": False, "message": ""}
        
        try:
            self._start_vlm_thread()
            
            detected_offset = None
            detected_angle = 0.0
            wait_start = time.time()
            max_wait = max_detect_attempts * detect_interval
            
            while time.time() - wait_start < max_wait:
                det = self._get_cached_detection()
                
                if det['detected'] and det['offset'] is not None:
                    detected_offset = det['offset']
                    detected_angle = det['angle']
                    self.logger.info(f"检测到物体! 偏移: X={detected_offset[0]:.1f}, Y={detected_offset[1]:.1f}, 角度: {detected_angle:.1f}°")
                    break
                
                time.sleep(0.5)
            
            if detected_offset is None:
                result["success"] = False
                result["message"] = f"等待{max_wait}秒后仍未检测到目标物体: {self.target_object}"
                self.logger.error(result["message"])
                return result
            
            self.grasp_in_progress = True
            self.logger.info("\n开始执行抓取...")
            
            grasp_success = self.approach_object(detected_offset, detected_angle)
            
            if not grasp_success:
                result["success"] = False
                result["message"] = "抓取动作执行失败: 机械臂靠近物体失败"
                self.logger.error(result["message"])
                return result
            
            time.sleep(1)
            home_success = self.return_to_home()
            
            if not home_success:
                result["success"] = False
                result["message"] = "抓取完成但回到初始位置失败"
                self.logger.warning(result["message"])
                return result
            
            result["success"] = True
            result["message"] = f"成功抓取物体: {self.target_object}"
            self.logger.info(f"\n{'=' * 60}")
            self.logger.info(f"SUCCESS: {result['message']}")
            self.logger.info(f"{'=' * 60}")
            
            return result
        
        except Exception as e:
            result["success"] = False
            result["message"] = f"抓取过程异常: {str(e)}"
            self.logger.error(result["message"])
            import traceback
            traceback.print_exc()
            return result
        
        finally:
            self.cleanup()
            self.logger.info("\n自动抓取模式结束")


def get_target_object():
    print("\n" + "=" * 60)
    print("VLM视觉抓取系统")
    print("=" * 60)
    print("\n请输入要抓取的物体名称（英文）：")
    print("示例：")
    print("  - red cup")
    print("  - blue block")
    print("  - yellow bottle")
    print("  - black cube")
    print("  - wooden box")
    print("\n提示：描述越精确，识别效果越好")
    print("=" * 60)
    
    while True:
        target = input("\n目标物体: ").strip()
        if target:
            return target
        print("请输入有效的物体名称！")


def main():
    parser = argparse.ArgumentParser(description="VLM视觉抓取程序 (D435版本)")
    parser.add_argument("--target", type=str, default=None, 
                       help="目标物体名称（如果不提供，程序会询问）")
    parser.add_argument("--port", type=str, default="/dev/ttyACM_mycobot", help="机械臂串口")
    parser.add_argument("--x-dir", type=int, default=1, choices=[1, -1],
                       help="X方向系数：1或-1，如果X方向反了就用-1 (默认: 1)")
    parser.add_argument("--y-dir", type=int, default=1, choices=[1, -1],
                       help="Y方向系数：1或-1，如果Y方向反了就用-1 (默认: 1)")
    parser.add_argument("--interval", type=float, default=3.0,
                       help="VLM检测间隔(秒) (默认: 3.0)")
    
    args = parser.parse_args()
    
    if args.target:
        target_object = args.target
    else:
        target_object = get_target_object()
    
    print(f"\n目标物体: {target_object}")
    print("正在初始化系统...\n")
    
    follower = VLMGraspD435(
        target_object=target_object,
        port=args.port,
        x_direction=args.x_dir,
        y_direction=args.y_dir,
        detect_interval=args.interval
    )
    
    follower.run()


if __name__ == "__main__":
    main()
