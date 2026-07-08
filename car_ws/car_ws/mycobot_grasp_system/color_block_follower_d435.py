#!/usr/bin/env python3
"""
色块检测抓取程序 - D435深度相机版本
功能：
1. 检测色块并获取相对于相机的偏移量和角度
2. 按's'键触发抓取动作
3. 抓取动作：打开夹爪 -> 移动到目标上方 -> 下降到接近高度 -> 下降到抓取高度 -> 关闭夹爪抓取
4. 自动回到初始位置并释放物体

测试对象：边长40mm的纯黑色小方块（四周涂白）

================================================================================
检测方法说明：
================================================================================

本程序使用 Canny边缘检测 + 矩形筛选 的方法来检测黑色方块顶面：

1. Canny边缘检测：检测方块与背景的边界
2. 形态学处理：连接断开的边缘
3. 轮廓查找：找到所有闭合轮廓
4. 矩形筛选：
   - 计算矩形度（轮廓面积 / 外接矩形面积）
   - 计算宽高比
   - 选择最像矩形的轮廓（即方块的外边框）
5. 中心点计算：通过外边框计算顶面中心

优势：
- 不依赖颜色，适用于黑白方块
- 通过边框检测，能准确获取顶面中心
- 对光照变化不敏感

================================================================================
魔法参数调试说明：
================================================================================

1. 坐标偏移参数 (在 __init__ 中设置):
   - pump_x = 15          : 吸盘/夹爪在X方向的偏移 (mm)
   - pump_y = -55         : 吸盘/夹爪在Y方向的偏移 (mm)
   - x_error_offset = -30 : X方向误差补偿 (mm)
   - y_error_offset = 50  : Y方向误差补偿 (mm)
   
   调试方法：
   - 如果机械臂在X方向偏左，减小 x_error_offset
   - 如果机械臂在X方向偏右，增大 x_error_offset
   - 如果机械臂在Y方向偏前，减小 y_error_offset
   - 如果机械臂在Y方向偏后，增大 y_error_offset



3. 夹爪角度参数:
   - gripper_install_angle = 45.0 : 夹爪相对于机械臂末端的安装角度(度)
   - angle_direction = -1 : 角度方向系数，如果视觉角度和机械臂旋转方向相反，设为 -1
   
   调试方法：
   - 如果夹爪与方块角度不对齐，调整 gripper_install_angle
   - 如果角度方向反了（方块顺时针偏，夹爪逆时针转），调整 angle_direction 为 -1
   - 计算公式：目标Rz = 基准Rz + (方块角度 × 方向系数 - 夹爪安装角度)

4. Canny检测参数 (在 _detect_black_block 中设置):
   - canny_low = 50       : Canny低阈值
   - canny_high = 150     : Canny高阈值
   - min_area = 500       : 最小检测面积(像素)
   - max_area = 50000     : 最大检测面积(像素)
   - min_rect_ratio = 0.6 : 最小矩形度(0-1)
   - max_aspect = 2.0     : 最大宽高比
   
   调试方法：
   - 使用 vision_tuner.py 工具调整参数
   - 如果检测不到方块，降低 canny_low 或 min_area
   - 如果检测到太多噪声，提高 canny_low 或 min_rect_ratio

5. 深度过滤参数:
   - 程序会选择深度值最小(最近)的候选作为目标
   - 这样可以避免同时识别到方块的多个面

================================================================================
坐标系说明：
================================================================================

机械臂坐标系 (单位: mm, 度):
  - X轴: 前后方向 (正值向前，负值向后)
  - Y轴: 左右方向 (正值向左，负值向右)
  - Z轴: 上下方向 (正值向上，负值向下)
  - Rx, Ry, Rz: 绕各轴的旋转角度

相机坐标系:
  - X轴: 图像水平方向 (左到右)
  - Y轴: 图像垂直方向 (上到下)
  - Z轴: 深度方向 (相机到物体)

================================================================================
"""

import cv2
import numpy as np
import time
import argparse
import sys
import os
import threading

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.d435_camera import D435Camera
from control.robot_arm import RobotArmController
from control.gripper import GripperController
from utils.logger import GraspLogger

# ROS2 imports for image publishing
try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from cv_bridge import CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    HAS_ROS = True
except ImportError:
    HAS_ROS = False
    print("Warning: ROS2 not available, image publishing disabled")


class ColorBlockDetector:
    def __init__(self,
                 target_color: str = "black",
                 block_size: float = 40.0,
                 logger: GraspLogger = None):
        
        self.target_color = target_color
        self.block_size = block_size
        self.logger = logger or GraspLogger()
        
        self.color_ranges = {
            "black": {
                "lower_hsv": np.array([0, 0, 0]),
                "upper_hsv": np.array([180, 255, 50]),
            },
            "red": {
                "lower_hsv": np.array([0, 100, 100]),
                "upper_hsv": np.array([10, 255, 255])
            },
            "blue": {
                "lower_hsv": np.array([100, 100, 100]),
                "upper_hsv": np.array([130, 255, 255])
            },
            "green": {
                "lower_hsv": np.array([35, 100, 100]),
                "upper_hsv": np.array([85, 255, 255])
            },
            "yellow": {
                "lower_hsv": np.array([20, 100, 100]),
                "upper_hsv": np.array([35, 255, 255])
            }
        }
        
        self.min_area = 2000
        self.max_area = 20000
        
        self.detection_history = []
        self.history_size = 5
        self.detection_threshold = 1
    
    def detect(self, image: np.ndarray, depth_image: np.ndarray = None, draw: bool = True) -> list:
        if self.target_color not in self.color_ranges:
            self.logger.error(f"不支持的颜色: {self.target_color}")
            return []
        
        detected_blocks = []
        
        if self.target_color == "black":
            detected_blocks = self._detect_black_block(image, depth_image)
        else:
            detected_blocks = self._detect_color_block_hsv(image)
        
        self.detection_history.append(len(detected_blocks) > 0)
        if len(self.detection_history) > self.history_size:
            self.detection_history.pop(0)
        
        stable_detection = sum(self.detection_history) >= self.detection_threshold
        
        if draw:
            if stable_detection and detected_blocks:
                for block in detected_blocks:
                    # 绘制最小外接矩形（绿色）
                    if 'rect' in block:
                        box = cv2.boxPoints(block['rect'])
                        box = np.int32(box)
                        cv2.drawContours(image, [box], 0, (0, 255, 0), 2)
                    else:
                        cv2.drawContours(image, [block['contour']], -1, (0, 255, 0), 2)
                    
                    # 绘制中心点（红色）
                    cv2.circle(image, (int(block['center'][0]), int(block['center'][1])), 
                              5, (0, 0, 255), -1)
                    
                    # 显示信息
                    info_text = f"{self.target_color} block"
                    if 'rect_ratio' in block:
                        info_text += f" R:{block['rect_ratio']:.2f}"
                    cv2.putText(image, info_text, 
                               (int(block['center'][0] - 50), int(block['center'][1] - 20)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        if stable_detection:
            return detected_blocks
        else:
            return []
    
    def _detect_black_block(self, image: np.ndarray, depth_image: np.ndarray = None) -> list:
        """使用Canny边缘检测 + 矩形筛选来检测黑色方块顶面（针对小方块优化）"""
        detected = []
        
        # Canny边缘检测参数（针对小方块优化）
        canny_low = 30          # 降低阈值，检测更弱的边缘
        canny_high = 80         # 降低高阈值
        min_area = 500          # 降低最小面积，检测更小的方块
        max_area = 50000
        blur_size = 3           # 减小模糊核
        dilate_iter = 1         # 减少膨胀次数
        min_rect_ratio = 0.3    # 降低矩形度要求
        max_aspect = 2.0        # 放宽宽高比限制
        
        # 1. 转为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 2. 轻微高斯模糊去噪
        if blur_size % 2 == 0:
            blur_size += 1
        blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        
        # 3. Canny边缘检测（使用更低的阈值）
        edges = cv2.Canny(blurred, canny_low, canny_high)
        
        # 4. 轻微形态学处理连接边缘
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=dilate_iter)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # 5. 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 6. 筛选轮廓
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if min_area < area < max_area:
                # 获取最小外接矩形
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect)
                box = np.int32(box)
                box_area = cv2.contourArea(box)
                
                if box_area > 0:
                    # 计算矩形度
                    rect_ratio = area / box_area
                    
                    # 计算宽高比
                    w, h = rect[1]
                    aspect = max(w, h) / min(w, h) if min(w, h) > 0 else 999
                    
                    # 筛选条件（放宽要求）
                    if rect_ratio > min_rect_ratio and aspect < max_aspect:
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = M["m10"] / M["m00"]
                            cy = M["m01"] / M["m00"]
                            
                            # 计算角度
                            angle = rect[2]
                            if w < h:
                                angle += 90
                            
                            # 获取深度值
                            depth_value = None
                            if depth_image is not None:
                                depth_value = depth_image[int(cy), int(cx)]
                            
                            candidates.append({
                                'center': np.array([cx, cy]),
                                'contour': contour,
                                'area': area,
                                'angle': angle,
                                'depth': depth_value,
                                'rect': rect,
                                'rect_ratio': rect_ratio,
                                'aspect': aspect
                            })
        
        # 7. 选择最佳候选
        if len(candidates) > 0:
            # 优先选择矩形度高、接近正方形、面积适中的
            candidates.sort(key=lambda x: (
                x['rect_ratio'],
                -abs(x['aspect']-1),
                -x['area']
            ), reverse=True)
            
            # 如果有深度信息，优先选择最近的
            if depth_image is not None:
                valid_depth_candidates = [c for c in candidates if c['depth'] > 0 and c['depth'] < 1000]
                if len(valid_depth_candidates) > 0:
                    valid_depth_candidates.sort(key=lambda x: x['depth'])
                    detected = [valid_depth_candidates[0]]
                else:
                    detected = [candidates[0]]
            else:
                detected = [candidates[0]]
        
        return detected
    
    def _detect_color_block_hsv(self, image: np.ndarray) -> list:
        detected = []
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        color_range = self.color_ranges[self.target_color]
        lower = color_range['lower_hsv']
        upper = color_range['upper_hsv']
        
        mask = cv2.inRange(hsv, lower, upper)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_area < area < self.max_area:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    
                    detected.append({
                        'center': np.array([cx, cy]),
                        'contour': contour,
                        'area': area
                    })
        
        return detected


class ColorBlockFollowerD435:
    def __init__(self,
                 camera_id: int = 0,
                 target_color: str = "black",
                 block_size: float = 40.0,
                 port: str = "/dev/ttyACM_mycobot",
                 baudrate: int = 115200,
                 x_direction: int = 1,
                 y_direction: int = 1,
                 enable_ros: bool = True):

        self.target_color = target_color
        self.block_size = block_size
        self.x_direction = x_direction
        self.y_direction = y_direction

        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager("config")

        # ROS2 initialization
        self.ros_node = None
        self.image_pub = None
        self.status_pub = None
        self.bridge = None
        self.ros_thread = None
        self.enable_ros = enable_ros and HAS_ROS

        if self.enable_ros:
            try:
                rclpy.init(args=None)
                self.ros_node = Node('color_block_follower')
                self.bridge = CvBridge()

                qos = QoSProfile(depth=1)
                qos.reliability = ReliabilityPolicy.BEST_EFFORT

                self.image_pub = self.ros_node.create_publisher(Image, '/arm_camera/image_raw', qos)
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
        
        self.detector = ColorBlockDetector(
            target_color=target_color,
            block_size=block_size,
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
        
        self.home_coords =  [190.0, 60, 250.0, -180.0, 0.00, -90.0]
        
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
        self.block_detected = False
        self.block_offset = None
        self.block_angle = None

        self.gripper_install_angle = 45.0
        self.angle_direction = -1  # 角度方向系数：1 或 -1，如果角度反了就用 -1

        self.pump_x = 15
        self.pump_y = -55

        self.x_error_offset = -26.0
        self.y_error_offset = 70.0

    def _ros_spin(self):
        """ROS spin thread"""
        if self.ros_node:
            rclpy.spin(self.ros_node)

    def publish_image(self, cv_image):
        """Publish image to ROS topic"""
        if self.enable_ros and self.image_pub and self.bridge:
            try:
                ros_image = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
                ros_image.header.stamp = self.ros_node.get_clock().now().to_msg()
                ros_image.header.frame_id = 'arm_camera'
                self.image_pub.publish(ros_image)
            except Exception as e:
                pass  # Silent fail for image publishing

    def publish_status(self, status_text):
        """Publish status to ROS topic"""
        if self.enable_ros and self.status_pub and self.ros_node:
            try:
                msg = String()
                msg.data = status_text
                self.status_pub.publish(msg)
            except Exception as e:
                pass

    def cleanup(self):
        self.logger.info("\n清理资源...")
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
        # Cleanup ROS
        if self.enable_ros and self.ros_node:
            self.ros_node.destroy_node()
            rclpy.shutdown()
        cv2.destroyAllWindows()
    
    def get_block_offset(self, frame, depth_image):
        """
        检测色块并获取其相对于相机的偏移量和角度
        
        Returns:
            (success, offset, display_image)
            offset: [x, y, z] block相对于相机的偏移
            angle: 方块的角度（度）
        """
        display = frame.copy()
        
        blocks = self.detector.detect(display, depth_image, draw=True)
        
        if blocks:
            self.block_detected = True
            
            block = blocks[0]
            center_x = int(block['center'][0])
            center_y = int(block['center'][1])
            
            block_angle = block.get('angle', 0.0)
            self.block_angle = block_angle
            
            point_3d = self.camera.pixel_to_3d(center_x, center_y, depth_image)
            
            if point_3d is not None:
                point_3d_mm = point_3d * 1000
                
                x = point_3d_mm[0] + self.pump_y
                y = point_3d_mm[1] + self.pump_x
                z = point_3d_mm[2]
                
                x = x - self.x_error_offset
                y = y - self.y_error_offset
                
                offset = [x, y, z]
                
                if abs(x) > 500 or abs(y) > 500 or abs(z) > 1000:
                    self.logger.warning(f"偏移量异常: X={x:.1f}, Y={y:.1f}, Z={z:.1f}，可能是检测错误")
                    cv2.putText(display, "ABNORMAL OFFSET - Check detection", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    return False, None, 0.0, display
                
                info_texts = [
                    f"{self.target_color.upper()} BLOCK DETECTED",
                    f"Offset: X={x:.1f} Y={y:.1f} Z={z:.1f} mm",
                    f"Block Angle: {block_angle:.1f} deg",
                    f"Press 's' to approach"
                ]
                
                for i, text in enumerate(info_texts):
                    color = (0, 255, 0) if i == 0 else (255, 255, 0)
                    cv2.putText(display, text, (10, 30 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                return True, offset, block_angle, display
        
        self.block_detected = False
        self.block_offset = None
        self.block_angle = None
        
        cv2.putText(display, f"NO {self.target_color.upper()} BLOCK - Press 's' when detected", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return False, None, 0.0, display
    
    def approach_block(self, block_offset, block_angle=0.0):
        """
        靠近色块并抓取
        
        沿用原来的ArUco跟随程序的工作流：
        - 基准位置 home_coords
        - 目标位置 = [home_coords[0]-x, home_coords[1]-y, z, ...]
        
        Args:
            block_offset: [x, y, z] block相对于相机的偏移
            block_angle: 方块的角度（度）
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始靠近色块")
        self.logger.info("=" * 60)
        
        x, y, z = block_offset
        self.logger.info(f"Block偏移: X={x:.1f}, Y={y:.1f}, Z={z:.1f} mm")
        self.logger.info(f"Block角度: {block_angle:.1f} 度")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info(f"方向系数: X={self.x_direction}, Y={self.y_direction}")
        
        target_x = self.home_coords[0] + self.x_direction * (-y)
        target_y = self.home_coords[1] + self.y_direction * (-x)
        
        if abs(target_x) > 300 or abs(target_y) > 300:
            self.logger.error(f"目标位置超出安全范围: X={target_x:.1f}, Y={target_y:.1f}")
            return False
        
        # 角度映射：将视觉角度转换为机械臂角度
        # 检测代码返回的 block_angle 已经是 0-90 度范围（经过 w<h 时的 +90 调整）
        # 
        # 关键问题：视觉角度和机械臂Rz的对应关系
        # - 视觉角度 0 度：矩形长边水平
        # - 视觉角度 90 度：矩形长边垂直
        # 
        # 假设：
        # - 基准位置 home_coords[5] = -90 度时，夹爪是水平/垂直的某个基准方向
        # - 方块角度为 0 度时，夹爪应该与方块长边对齐
        # 
        # 正确的映射应该是：
        # target_rz = 基准角度 + (方块角度 - 基准时方块角度)
        # 
        # 由于夹爪安装角度是 45 度，需要补偿这个偏移
        
        visual_angle = block_angle  # 0-90 度
        
        # 关键修正：应用角度方向系数
        # 如果视觉角度增加时，机械臂需要反向旋转，使用 angle_direction = -1
        corrected_angle = visual_angle * self.angle_direction
        
        # 计算角度偏移：视觉角度 - 夹爪安装角度
        angle_offset = corrected_angle - self.gripper_install_angle
        
        # 归一化到 -180 到 180 度范围
        while angle_offset > 180:
            angle_offset -= 360
        while angle_offset < -180:
            angle_offset += 360
        
        target_rz = self.home_coords[5] + angle_offset
        
        self.logger.info(f"\n角度计算:")
        self.logger.info(f"  基准Rz: {self.home_coords[5]:.1f} 度")
        self.logger.info(f"  视觉角度: {visual_angle:.1f} 度")
        self.logger.info(f"  修正后角度: {corrected_angle:.1f} 度 (方向系数: {self.angle_direction})")
        self.logger.info(f"  夹爪安装角度: {self.gripper_install_angle:.1f} 度")
        self.logger.info(f"  角度偏移: {angle_offset:.1f} 度")
        self.logger.info(f"  目标Rz: {target_rz:.1f} 度")
        
        target_rx = self.home_coords[3]
        target_ry = self.home_coords[4]
        
        self.logger.info(f"\n计算目标位置: X={target_x:.1f}, Y={target_y:.1f}")
        
        self.logger.info(f"\n步骤1: 打开夹爪")
        result = self.gripper.open()
        if result.status.value == "success":
            self.logger.info("  夹爪已打开")
        else:
            self.logger.warning(f"  打开夹爪失败: {result.message}")
        time.sleep(1)
        
        self.logger.info(f"\n步骤2: 移动到目标上方")
        target_high = [target_x, target_y, 230.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_high}")
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(3)
        
        self.logger.info(f"\n步骤3: 下降到接近高度")
        target_mid = [target_x, target_y, 200.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_mid}")
        result = self.robot_arm.send_coords(target_mid, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info(f"\n步骤4: 下降到抓取高度")
        target_low = [target_x, target_y, 180.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_low}")
        result = self.robot_arm.send_coords(target_low, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info(f"\n步骤5: 关闭夹爪抓取")
        result = self.gripper.close()
        if result.status.value == "success":
            self.logger.info("  夹爪已关闭")
        else:
            self.logger.warning(f"  关闭夹爪失败: {result.message}")
        time.sleep(1.5)
        
        self.logger.info("\n✓ 抓取完成")
        return True
    
    def return_to_home(self):
        """回到初始位置并释放物体"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("回到初始位置")
        self.logger.info("=" * 60)
        
        self.logger.info("步骤1: 提升到安全高度")
        current = self.robot_arm.get_coords()
        if current:
            safe_pos = [current[0], current[1], 230.0, current[3], current[4], current[5]]
            self.robot_arm.send_coords(safe_pos, 30, mode=1)
            time.sleep(2)
        
        self.logger.info("步骤2: 回到初始位置")
        self.logger.info(f"  目标: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("✓ 回到初始位置命令已发送")
            time.sleep(3)
            
            self.logger.info("步骤3: 打开夹爪释放物体")
            self.gripper.open()
            time.sleep(1)
            
            return True
        else:
            self.logger.error(f"失败: {result.message}")
            return False
    
    def run(self):
        """主循环"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("色块检测抓取程序已启动 (D435版本)")
        self.logger.info("=" * 60)
        self.logger.info(f"目标颜色: {self.target_color}")
        self.logger.info(f"色块尺寸: {self.block_size} mm")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info(f"X方向系数: {self.x_direction} (如果反了，用 --x-dir -1)")
        self.logger.info(f"Y方向系数: {self.y_direction} (如果反了，用 --y-dir -1)")
        self.logger.info(f"夹爪安装角度: {self.gripper_install_angle} 度")
        self.logger.info("")
        self.logger.info("操作说明:")
        self.logger.info("  - 将色块放在相机视野内（距离约20-30cm）")
        self.logger.info("  - 当检测到色块时，按 's' 键开始抓取")
        self.logger.info("  - 程序会自动计算方块角度并调整夹爪方向")
        self.logger.info("  - 抓取后会自动回到初始位置并释放物体")
        self.logger.info("  - 按 'q' 或 ESC 键退出")
        self.logger.info("=" * 60)
        
        cv2.namedWindow(f"Color Block Tracker - {self.target_color}", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"Color Block Tracker - {self.target_color}", 1000, 750)
        
        try:
            while self.running:
                color_image, depth_image = self.camera.get_frames()

                if color_image is None or depth_image is None:
                    self.logger.warning("无法获取图像")
                    time.sleep(0.1)
                    continue

                detected, offset, angle, display = self.get_block_offset(color_image, depth_image)

                if detected:
                    self.block_detected = True
                    self.block_offset = offset
                    self.block_angle = angle
                    self.publish_status(f"检测到色块 | 偏移: ({offset[0]:.1f}, {offset[1]:.1f}) | 角度: {angle:.1f}°")
                else:
                    self.block_detected = False
                    self.publish_status("等待检测色块...")

                # Publish image to ROS
                self.publish_image(display)

                cv2.imshow(f"Color Block Tracker - {self.target_color}", display)

                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == 27:
                    self.logger.info("\n用户退出")
                    break

                elif key == ord('s'):
                    if self.block_detected and self.block_offset is not None:
                        self.publish_status("开始抓取...")
                        success = self.approach_block(self.block_offset, self.block_angle)

                        if success:
                            time.sleep(1)
                            self.return_to_home()
                        else:
                            self.logger.error("靠近失败")
                    else:
                        self.logger.warning("\n未检测到色块，无法靠近")

                time.sleep(0.01)
        
        except KeyboardInterrupt:
            self.logger.info("\n程序被中断")
        finally:
            self.cleanup()
            
            self.logger.info("\n" + "=" * 60)
            self.logger.info("程序结束")
            self.logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="色块检测跟随程序 (D435版本)")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--color", type=str, default="black", 
                       choices=["black", "red", "blue", "green", "yellow"],
                       help="目标颜色 (默认: black)")
    parser.add_argument("--size", type=float, default=40.0, 
                       help="色块边长 (毫米, 默认: 40)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM_mycobot", help="机械臂串口")
    parser.add_argument("--x-dir", type=int, default=1, choices=[1, -1],
                       help="X方向系数：1或-1，如果X方向反了就用-1 (默认: 1)")
    parser.add_argument("--y-dir", type=int, default=1, choices=[1, -1],
                       help="Y方向系数：1或-1，如果Y方向反了就用-1 (默认: 1)")
    
    args = parser.parse_args()
    
    follower = ColorBlockFollowerD435(
        target_color=args.color,
        block_size=args.size,
        port=args.port,
        x_direction=args.x_dir,
        y_direction=args.y_dir
    )
    
    follower.run()


if __name__ == "__main__":
    main()
