#!/usr/bin/env python3
"""
色块检测跟随程序 - D435深度相机版本（修正版）
正确使用手眼标定结果和深度信息

关键改进：
1. 使用手眼标定变换矩阵进行相机坐标系到机械臂坐标系的转换
2. 利用深度信息获取准确的3D坐标
3. 实现物体姿态估计，支持多角度抓取
4. 移除硬编码的误差补偿，使用标定参数

坐标变换流程：
相机坐标系 -> 手眼标定变换 -> 机械臂基座坐标系
P_robot = R_hand_eye @ P_camera + t_hand_eye
"""

import cv2
import numpy as np
import time
import argparse
import sys
import os
import math

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.d435_camera import D435Camera
from control.robot_arm import RobotArmController
from utils.logger import GraspLogger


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
        
        self.min_area = 500
        self.max_area = 15000
    
    def detect(self, image: np.ndarray, draw: bool = True) -> list:
        if self.target_color not in self.color_ranges:
            self.logger.error(f"不支持的颜色: {self.target_color}")
            return []
        
        detected_blocks = []
        
        if self.target_color == "black":
            detected_blocks = self._detect_black_block(image)
        else:
            detected_blocks = self._detect_color_block_hsv(image)
        
        if draw:
            for block in detected_blocks:
                cv2.drawContours(image, [block['contour']], -1, (0, 255, 0), 2)
                cv2.circle(image, (int(block['center'][0]), int(block['center'][1])), 
                          5, (0, 0, 255), -1)
                
                if 'angle' in block:
                    angle_text = f"Angle: {block['angle']:.1f} deg"
                    cv2.putText(image, angle_text, 
                               (int(block['center'][0] - 50), int(block['center'][1] - 40)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                
                text = f"{self.target_color} block"
                cv2.putText(image, text, 
                           (int(block['center'][0] - 50), int(block['center'][1] - 20)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        return detected_blocks
    
    def _detect_black_block(self, image: np.ndarray) -> list:
        detected = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
        
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_area < area < self.max_area:
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                if len(approx) >= 4 and len(approx) <= 6:
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = M["m10"] / M["m00"]
                        cy = M["m01"] / M["m00"]
                        
                        rect = cv2.minAreaRect(contour)
                        (rect_x, rect_y), (rect_w, rect_h), rect_angle = rect
                        
                        angle = rect_angle
                        if rect_w < rect_h:
                            angle = rect_angle + 90
                        
                        x, y, w, h = cv2.boundingRect(contour)
                        aspect_ratio = float(w) / h
                        
                        if 0.7 < aspect_ratio < 1.3:
                            detected.append({
                                'center': np.array([cx, cy]),
                                'contour': contour,
                                'area': area,
                                'bbox': (x, y, w, h),
                                'aspect_ratio': aspect_ratio,
                                'angle': angle,
                                'rect': rect
                            })
        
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
                    
                    rect = cv2.minAreaRect(contour)
                    (rect_x, rect_y), (rect_w, rect_h), rect_angle = rect
                    
                    angle = rect_angle
                    if rect_w < rect_h:
                        angle = rect_angle + 90
                    
                    detected.append({
                        'center': np.array([cx, cy]),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect
                    })
        
        return detected


class ColorBlockFollowerD435Corrected:
    def __init__(self,
                 camera_id: int = 0,
                 target_color: str = "black",
                 block_size: float = 40.0,
                 port: str = "/dev/ttyACM1",
                 baudrate: int = 115200):
        
        self.target_color = target_color
        self.block_size = block_size
        
        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager("config")
        
        if not self.config_manager.is_calibrated():
            self.logger.error("系统未标定!")
            self.logger.error("请先完成手眼标定:")
            self.logger.error("  python3 run_d435_calibration.py")
            sys.exit(1)
        
        self.logger.info("加载手眼标定参数...")
        self.hand_eye_matrix = self.config_manager.get_hand_eye_matrix()
        if self.hand_eye_matrix is None:
            self.logger.error("无法加载手眼标定参数!")
            sys.exit(1)
        
        self.logger.info(f"手眼标定变换矩阵:\n{self.hand_eye_matrix}")
        
        self.logger.info("初始化D435相机...")
        try:
            self.camera = D435Camera(
                logger=self.logger,
                width=640,
                height=480,
                fps=30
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
        
        self.home_coords = [120.0, 60, 222.2, -180.0, 0.00, -90.0]
        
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
        self.block_pose = None
        
        self.pump_offset_x = 15.0
        self.pump_offset_y = -55.0
        self.pump_offset_z = 0.0
        
        self.logger.info(f"吸盘偏移量: X={self.pump_offset_x}, Y={self.pump_offset_y}, Z={self.pump_offset_z}")
    
    def cleanup(self):
        self.logger.info("\n清理资源...")
        if hasattr(self, 'camera'):
            self.camera.stop()
        if hasattr(self, 'robot_arm'):
            self.logger.info("回到初始位置...")
            self.robot_arm.send_coords(self.home_coords, 30, mode=1)
            time.sleep(2)
            self.robot_arm.disconnect()
        cv2.destroyAllWindows()
    
    def transform_camera_to_robot(self, point_camera: np.ndarray) -> np.ndarray:
        """
        将相机坐标系中的点转换到机械臂基座坐标系
        
        使用手眼标定变换矩阵：
        P_robot = R_hand_eye @ P_camera + t_hand_eye
        
        Args:
            point_camera: 相机坐标系中的点 [x, y, z] (单位：米)
        
        Returns:
            机械臂基座坐标系中的点 [x, y, z] (单位：毫米)
        """
        point_camera_homogeneous = np.append(point_camera, 1.0)
        
        point_robot_homogeneous = self.hand_eye_matrix @ point_camera_homogeneous
        
        point_robot = point_robot_homogeneous[:3] * 1000.0
        
        return point_robot
    
    def transform_rotation_camera_to_robot(self, angle_camera: float) -> float:
        """
        将相机坐标系中的旋转角度转换到机械臂坐标系
        
        对于眼在手的配置，相机看到的物体旋转角度需要转换到机械臂末端坐标系
        
        Args:
            angle_camera: 相机坐标系中的旋转角度（度）
        
        Returns:
            机械臂坐标系中的旋转角度（度）
        """
        R_cam_to_robot = self.hand_eye_matrix[:3, :3]
        
        angle_rad = np.radians(angle_camera)
        
        rotation_camera = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
        
        rotation_robot = R_cam_to_robot @ rotation_camera @ R_cam_to_robot.T
        
        angle_robot_rad = np.arctan2(rotation_robot[1, 0], rotation_robot[0, 0])
        angle_robot_deg = np.degrees(angle_robot_rad)
        
        return angle_robot_deg
    
    def get_block_pose(self, frame, depth_image):
        """
        检测色块并获取其在机械臂坐标系中的位姿
        
        Returns:
            (success, pose, display_image)
            pose: {
                'position': [x, y, z] 机械臂坐标系中的位置 (mm)
                'rotation': 旋转角度 (度)
                'camera_position': [x, y, z] 相机坐标系中的位置 (mm)
                'camera_rotation': 相机坐标系中的旋转角度 (度)
            }
        """
        display = frame.copy()
        
        blocks = self.detector.detect(display, draw=True)
        
        if blocks:
            self.block_detected = True
            
            block = blocks[0]
            center_x = int(block['center'][0])
            center_y = int(block['center'][1])
            
            point_3d_camera = self.camera.pixel_to_3d(center_x, center_y, depth_image)
            
            if point_3d_camera is not None:
                point_3d_camera_mm = point_3d_camera * 1000.0
                
                point_3d_robot = self.transform_camera_to_robot(point_3d_camera)
                
                angle_camera = block.get('angle', 0.0)
                angle_robot = self.transform_rotation_camera_to_robot(angle_camera)
                
                gripper_x = point_3d_robot[0] + self.pump_offset_x
                gripper_y = point_3d_robot[1] + self.pump_offset_y
                gripper_z = point_3d_robot[2] + self.pump_offset_z
                
                pose = {
                    'position': [gripper_x, gripper_y, gripper_z],
                    'rotation': angle_robot,
                    'camera_position': point_3d_camera_mm.tolist(),
                    'camera_rotation': angle_camera
                }
                
                if abs(gripper_x) > 500 or abs(gripper_y) > 500 or abs(gripper_z) > 1000:
                    self.logger.warning(f"位置异常: X={gripper_x:.1f}, Y={gripper_y:.1f}, Z={gripper_z:.1f}，可能是检测错误")
                    cv2.putText(display, "ABNORMAL POSITION - Check detection", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    return False, None, display
                
                info_texts = [
                    f"{self.target_color.upper()} BLOCK DETECTED",
                    f"Camera: X={point_3d_camera_mm[0]:.1f} Y={point_3d_camera_mm[1]:.1f} Z={point_3d_camera_mm[2]:.1f} mm",
                    f"Robot:  X={gripper_x:.1f} Y={gripper_y:.1f} Z={gripper_z:.1f} mm",
                    f"Rotation: {angle_robot:.1f} deg (Camera: {angle_camera:.1f} deg)",
                    f"Press 's' to approach"
                ]
                
                for i, text in enumerate(info_texts):
                    color = (0, 255, 0) if i == 0 else (255, 255, 0)
                    cv2.putText(display, text, (10, 30 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                return True, pose, display
        
        self.block_detected = False
        self.block_pose = None
        
        cv2.putText(display, f"NO {self.target_color.upper()} BLOCK - Press 's' when detected", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return False, None, display
    
    def approach_block(self, block_pose):
        """
        靠近色块（使用正确的坐标变换）
        
        Args:
            block_pose: 包含位置和旋转角度的字典
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始靠近色块（使用手眼标定变换）")
        self.logger.info("=" * 60)
        
        gripper_x, gripper_y, gripper_z = block_pose['position']
        rotation_angle = block_pose['rotation']
        
        self.logger.info(f"目标位置（机械臂坐标系）:")
        self.logger.info(f"  X={gripper_x:.1f}, Y={gripper_y:.1f}, Z={gripper_z:.1f} mm")
        self.logger.info(f"  旋转角度={rotation_angle:.1f} 度")
        
        self.logger.info(f"相机坐标系位置: {block_pose['camera_position']}")
        self.logger.info(f"相机坐标系旋转: {block_pose['camera_rotation']:.1f} 度")
        
        if abs(gripper_x) > 300 or abs(gripper_y) > 300:
            self.logger.error(f"目标位置超出安全范围: X={gripper_x:.1f}, Y={gripper_y:.1f}")
            return False
        
        target_rx = 180.0
        target_ry = 0.0
        target_rz = -90.0 + rotation_angle
        
        self.logger.info(f"\n计算目标姿态:")
        self.logger.info(f"  末端旋转: RX={target_rx}, RY={target_ry}, RZ={target_rz:.1f}")
        
        self.logger.info(f"\n步骤1: 移动到目标上方")
        target_high = [gripper_x, gripper_y, 240.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_high}")
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(3)
        
        self.logger.info(f"\n步骤2: 下降到接近高度")
        target_mid = [gripper_x, gripper_y, 120.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_mid}")
        result = self.robot_arm.send_coords(target_mid, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info(f"\n步骤3: 下降到抓取高度")
        target_low = [gripper_x, gripper_y, 60.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_low}")
        result = self.robot_arm.send_coords(target_low, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info("\n✓ 靠近完成")
        return True
    
    def return_to_home(self):
        """回到初始位置"""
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
        """主循环"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("色块检测跟随程序已启动 (D435修正版)")
        self.logger.info("=" * 60)
        self.logger.info(f"目标颜色: {self.target_color}")
        self.logger.info(f"色块尺寸: {self.block_size} mm")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info("")
        self.logger.info("关键改进:")
        self.logger.info("  ✓ 使用手眼标定变换矩阵进行坐标转换")
        self.logger.info("  ✓ 利用深度信息获取准确的3D坐标")
        self.logger.info("  ✓ 支持物体姿态估计和多角度抓取")
        self.logger.info("  ✓ 移除硬编码误差补偿，使用标定参数")
        self.logger.info("")
        self.logger.info("操作说明:")
        self.logger.info("  - 将色块放在相机视野内（距离约20-30cm）")
        self.logger.info("  - 当检测到色块时，按 's' 键开始靠近")
        self.logger.info("  - 靠近后会自动回到初始位置")
        self.logger.info("  - 按 'q' 或 ESC 键退出")
        self.logger.info("=" * 60)
        
        cv2.namedWindow(f"Color Block Tracker - {self.target_color} (Corrected)", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"Color Block Tracker - {self.target_color} (Corrected)", 1000, 750)
        
        try:
            while self.running:
                color_image, depth_image = self.camera.get_frames()
                
                if color_image is None or depth_image is None:
                    self.logger.warning("无法获取图像")
                    time.sleep(0.1)
                    continue
                
                detected, pose, display = self.get_block_pose(color_image, depth_image)
                
                if detected:
                    self.block_detected = True
                    self.block_pose = pose
                else:
                    self.block_detected = False
                
                cv2.imshow(f"Color Block Tracker - {self.target_color} (Corrected)", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    self.logger.info("\n用户退出")
                    break
                
                elif key == ord('s'):
                    if self.block_detected and self.block_pose is not None:
                        success = self.approach_block(self.block_pose)
                        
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
    parser = argparse.ArgumentParser(description="色块检测跟随程序 (D435修正版)")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--color", type=str, default="black", 
                       choices=["black", "red", "blue", "green", "yellow"],
                       help="目标颜色 (默认: black)")
    parser.add_argument("--size", type=float, default=40.0, 
                       help="色块边长 (毫米, 默认: 40)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM1", help="机械臂串口")
    
    args = parser.parse_args()
    
    follower = ColorBlockFollowerD435Corrected(
        target_color=args.color,
        block_size=args.size,
        port=args.port
    )
    
    follower.run()


if __name__ == "__main__":
    main()
