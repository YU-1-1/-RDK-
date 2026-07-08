#!/usr/bin/env python3
"""
色块检测跟随程序 - D435深度相机版本（眼在手上正确版本）
正确使用眼在手上（Eye-in-Hand）手眼标定结果和深度信息

关键改进：
1. 正确使用眼在手上坐标变换公式：P_base = T_base_to_flange @ T_flange_to_camera @ P_camera
2. 获取当前机器人位姿用于坐标变换
3. 利用深度信息获取准确的3D坐标
4. 实现物体姿态估计，支持多角度抓取
5. 使用色块尺寸验证检测结果

参考文档：
https://support.zivid.com/zh_CN/latest/academy/applications/hand-eye/how-to-use-the-result-of-hand-eye-calibration.html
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
        
        self.min_size_ratio = 0.5
        self.max_size_ratio = 2.0
    
    def detect(self, image: np.ndarray, depth_value: float = None, draw: bool = True) -> list:
        if self.target_color not in self.color_ranges:
            self.logger.error(f"不支持的颜色: {self.target_color}")
            return []
        
        detected_blocks = []
        
        if self.target_color == "black":
            detected_blocks = self._detect_black_block(image, depth_value)
        else:
            detected_blocks = self._detect_color_block_hsv(image, depth_value)
        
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
                
                if 'size_valid' in block and not block['size_valid']:
                    cv2.putText(image, "SIZE MISMATCH!", 
                               (int(block['center'][0] - 50), int(block['center'][1] - 60)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                text = f"{self.target_color} block"
                cv2.putText(image, text, 
                           (int(block['center'][0] - 50), int(block['center'][1] - 20)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        return detected_blocks
    
    def _detect_black_block(self, image: np.ndarray, depth_value: float = None) -> list:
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
                        
                        size_valid = True
                        if depth_value is not None and depth_value > 0:
                            expected_area_pixels = (self.block_size / depth_value * 1000) ** 2
                            area_ratio = area / expected_area_pixels if expected_area_pixels > 0 else 1.0
                            size_valid = self.min_size_ratio < area_ratio < self.max_size_ratio
                        
                        if 0.7 < aspect_ratio < 1.3:
                            detected.append({
                                'center': np.array([cx, cy]),
                                'contour': contour,
                                'area': area,
                                'bbox': (x, y, w, h),
                                'aspect_ratio': aspect_ratio,
                                'angle': angle,
                                'rect': rect,
                                'size_valid': size_valid
                            })
        
        return detected
    
    def _detect_color_block_hsv(self, image: np.ndarray, depth_value: float = None) -> list:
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
                    
                    size_valid = True
                    if depth_value is not None and depth_value > 0:
                        expected_area_pixels = (self.block_size / depth_value * 1000) ** 2
                        area_ratio = area / expected_area_pixels if expected_area_pixels > 0 else 1.0
                        size_valid = self.min_size_ratio < area_ratio < self.max_size_ratio
                    
                    detected.append({
                        'center': np.array([cx, cy]),
                        'contour': contour,
                        'area': area,
                        'angle': angle,
                        'rect': rect,
                        'size_valid': size_valid
                    })
        
        return detected


class ColorBlockFollowerD435EyeInHand:
    def __init__(self,
                 camera_id: int = 0,
                 target_color: str = "black",
                 block_size: float = 40.0,
                 port: str = "/dev/ttyACM2",
                 baudrate: int = 115200,
                 camera_serial: str = None):
        
        self.target_color = target_color
        self.block_size = block_size
        self.camera_serial = camera_serial
        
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
        self.logger.info("手眼标定参数加载成功")
        
        self.logger.info("初始化D435相机...")
        try:
            self.camera = D435Camera(
                logger=self.logger,
                width=640,
                height=480,
                fps=30,
                serial_number=self.camera_serial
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
        
        self.home_coords = [120.0, 60, 222.2, -160.0, 0.00, -90.0]
        
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info(f"移动到初始位置: {self.home_coords}")
            time.sleep(3)
        
        self.running = True
        self.block_detected = False
        self.block_pose = None
        
        self.pump_offset_x = 15.0
        self.pump_offset_y = -55.0
        self.pump_offset_z = 0.0
        
        self.calibration_offset_x = 0.0
        self.calibration_offset_y = 0.0
        self.calibration_offset_z = 0.0
        
        self.depth_filter_size = 5
        self.coordinate_validation_enabled = True
    
    def get_stable_depth(self, x, y, depth_image):
        """获取稳定的深度值（使用中值滤波）"""
        depths = []
        half_size = self.depth_filter_size // 2
        
        for dx in range(-half_size, half_size + 1):
            for dy in range(-half_size, half_size + 1):
                nx, ny = int(x + dx), int(y + dy)
                if 0 <= nx < depth_image.shape[1] and 0 <= ny < depth_image.shape[0]:
                    depth = depth_image[ny, nx]
                    if depth > 0:
                        depths.append(depth)
        
        if len(depths) > 0:
            return np.median(depths)
        return 0.0
    
    def validate_coordinate(self, point):
        """验证坐标是否合理"""
        x, y, z = point
        
        if abs(x) > 500 or abs(y) > 500 or abs(z) > 1000:
            return False
        
        if z < 50 or z > 800:
            return False
        
        return True
    
    def cleanup(self):
        self.logger.info("清理资源...")
        if hasattr(self, 'camera'):
            self.camera.stop()
        if hasattr(self, 'robot_arm'):
            self.robot_arm.send_coords(self.home_coords, 30, mode=1)
            time.sleep(2)
            self.robot_arm.disconnect()
        cv2.destroyAllWindows()
    
    def get_robot_pose_matrix(self, coords: list) -> np.ndarray:
        """
        将机械臂坐标转换为4x4齐次变换矩阵                n  
        
        Args:
            coords: [x, y, z, rx, ry, rz] 机械臂坐标（mm和度）
        
        Returns:
            4x4齐次变换矩阵
        """
        x, y, z = coords[0], coords[1], coords[2]
        rx, ry, rz = np.radians(coords[3]), np.radians(coords[4]), np.radians(coords[5])
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)]
        ])
        
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
        
        return T
    
    def transform_camera_to_robot(self, point_camera: np.ndarray, robot_coords: list) -> np.ndarray:
        """
        将相机坐标系中的点转换到机械臂基座坐标系（眼在手上）
        
        Args:
            point_camera: 相机坐标系中的点 [x, y, z] (单位：米)
            robot_coords: 当前机械臂坐标 [x, y, z, rx, ry, rz]
        
        Returns:
            机械臂基座坐标系中的点 [x, y, z] (单位：毫米)
        """
        point_camera_mm = point_camera * 1000.0
        
        T_base_to_flange = self.get_robot_pose_matrix(robot_coords)
        T_flange_to_camera = self.hand_eye_matrix
        T_base_to_camera = T_base_to_flange @ T_flange_to_camera
        
        point_camera_homogeneous = np.append(point_camera_mm, 1.0)
        point_base_homogeneous = T_base_to_camera @ point_camera_homogeneous
        point_base = point_base_homogeneous[:3]
        
        return point_base
    
    def transform_rotation_camera_to_robot(self, angle_camera: float, robot_coords: list) -> float:
        """
        将相机坐标系中的旋转角度转换到机械臂坐标系（眼在手上）
        
        Args:
            angle_camera: 相机坐标系中的旋转角度（度）
            robot_coords: 当前机械臂坐标 [x, y, z, rx, ry, rz]
        
        Returns:
            机械臂坐标系中的旋转角度（度）
        """
        T_base_to_flange = self.get_robot_pose_matrix(robot_coords)
        T_flange_to_camera = self.hand_eye_matrix
        T_base_to_camera = T_base_to_flange @ T_flange_to_camera
        
        R_cam_to_base = T_base_to_camera[:3, :3]
        
        angle_rad = np.radians(angle_camera)
        
        rotation_camera = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
        
        rotation_base = R_cam_to_base @ rotation_camera @ R_cam_to_base.T
        
        angle_base_rad = np.arctan2(rotation_base[1, 0], rotation_base[0, 0])
        angle_base_deg = np.degrees(angle_base_rad)
        
        return angle_base_deg
    
    def get_block_pose(self, frame, depth_image):
        """
        检测色块并获取其在机械臂坐标系中的位姿（眼在手上）
        
        Returns:
            (success, pose, display_image)
            pose: {
                'position': [x, y, z] 机械臂坐标系中的位置 (mm)
                'rotation': 旋转角度 (度)
                'camera_position': [x, y, z] 相机坐标系中的位置 (mm)
                'camera_rotation': 相机坐标系中的旋转角度 (度)
                'robot_coords': 当前机械臂坐标
            }
        """
        display = frame.copy()
        
        robot_coords = self.robot_arm.get_coords()
        if robot_coords is None:
            self.logger.warning("无法获取机械臂坐标")
            cv2.putText(display, "ERROR: Cannot get robot coordinates", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return False, None, display
        
        blocks = self.detector.detect(display, draw=True)
        
        if blocks:
            block = blocks[0]
            center_x = int(block['center'][0])
            center_y = int(block['center'][1])
            
            point_3d_camera = self.camera.pixel_to_3d(center_x, center_y, depth_image)
            
            if point_3d_camera is not None:
                point_3d_camera_mm = point_3d_camera * 1000.0
                
                point_3d_base = self.transform_camera_to_robot(point_3d_camera, robot_coords)
                
                if self.coordinate_validation_enabled and not self.validate_coordinate(point_3d_base):
                    self.logger.warning(f"坐标验证失败: {point_3d_base}")
                    cv2.putText(display, "COORDINATE VALIDATION FAILED", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    return False, None, display
                
                angle_camera = block.get('angle', 0.0)
                angle_base = self.transform_rotation_camera_to_robot(angle_camera, robot_coords)
                
                gripper_x = point_3d_base[0] + self.pump_offset_x + self.calibration_offset_x
                gripper_y = point_3d_base[1] + self.pump_offset_y + self.calibration_offset_y
                gripper_z = point_3d_base[2] + self.pump_offset_z + self.calibration_offset_z
                
                pose = {
                    'position': [gripper_x, gripper_y, gripper_z],
                    'rotation': angle_base,
                    'camera_position': point_3d_camera_mm.tolist(),
                    'camera_rotation': angle_camera,
                    'robot_coords': robot_coords,
                    'size_valid': block.get('size_valid', True)
                }
                
                if abs(gripper_x) > 500 or abs(gripper_y) > 500 or abs(gripper_z) > 1000:
                    self.logger.warning(f"位置异常: X={gripper_x:.1f}, Y={gripper_y:.1f}, Z={gripper_z:.1f}，可能是检测错误")
                    cv2.putText(display, "ABNORMAL POSITION - Check detection", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    return False, None, display
                
                info_texts = [
                    f"{self.target_color.upper()} BLOCK DETECTED",
                    f"Robot Coords: X={robot_coords[0]:.1f} Y={robot_coords[1]:.1f} Z={robot_coords[2]:.1f}",
                    f"Camera: X={point_3d_camera_mm[0]:.1f} Y={point_3d_camera_mm[1]:.1f} Z={point_3d_camera_mm[2]:.1f} mm",
                    f"Base: X={gripper_x:.1f} Y={gripper_y:.1f} Z={gripper_z:.1f} mm",
                    f"Rotation: {angle_base:.1f} deg (Camera: {angle_camera:.1f} deg)",
                    f"Size Valid: {block.get('size_valid', True)}",
                    f"Press 's' to approach"
                ]
                
                for i, text in enumerate(info_texts):
                    color = (0, 255, 0) if i == 0 else (255, 255, 0)
                    if i == 5 and not block.get('size_valid', True):
                        color = (0, 0, 255)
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
        靠近色块（使用正确的眼在手上坐标变换）
        
        Args:
            block_pose: 包含位置和旋转角度的字典
        """
        gripper_x, gripper_y, gripper_z = block_pose['position']
        rotation_angle = block_pose['rotation']
        
        self.logger.info(f"目标位置: X={gripper_x:.1f}, Y={gripper_y:.1f}, Z={gripper_z:.1f} mm, 旋转={rotation_angle:.1f}°")
        
        if abs(gripper_x) > 300 or abs(gripper_y) > 300:
            self.logger.error(f"目标位置超出安全范围: X={gripper_x:.1f}, Y={gripper_y:.1f}")
            return False
        
        target_rx = 180.0
        target_ry = 0.0
        target_rz = -90.0 + rotation_angle
        
        target_high = [gripper_x, gripper_y, 240.0, target_rx, target_ry, target_rz]
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"移动到目标上方失败: {result.message}")
            return False
        time.sleep(3)
        
        target_mid = [gripper_x, gripper_y, 120.0, target_rx, target_ry, target_rz]
        result = self.robot_arm.send_coords(target_mid, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"下降到接近高度失败: {result.message}")
            return False
        time.sleep(2)
        
        target_low = [gripper_x, gripper_y, 60.0, target_rx, target_ry, target_rz]
        result = self.robot_arm.send_coords(target_low, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"下降到抓取高度失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info("✓ 靠近完成")
        return True
    
    def return_to_home(self):
        """回到初始位置"""
        current = self.robot_arm.get_coords()
        if current:
            safe_pos = [current[0], current[1], 240.0, current[3], current[4], current[5]]
            self.robot_arm.send_coords(safe_pos, 30, mode=1)
            time.sleep(2)
        
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("✓ 回到初始位置")
            time.sleep(3)
            return True
        else:
            self.logger.error(f"回到初始位置失败: {result.message}")
            return False
    
    def run(self):
        """主循环"""
        self.logger.info(f"色块检测跟随程序已启动 - 目标颜色: {self.target_color}, 尺寸: {self.block_size}mm")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info("操作: 按's'键开始靠近, 按'q'或ESC键退出")
        
        cv2.namedWindow(f"Color Block Tracker - {self.target_color} (Eye-in-Hand)", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"Color Block Tracker - {self.target_color} (Eye-in-Hand)", 1000, 750)
        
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
                
                cv2.imshow(f"Color Block Tracker - {self.target_color} (Eye-in-Hand)", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    self.logger.info("用户退出")
                    break
                
                elif key == ord('s'):
                    if self.block_detected and self.block_pose is not None:
                        success = self.approach_block(self.block_pose)
                        if success:
                            time.sleep(1)
                            self.return_to_home()
                    else:
                        self.logger.warning("未检测到色块，无法靠近")
                
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            self.logger.info("程序被中断")
        finally:
            self.cleanup()
            self.logger.info("程序结束")


def main():
    parser = argparse.ArgumentParser(description="色块检测跟随程序 (D435眼在手上版本)")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--color", type=str, default="black", 
                       choices=["black", "red", "blue", "green", "yellow"],
                       help="目标颜色 (默认: black)")
    parser.add_argument("--size", type=float, default=40.0, 
                       help="色块边长 (毫米, 默认: 40)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM2", help="机械臂串口")
    parser.add_argument("--serial", type=str, default="152222070872",
                       help="D435相机序列号 (默认: 152222070872，用于机械臂抓取)")
    
    args = parser.parse_args()
    
    follower = ColorBlockFollowerD435EyeInHand(
        target_color=args.color,
        block_size=args.size,
        port=args.port,
        camera_serial=args.serial
    )
    
    follower.run()


if __name__ == "__main__":
    main()
