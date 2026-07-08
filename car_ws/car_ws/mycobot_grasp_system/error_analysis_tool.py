#!/usr/bin/env python3
"""
误差分析和补偿工具
用于分析手眼标定误差、测定魔法数字、优化抓取精度
"""

import cv2
import numpy as np
import time
import sys
import os

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.d435_camera import D435Camera
from control.robot_arm import RobotArmController
from utils.logger import GraspLogger


class ErrorAnalyzer:
    def __init__(self):
        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager("config")
        
        if not self.config_manager.is_calibrated():
            self.logger.error("系统未标定!")
            sys.exit(1)
        
        self.hand_eye_matrix = self.config_manager.get_hand_eye_matrix()
        self.camera = D435Camera(logger=self.logger, width=640, height=480, fps=30)
        self.robot_arm = RobotArmController("/dev/ttyACM2", 115200, self.logger)
        
        result = self.robot_arm.connect()
        if result.status.value != "success":
            self.logger.error(f"机械臂连接失败: {result.message}")
            self.camera.stop()
            sys.exit(1)
        
        self.test_results = []
    
    def analyze_hand_eye_quality(self):
        """分析手眼标定质量"""
        print("\n" + "="*80)
        print("【手眼标定质量分析】")
        print("="*80)
        
        R = self.hand_eye_matrix[:3, :3]
        t = self.hand_eye_matrix[:3, 3]
        
        print("\n【旋转矩阵分析】:")
        det = np.linalg.det(R)
        print(f"  行列式: {det:.6f} (理想值: 1.0)")
        print(f"  误差: {abs(det - 1.0):.6f}")
        
        R_RT = R @ R.T
        orthogonality_error = np.linalg.norm(R_RT - np.eye(3))
        print(f"  正交性误差: {orthogonality_error:.6f} (理想值: 0.0)")
        
        print("\n【平移向量分析】:")
        print(f"  X = {t[0]:.3f} mm")
        print(f"  Y = {t[1]:.3f} mm")
        print(f"  Z = {t[2]:.3f} mm")
        print(f"  总距离 = {np.linalg.norm(t):.3f} mm")
        
        print("\n【质量评估】:")
        if abs(det - 1.0) < 0.01 and orthogonality_error < 0.01:
            print("  ✅ 旋转矩阵质量良好")
        else:
            print("  ⚠️  旋转矩阵存在误差，建议重新标定")
        
        return {
            'determinant': det,
            'orthogonality_error': orthogonality_error,
            'translation': t
        }
    
    def measure_systematic_error(self, num_tests=10):
        """测量系统性误差"""
        print("\n" + "="*80)
        print("【系统性误差测量】")
        print("="*80)
        print(f"\n将进行 {num_tests} 次测量，请保持物体位置不变")
        print("按任意键开始测量...")
        
        cv2.namedWindow("Error Measurement", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Error Measurement", 800, 600)
        
        input("按回车键继续...")
        
        errors = []
        
        for i in range(num_tests):
            print(f"\n测量 {i+1}/{num_tests}...")
            
            color_image, depth_image = self.camera.get_frames()
            if color_image is None or depth_image is None:
                continue
            
            robot_coords = self.robot_arm.get_coords()
            if robot_coords is None:
                continue
            
            gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
            kernel = np.ones((5, 5), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                
                if 500 < area < 15000:
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        cx = M["m10"] / M["m00"]
                        cy = M["m01"] / M["m00"]
                        
                        point_3d = self.camera.pixel_to_3d(int(cx), int(cy), depth_image)
                        
                        if point_3d is not None:
                            point_3d_mm = point_3d * 1000.0
                            
                            T_base_to_flange = self.get_robot_pose_matrix(robot_coords)
                            T_base_to_camera = T_base_to_flange @ self.hand_eye_matrix
                            
                            point_camera_homogeneous = np.append(point_3d_mm, 1.0)
                            point_base = (T_base_to_camera @ point_camera_homogeneous)[:3]
                            
                            errors.append({
                                'camera_position': point_3d_mm,
                                'robot_coords': robot_coords,
                                'base_position': point_base
                            })
                            
                            print(f"  相机位置: [{point_3d_mm[0]:.1f}, {point_3d_mm[1]:.1f}, {point_3d_mm[2]:.1f}] mm")
                            print(f"  基座位置: [{point_base[0]:.1f}, {point_base[1]:.1f}, {point_base[2]:.1f}] mm")
            
            display = color_image.copy()
            cv2.putText(display, f"Measurement {i+1}/{num_tests}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Error Measurement", display)
            cv2.waitKey(500)
        
        cv2.destroyAllWindows()
        
        if len(errors) >= 3:
            print("\n【误差统计】:")
            
            camera_positions = np.array([e['camera_position'] for e in errors])
            base_positions = np.array([e['base_position'] for e in errors])
            
            camera_mean = np.mean(camera_positions, axis=0)
            camera_std = np.std(camera_positions, axis=0)
            
            base_mean = np.mean(base_positions, axis=0)
            base_std = np.std(base_positions, axis=0)
            
            print(f"\n相机坐标系测量:")
            print(f"  平均位置: [{camera_mean[0]:.1f}, {camera_mean[1]:.1f}, {camera_mean[2]:.1f}] mm")
            print(f"  标准差: [{camera_std[0]:.1f}, {camera_std[1]:.1f}, {camera_std[2]:.1f}] mm")
            
            print(f"\n基座坐标系测量:")
            print(f"  平均位置: [{base_mean[0]:.1f}, {base_mean[1]:.1f}, {base_mean[2]:.1f}] mm")
            print(f"  标准差: [{base_std[0]:.1f}, {base_std[1]:.1f}, {base_std[2]:.1f}] mm")
            
            print(f"\n测量稳定性:")
            print(f"  相机坐标系稳定性: {np.mean(camera_std):.1f} mm")
            print(f"  基座坐标系稳定性: {np.mean(base_std):.1f} mm")
            
            return {
                'camera_mean': camera_mean,
                'camera_std': camera_std,
                'base_mean': base_mean,
                'base_std': base_std,
                'stability': np.mean(base_std)
            }
        
        return None
    
    def calibrate_magic_numbers(self):
        """测定魔法数字（吸盘偏移和标定补偿）"""
        print("\n" + "="*80)
        print("【魔法数字测定】")
        print("="*80)
        print("\n这个工具将帮助您测定:")
        print("  1. 吸盘偏移量 (pump_offset_x, pump_offset_y, pump_offset_z)")
        print("  2. 标定补偿偏移 (calibration_offset_x, calibration_offset_y, calibration_offset_z)")
        
        print("\n【步骤1：测定吸盘偏移量】")
        print("请测量吸盘中心相对于法兰中心的偏移:")
        print("  - 使用卡尺测量吸盘中心到法兰中心的距离")
        print("  - X轴：向右为正")
        print("  - Y轴：向前为正")
        print("  - Z轴：向下为正")
        
        pump_x = float(input("\n请输入吸盘X偏移 (mm, 默认15.0): ") or "15.0")
        pump_y = float(input("请输入吸盘Y偏移 (mm, 默认-55.0): ") or "-55.0")
        pump_z = float(input("请输入吸盘Z偏移 (mm, 默认0.0): ") or "0.0")
        
        print(f"\n吸盘偏移量: X={pump_x}, Y={pump_y}, Z={pump_z}")
        
        print("\n【步骤2：测定标定补偿偏移】")
        print("将进行多次抓取测试，计算平均误差")
        
        num_tests = int(input("\n请输入测试次数 (默认5): ") or "5")
        
        calibration_errors = []
        
        for i in range(num_tests):
            print(f"\n测试 {i+1}/{num_tests}")
            print("请将物体放在一个固定位置，然后手动移动机械臂到物体上方")
            
            input("准备好后按回车键继续...")
            
            robot_coords = self.robot_arm.get_coords()
            if robot_coords is None:
                print("无法获取机械臂坐标，跳过此测试")
                continue
            
            print(f"当前机械臂位置: {robot_coords[:3]}")
            
            print("请手动移动机械臂到物体正上方（吸盘中心对准物体中心）")
            input("对准后按回车键...")
            
            actual_coords = self.robot_arm.get_coords()
            if actual_coords is None:
                print("无法获取实际坐标，跳过此测试")
                continue
            
            error_x = actual_coords[0] - robot_coords[0]
            error_y = actual_coords[1] - robot_coords[1]
            error_z = actual_coords[2] - robot_coords[2]
            
            calibration_errors.append([error_x, error_y, error_z])
            
            print(f"误差: X={error_x:.1f}, Y={error_y:.1f}, Z={error_z:.1f} mm")
        
        if calibration_errors:
            errors = np.array(calibration_errors)
            mean_error = np.mean(errors, axis=0)
            std_error = np.std(errors, axis=0)
            
            print("\n【标定补偿偏移计算结果】:")
            print(f"平均误差: X={mean_error[0]:.1f}, Y={mean_error[1]:.1f}, Z={mean_error[2]:.1f} mm")
            print(f"误差标准差: X={std_error[0]:.1f}, Y={std_error[1]:.1f}, Z={std_error[2]:.1f} mm")
            
            print("\n【建议的魔法数字】:")
            print(f"pump_offset_x = {pump_x}")
            print(f"pump_offset_y = {pump_y}")
            print(f"pump_offset_z = {pump_z}")
            print(f"calibration_offset_x = {mean_error[0]:.1f}")
            print(f"calibration_offset_y = {mean_error[1]:.1f}")
            print(f"calibration_offset_z = {mean_error[2]:.1f}")
            
            return {
                'pump_offset': [pump_x, pump_y, pump_z],
                'calibration_offset': mean_error.tolist(),
                'error_std': std_error.tolist()
            }
        
        return None
    
    def get_robot_pose_matrix(self, coords):
        """将机械臂坐标转换为4x4齐次变换矩阵"""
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
    
    def cleanup(self):
        self.camera.stop()
        self.robot_arm.disconnect()
        cv2.destroyAllWindows()


def main():
    print("\n" + "="*80)
    print(" 机械臂抓取误差分析和补偿工具")
    print("="*80)
    
    analyzer = ErrorAnalyzer()
    
    try:
        # 1. 分析手眼标定质量
        quality = analyzer.analyze_hand_eye_quality()
        
        # 2. 测量系统性误差
        print("\n是否进行系统性误差测量？(y/n): ", end="")
        if input().lower() == 'y':
            systematic_error = analyzer.measure_systematic_error()
        
        # 3. 测定魔法数字
        print("\n是否进行魔法数字测定？(y/n): ", end="")
        if input().lower() == 'y':
            magic_numbers = analyzer.calibrate_magic_numbers()
        
        print("\n" + "="*80)
        print(" 分析完成")
        print("="*80)
        
        print("\n【下一步建议】:")
        print("1. 如果手眼标定质量不好，建议重新标定")
        print("2. 使用测定出的魔法数字更新代码")
        print("3. 进行多次测试验证效果")
        
    finally:
        analyzer.cleanup()


if __name__ == "__main__":
    main()
