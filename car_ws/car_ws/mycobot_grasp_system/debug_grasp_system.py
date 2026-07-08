#!/usr/bin/env python3
"""
机械臂抓取系统调试工具
用于检查手眼标定、坐标变换、单位一致性等问题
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


def print_separator(title):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def analyze_hand_eye_matrix(config_manager):
    """分析手眼标定矩阵"""
    print_separator("手眼标定矩阵分析")
    
    hand_eye_matrix = config_manager.get_hand_eye_matrix()
    if hand_eye_matrix is None:
        print("❌ 错误：无法加载手眼标定矩阵！")
        return None
    
    print("\n【手眼标定变换矩阵 T_flange_to_camera】:")
    print(hand_eye_matrix)
    
    R = hand_eye_matrix[:3, :3]
    t = hand_eye_matrix[:3, 3]
    
    print("\n【旋转矩阵 R】:")
    print(R)
    
    print("\n【平移向量 t (单位：mm)】:")
    print(f"  X = {t[0]:.3f} mm")
    print(f"  Y = {t[1]:.3f} mm")
    print(f"  Z = {t[2]:.3f} mm")
    print(f"  距离 = {np.linalg.norm(t):.3f} mm")
    
    print("\n【旋转矩阵验证】:")
    det = np.linalg.det(R)
    print(f"  行列式 = {det:.6f} (应该接近1.0)")
    
    R_RT = R @ R.T
    print(f"  R @ R.T = \n{R_RT}")
    print(f"  是否正交: {np.allclose(R_RT, np.eye(3))}")
    
    print("\n【测试点变换】:")
    test_point = np.array([0, 0, 0, 1])
    result = hand_eye_matrix @ test_point
    print(f"  相机原点 [0, 0, 0] -> 法兰坐标系: [{result[0]:.1f}, {result[1]:.1f}, {result[2]:.1f}] mm")
    
    test_point2 = np.array([0.1, 0, 0, 1])  # 相机X轴正方向10cm
    result2 = hand_eye_matrix @ test_point2
    print(f"  相机X轴10cm [0.1, 0, 0] -> 法兰坐标系: [{result2[0]:.1f}, {result2[1]:.1f}, {result2[2]:.1f}] mm")
    
    test_point3 = np.array([0, 0, 0.1, 1])  # 相机Z轴正方向10cm（前方）
    result3 = hand_eye_matrix @ test_point3
    print(f"  相机Z轴10cm [0, 0, 0.1] -> 法兰坐标系: [{result3[0]:.1f}, {result3[1]:.1f}, {result3[2]:.1f}] mm")
    
    return hand_eye_matrix


def analyze_d435_coordinate_system(camera):
    """分析D435相机坐标系"""
    print_separator("D435相机坐标系分析")
    
    print("\n【D435相机坐标系定义】:")
    print("  X轴：向右（图像水平方向）")
    print("  Y轴：向下（图像垂直方向）")
    print("  Z轴：向前（深度方向）")
    print("  原点：相机光心")
    
    print("\n【单位】:")
    print("  pixel_to_3d() 返回的单位：米 (m)")
    print("  深度值单位：米 (m)")
    
    print("\n【相机内参】:")
    camera_matrix = camera.get_camera_matrix()
    if camera_matrix is not None:
        print(f"  fx = {camera_matrix[0, 0]:.2f}")
        print(f"  fy = {camera_matrix[1, 1]:.2f}")
        print(f"  cx = {camera_matrix[0, 2]:.2f} (图像中心X)")
        print(f"  cy = {camera_matrix[1, 2]:.2f} (图像中心Y)")
    
    print("\n【深度比例】:")
    depth_scale = camera.get_depth_scale()
    print(f"  depth_scale = {depth_scale}")
    print(f"  含义：深度图原始值 × depth_scale = 实际深度（米）")
    
    print("\n【测试：图像中心点的3D坐标】:")
    color_image, depth_image = camera.get_frames()
    if color_image is not None and depth_image is not None:
        h, w = color_image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        point_3d = camera.pixel_to_3d(center_x, center_y, depth_image)
        if point_3d is not None:
            print(f"  图像中心 ({center_x}, {center_y})")
            print(f"  3D坐标（米）: X={point_3d[0]:.3f}, Y={point_3d[1]:.3f}, Z={point_3d[2]:.3f}")
            print(f"  3D坐标（毫米）: X={point_3d[0]*1000:.1f}, Y={point_3d[1]*1000:.1f}, Z={point_3d[2]*1000:.1f}")
        else:
            print("  ❌ 无法获取中心点深度")


def analyze_robot_coordinate_system(robot_arm):
    """分析机械臂坐标系"""
    print_separator("机械臂坐标系分析")
    
    coords = robot_arm.get_coords()
    if coords is None:
        print("❌ 错误：无法获取机械臂坐标！")
        return None
    
    print("\n【当前机械臂坐标】:")
    print(f"  X = {coords[0]:.1f} mm")
    print(f"  Y = {coords[1]:.1f} mm")
    print(f"  Z = {coords[2]:.1f} mm")
    print(f"  RX = {coords[3]:.1f} 度")
    print(f"  RY = {coords[4]:.1f} 度")
    print(f"  RZ = {coords[5]:.1f} 度")
    
    print("\n【单位】:")
    print("  位置坐标：毫米 (mm)")
    print("  旋转角度：度 (degree)")
    
    return coords


def test_coordinate_transformation(hand_eye_matrix, robot_coords):
    """测试坐标变换"""
    print_separator("坐标变换测试")
    
    print("\n【测试场景】:")
    print("  假设相机前方20cm处有一个物体")
    
    point_camera_m = np.array([0.0, 0.0, 0.2, 1.0])  # 相机坐标系，Z=0.2m（前方20cm）
    print(f"\n【相机坐标系中的点（单位：米）】:")
    print(f"  X = {point_camera_m[0]:.3f} m")
    print(f"  Y = {point_camera_m[1]:.3f} m")
    print(f"  Z = {point_camera_m[2]:.3f} m (前方20cm)")
    
    print("\n【单位转换问题】:")
    print("  ⚠️  手眼标定矩阵的单位是毫米")
    print("  ⚠️  D435返回的3D点单位是米")
    print("  ⚠️  需要先转换单位！")
    
    point_camera_mm = point_camera_m.copy()
    point_camera_mm[:3] *= 1000  # 转换为毫米
    print(f"\n【转换后的点（单位：毫米）】:")
    print(f"  X = {point_camera_mm[0]:.1f} mm")
    print(f"  Y = {point_camera_mm[1]:.1f} mm")
    print(f"  Z = {point_camera_mm[2]:.1f} mm")
    
    print("\n【方法1：直接使用手眼矩阵（错误）】:")
    result_wrong = hand_eye_matrix @ point_camera_m
    print(f"  结果: [{result_wrong[0]:.1f}, {result_wrong[1]:.1f}, {result_wrong[2]:.1f}]")
    print(f"  ❌ 错误！单位不一致，结果无意义")
    
    print("\n【方法2：先转换单位，再使用手眼矩阵（正确）】:")
    result_correct = hand_eye_matrix @ point_camera_mm
    print(f"  结果: [{result_correct[0]:.1f}, {result_correct[1]:.1f}, {result_correct[2]:.1f}] mm")
    print(f"  ✅ 正确！单位统一为毫米")
    
    print("\n【方法3：眼在手上需要当前机器人位姿】:")
    print("  ⚠️  眼在手上的系统，相机随机械臂移动！")
    print("  ⚠️  必须使用当前机器人位姿进行坐标变换！")
    
    T_base_to_flange = get_robot_pose_matrix(robot_coords)
    print(f"\n【当前机器人位姿矩阵 T_base_to_flange】:")
    print(T_base_to_flange)
    
    T_flange_to_camera = hand_eye_matrix
    T_base_to_camera = T_base_to_flange @ T_flange_to_camera
    
    print(f"\n【相机相对于基坐标系的变换矩阵 T_base_to_camera】:")
    print(T_base_to_camera)
    
    point_base = T_base_to_camera @ point_camera_mm
    print(f"\n【最终结果：基坐标系中的点】:")
    print(f"  X = {point_base[0]:.1f} mm")
    print(f"  Y = {point_base[1]:.1f} mm")
    print(f"  Z = {point_base[2]:.1f} mm")
    print(f"  ✅ 这是正确的坐标变换流程！")


def get_robot_pose_matrix(coords):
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


def test_black_block_detection(camera, target_distance_mm=200):
    """测试黑色物块检测"""
    print_separator("黑色物块检测测试")
    
    print(f"\n【测试目标】:")
    print(f"  颜色：黑色")
    print(f"  预期距离：约 {target_distance_mm} mm ({target_distance_mm/10:.0f} cm)")
    
    from color_block_follower_d435_eye_in_hand import ColorBlockDetector
    
    detector = ColorBlockDetector(
        target_color="black",
        block_size=40.0,
        logger=GraspLogger()
    )
    
    print("\n【检测参数】:")
    print(f"  最小面积: {detector.min_area} 像素")
    print(f"  最大面积: {detector.max_area} 像素")
    
    print("\n【开始检测...按 'q' 退出】:")
    
    cv2.namedWindow("Black Block Detection Test", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Black Block Detection Test", 1000, 750)
    
    detection_count = 0
    
    while True:
        color_image, depth_image = camera.get_frames()
        
        if color_image is None or depth_image is None:
            time.sleep(0.1)
            continue
        
        display = color_image.copy()
        
        blocks = detector.detect(display, draw=True)
        
        if blocks:
            detection_count += 1
            block = blocks[0]
            center_x = int(block['center'][0])
            center_y = int(block['center'][1])
            
            point_3d = camera.pixel_to_3d(center_x, center_y, depth_image)
            
            if point_3d is not None:
                depth_mm = point_3d[2] * 1000
                
                info_texts = [
                    f"BLACK BLOCK DETECTED #{detection_count}",
                    f"Pixel: ({center_x}, {center_y})",
                    f"Camera 3D (m): X={point_3d[0]:.3f} Y={point_3d[1]:.3f} Z={point_3d[2]:.3f}",
                    f"Camera 3D (mm): X={point_3d[0]*1000:.1f} Y={point_3d[1]*1000:.1f} Z={depth_mm:.1f}",
                    f"Distance: {depth_mm:.1f} mm ({depth_mm/10:.1f} cm)",
                    f"Expected: {target_distance_mm} mm ({target_distance_mm/10:.0f} cm)",
                    f"Error: {abs(depth_mm - target_distance_mm):.1f} mm",
                    f"Area: {block['area']:.0f} pixels",
                    f"Size Valid: {block.get('size_valid', 'N/A')}"
                ]
                
                for i, text in enumerate(info_texts):
                    color = (0, 255, 0) if i == 0 else (255, 255, 0)
                    cv2.putText(display, text, (10, 30 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.putText(display, "NO BLACK BLOCK DETECTED", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(display, "Adjust detection parameters or object position", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        cv2.imshow("Black Block Detection Test", display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()
    print(f"\n【检测统计】:")
    print(f"  检测次数: {detection_count}")


def main():
    print("\n" + "=" * 80)
    print(" 机械臂抓取系统调试工具")
    print("=" * 80)
    
    logger = GraspLogger(log_dir="logs")
    config_manager = ConfigManager("config")
    
    if not config_manager.is_calibrated():
        print("\n❌ 错误：系统未标定！")
        print("请先完成手眼标定：python3 run_d435_calibration.py")
        return
    
    print("\n【初始化相机...】")
    try:
        camera = D435Camera(logger=logger, width=640, height=480, fps=30)
        print("✅ 相机初始化成功")
    except Exception as e:
        print(f"❌ 相机初始化失败: {e}")
        return
    
    print("\n【连接机械臂...】")
    robot_arm = RobotArmController("/dev/ttyACM2", 115200, logger)
    result = robot_arm.connect()
    if result.status.value != "success":
        print(f"❌ 机械臂连接失败: {result.message}")
        camera.stop()
        return
    print("✅ 机械臂连接成功")
    
    try:
        hand_eye_matrix = analyze_hand_eye_matrix(config_manager)
        analyze_d435_coordinate_system(camera)
        robot_coords = analyze_robot_coordinate_system(robot_arm)
        
        if hand_eye_matrix is not None and robot_coords is not None:
            test_coordinate_transformation(hand_eye_matrix, robot_coords)
        
        print("\n" + "=" * 80)
        print(" 开始黑色物块检测测试")
        print("=" * 80)
        print("\n请将黑色物块放在距离机械臂末端约20cm处")
        print("按回车键继续...")
        input()
        
        test_black_block_detection(camera, target_distance_mm=200)
        
    finally:
        camera.stop()
        robot_arm.disconnect()
    
    print("\n" + "=" * 80)
    print(" 调试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
