#!/usr/bin/env python3
"""
手眼标定验证程序
通过将机械臂末端移动到ArUco码上方来验证标定精度
"""

import cv2
import numpy as np
import time
import argparse
import os

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from utils.coordinate_transform import CoordinateTransformer
from detection.aruco_detector import ArucoDetector
from control.robot_arm import RobotArmController


def verify_calibration(camera_id: int = 0,
                       marker_id: int = 1,
                       marker_size: float = 0.04,
                       port: str = "/dev/ttyACM0",
                       approach_height: float = 50.0):
    """
    验证手眼标定精度
    
    方法：
    1. 检测ArUco码位置
    2. 计算机械臂应该到达的位置（码上方approach_height处）
    3. 移动机械臂到该位置
    4. 观察机械臂末端是否对准ArUco码中心
    """
    
    print("=" * 60)
    print("手眼标定验证程序")
    print("=" * 60)
    
    # 加载配置
    config_manager = ConfigManager("config")
    
    if not config_manager.is_calibrated():
        print("❌ 错误: 系统未标定!")
        return
    
    print("\n1. 加载标定参数")
    print("-" * 40)
    
    # 显示相机内参
    camera_matrix = config_manager.get_camera_matrix()
    dist_coeffs = config_manager.get_dist_coeffs()
    print(f"✓ 相机内参已加载")
    print(f"  焦距: fx={camera_matrix[0,0]:.2f}, fy={camera_matrix[1,1]:.2f}")
    print(f"  主点: cx={camera_matrix[0,2]:.2f}, cy={camera_matrix[1,2]:.2f}")
    
    # 显示手眼矩阵
    hand_eye = config_manager.hand_eye_params
    if hand_eye:
        print(f"\n✓ 手眼标定已加载")
        print(f"  旋转矩阵:\n{hand_eye.rotation_matrix}")
        print(f"  平移向量: {hand_eye.translation_vector} mm")
        
        # 计算相机相对于末端的距离
        cam_distance = np.linalg.norm(hand_eye.translation_vector)
        print(f"  相机-末端距离: {cam_distance:.2f} mm")
        
        # 合理性检查
        if cam_distance < 10 or cam_distance > 200:
            print(f"  ⚠ 警告: 相机距离异常（正常范围10-200mm）")
    
    # 连接机械臂
    print("\n2. 连接机械臂")
    print("-" * 40)
    robot_arm = RobotArmController(port, 115200)
    result = robot_arm.connect()
    if result.status.value != "success":
        print(f"❌ 机械臂连接失败: {result.message}")
        return
    print("✓ 机械臂已连接")
    
    # 获取当前位置
    current_coords = robot_arm.get_coords()
    if current_coords:
        print(f"  当前位置: X={current_coords[0]:.1f} Y={current_coords[1]:.1f} Z={current_coords[2]:.1f}")
    
    # 打开相机
    print("\n3. 打开相机")
    print("-" * 40)
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("❌ 无法打开相机")
        robot_arm.disconnect()
        return
    print("✓ 相机已打开")
    
    # 创建检测器
    detector = ArucoDetector(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs
    )
    
    transformer = CoordinateTransformer()
    transformer.set_hand_eye_matrix(config_manager.get_hand_eye_matrix())
    
    # 创建窗口
    window_name = "Hand-Eye Verification"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1000, 750)
    
    print("\n4. 验证流程")
    print("-" * 40)
    print("请将ArUco码放在相机视野内")
    print("按 'v' 键开始验证（机械臂会移动到码上方）")
    print("按 'q' 键退出")
    print()
    
    marker_detected = False
    marker_cam_pos = None
    marker_base_pos = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        display = frame.copy()
        
        # 检测ArUco码
        markers = detector.detect_and_estimate_pose(
            display, {marker_id: marker_size}, draw=True
        )
        
        target_marker = None
        for marker in markers:
            if marker.id == marker_id:
                target_marker = marker
                break
        
        if target_marker and target_marker.tvec is not None:
            marker_detected = True
            marker_cam_pos = target_marker.tvec
            
            # 在画面上显示信息
            x, y, z = marker_cam_pos * 1000  # 转换为mm
            cv2.putText(display, f"Marker {marker_id} Detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, f"Cam: X={x:.1f} Y={y:.1f} Z={z:.1f} mm", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # 绘制坐标轴
            display = detector.draw_axis(display, target_marker, marker_size, 0.03)
            
            # 计算基座坐标系位置
            current_coords = robot_arm.get_coords()
            if current_coords:
                hand_eye_matrix = config_manager.get_hand_eye_matrix()
                # 转换单位为米
                hand_eye_matrix[0:3, 3] = hand_eye_matrix[0:3, 3] / 1000.0
                
                T_ee_to_base = transformer.create_transformation_matrix(
                    transformer.euler_to_rotation_matrix(
                        current_coords[3], current_coords[4], current_coords[5]
                    ),
                    np.array(current_coords[:3]) / 1000.0
                )
                
                T_cam_to_base = T_ee_to_base @ hand_eye_matrix
                marker_base_pos = transformer.transform_point(marker_cam_pos, T_cam_to_base)
                
                bx, by, bz = marker_base_pos * 1000
                cv2.putText(display, f"Base: X={bx:.1f} Y={by:.1f} Z={bz:.1f} mm", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # 显示目标位置
                tx, ty, tz = bx, by, bz + approach_height
                cv2.putText(display, f"Target: X={tx:.1f} Y={ty:.1f} Z={tz:.1f} mm", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        else:
            cv2.putText(display, "No Marker Detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow(window_name, display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n用户退出")
            break
        
        elif key == ord('v') and marker_detected and marker_base_pos is not None:
            print("\n" + "=" * 60)
            print("开始验证")
            print("=" * 60)
            
            # 计算目标位置（码上方approach_height处）
            target_pos = marker_base_pos * 1000  # 转换为mm
            target_pos[2] += approach_height  # 上方高度
            
            print(f"\n检测到的Marker位置（相机坐标系）:")
            print(f"  {marker_cam_pos * 1000} mm")
            
            print(f"\n转换后的Marker位置（基座坐标系）:")
            print(f"  {marker_base_pos * 1000} mm")
            
            print(f"\n机械臂目标位置（码上方{approach_height}mm）:")
            print(f"  X={target_pos[0]:.1f} Y={target_pos[1]:.1f} Z={target_pos[2]:.1f} mm")
            
            # 获取当前姿态
            current_coords = robot_arm.get_coords()
            if current_coords is None:
                print("❌ 无法获取当前坐标")
                continue
            
            # 构建目标坐标（保持当前姿态）
            target_coords = [
                float(target_pos[0]),
                float(target_pos[1]),
                float(target_pos[2]),
                float(current_coords[3]),
                float(current_coords[4]),
                float(current_coords[5])
            ]
            
            print(f"\n发送坐标: {target_coords}")
            print("机械臂移动中...")
            
            # 发送命令
            result = robot_arm.send_coords(target_coords, 30, mode=1)
            if result.status.value == "success":
                print("✓ 命令发送成功")
                print("等待3秒让机械臂到达...")
                time.sleep(3)
                
                # 检查实际到达位置
                actual_coords = robot_arm.get_coords()
                if actual_coords:
                    error = np.linalg.norm(np.array(actual_coords[:3]) - target_pos)
                    print(f"\n实际到达位置: {actual_coords[:3]}")
                    print(f"目标位置: {target_pos}")
                    print(f"位置误差: {error:.1f} mm")
                    
                    if error < 10:
                        print("✓ 精度良好（误差<10mm）")
                    elif error < 30:
                        print("⚠ 精度一般（误差10-30mm）")
                    else:
                        print("❌ 精度较差（误差>30mm）")
                        print("  建议重新进行手眼标定")
                
                print("\n观察机械臂末端是否对准ArUco码中心")
                print("如果偏差很大，说明手眼标定不准确")
                print("\n按任意键继续...")
                cv2.waitKey(0)
            else:
                print(f"❌ 命令发送失败: {result.message}")
    
    cap.release()
    cv2.destroyAllWindows()
    robot_arm.disconnect()
    
    print("\n" + "=" * 60)
    print("验证完成")
    print("=" * 60)


def simple_test(port: str = "/dev/ttyACM0"):
    """
    简单的手眼标定测试
    将机械臂移动到几个固定位置，观察坐标变化是否合理
    """
    print("=" * 60)
    print("简单手眼标定测试")
    print("=" * 60)
    
    # 连接机械臂
    robot_arm = RobotArmController(port, 115200)
    result = robot_arm.connect()
    if result.status.value != "success":
        print(f"❌ 连接失败: {result.message}")
        return
    
    print("✓ 机械臂已连接\n")
    
    # 先回到零位
    print("回到零位...")
    robot_arm.send_angles([0, 0, 0, 0, 0, 0], 30)
    time.sleep(3)
    
    # 获取当前位置作为参考
    start_coords = robot_arm.get_coords()
    if start_coords:
        print(f"起始位置: {start_coords}\n")
    
    # 测试位置列表（基于当前位置的小幅度移动）
    test_positions = []
    if start_coords:
        # 基于当前位置，向不同方向移动
        test_positions = [
            [start_coords[0], start_coords[1], start_coords[2], start_coords[3], start_coords[4], start_coords[5]],  # 原位
            [start_coords[0] + 50, start_coords[1], start_coords[2], start_coords[3], start_coords[4], start_coords[5]],  # X+50
            [start_coords[0] - 50, start_coords[1], start_coords[2], start_coords[3], start_coords[4], start_coords[5]],  # X-50
            [start_coords[0], start_coords[1] + 50, start_coords[2], start_coords[3], start_coords[4], start_coords[5]],  # Y+50
            [start_coords[0], start_coords[1] - 50, start_coords[2], start_coords[3], start_coords[4], start_coords[5]],  # Y-50
        ]
    else:
        # 如果获取不到坐标，使用绝对位置
        test_positions = [
            [200, 0, 300, -90, 0, 0],
            [250, 0, 300, -90, 0, 0],
            [150, 0, 300, -90, 0, 0],
            [200, 50, 300, -90, 0, 0],
            [200, -50, 300, -90, 0, 0],
        ]
    
    print("测试: 机械臂将依次移动（基于当前位置±50mm）")
    print("观察实际运动是否与预期一致\n")
    
    for i, pos in enumerate(test_positions):
        print(f"\n位置 {i+1}: {pos}")
        
        # 发送前获取位置
        before = robot_arm.get_coords()
        if before:
            print(f"  移动前: {before}")
        
        # 发送命令
        result = robot_arm.send_coords(pos, 30, mode=1)
        if result.status.value == "success":
            print("  ✓ 命令发送成功")
        else:
            print(f"  ❌ 命令发送失败: {result.message}")
            continue
        
        # 等待移动完成
        time.sleep(2)
        
        # 发送后获取位置
        after = robot_arm.get_coords()
        if after and before:
            movement = np.linalg.norm(np.array(after[:3]) - np.array(before[:3]))
            print(f"  移动后: {after}")
            print(f"  实际移动距离: {movement:.1f} mm")
            
            if movement < 5:
                print("  ⚠ 警告: 几乎没有移动！")
                print("  可能原因: 奇异点、超出工作空间、或机械臂未响应")
        
        time.sleep(1)
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
    robot_arm.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="手眼标定验证")
    parser.add_argument("--mode", type=str, choices=["verify", "simple"], default="verify",
                       help="验证模式: verify=完整验证, simple=简单测试")
    parser.add_argument("--camera", type=int, default=0, help="相机ID")
    parser.add_argument("--marker-id", type=int, default=1, help="ArUco码ID")
    parser.add_argument("--marker-size", type=float, default=40.0, help="码尺寸(mm)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="串口")
    parser.add_argument("--height", type=float, default=100.0, help="验证高度(mm)")
    
    args = parser.parse_args()
    
    if args.mode == "verify":
        verify_calibration(
            camera_id=args.camera,
            marker_id=args.marker_id,
            marker_size=args.marker_size / 1000.0,
            port=args.port,
            approach_height=args.height
        )
    else:
        simple_test(port=args.port)
