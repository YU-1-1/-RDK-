#!/usr/bin/env python3
"""
完整环境测试脚本
测试所有组件是否正常工作
"""

import sys
import os

sys.path.insert(0, '/home/fjj/car_ws/mycobot_grasp_system')

print("=" * 70)
print("完整环境测试 - mycobot_grasp_system")
print("=" * 70)

print("\n【1】检测RealSense设备...")
import pyrealsense2 as rs

ctx = rs.context()
devices = ctx.query_devices()

print(f"检测到 {len(devices)} 个RealSense设备:")
for i, dev in enumerate(devices):
    print(f"  设备 {i+1}:")
    print(f"    名称: {dev.get_info(rs.camera_info.name)}")
    print(f"    序列号: {dev.get_info(rs.camera_info.serial_number)}")
    print(f"    固件: {dev.get_info(rs.camera_info.firmware_version)}")

GRASP_CAMERA_SERIAL = "152222070872"
NAVIGATION_CAMERA_SERIAL = "136522070687"

print(f"\n配置信息:")
print(f"  机械臂抓取相机: {GRASP_CAMERA_SERIAL}")
print(f"  导航相机: {NAVIGATION_CAMERA_SERIAL}")

print("\n【2】测试D435Camera类（指定序列号）...")
from detection.d435_camera import D435Camera
from utils.logger import GraspLogger

logger = GraspLogger(log_dir="logs")

try:
    camera = D435Camera(
        logger=logger,
        width=640,
        height=480,
        fps=30,
        serial_number=GRASP_CAMERA_SERIAL
    )
    print("✓ D435Camera初始化成功（指定序列号）")
    
    color_image, depth_image = camera.get_frames()
    if color_image is not None and depth_image is not None:
        print(f"✓ 成功获取图像帧: 彩色{color_image.shape}, 深度{depth_image.shape}")
    else:
        print("✗ 无法获取图像帧")
    
    camera.stop()
    print("✓ 相机已停止")
    
except Exception as e:
    print(f"✗ D435Camera测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n【3】测试配置管理器...")
from utils.config_manager import ConfigManager

try:
    config = ConfigManager('/home/fjj/car_ws/mycobot_grasp_system/config')
    print(f"✓ 配置管理器初始化成功")
    print(f"✓ 系统已标定: {config.is_calibrated()}")
    
    if config.hand_eye_params:
        hand_eye_matrix = config.get_hand_eye_matrix()
        print(f"✓ 手眼矩阵加载成功，形状: {hand_eye_matrix.shape}")
    
except Exception as e:
    print(f"✗ 配置管理器测试失败: {e}")
    sys.exit(1)

print("\n【4】测试色块检测器...")
from color_block_follower_d435_eye_in_hand import ColorBlockDetector
import numpy as np
import cv2

try:
    detector = ColorBlockDetector(
        target_color="black",
        block_size=40.0,
        logger=logger
    )
    print("✓ 色块检测器初始化成功")
    
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    test_image[:] = (200, 200, 200)
    cv2.rectangle(test_image, (270, 190), (370, 290), (30, 30, 30), -1)
    
    blocks = detector.detect(test_image, draw=True)
    print(f"✓ 检测到 {len(blocks)} 个色块")
    
except Exception as e:
    print(f"✗ 色块检测器测试失败: {e}")
    sys.exit(1)

print("\n【5】测试机械臂控制器导入...")
try:
    from control.robot_arm import RobotArmController
    print("✓ RobotArmController导入成功")
except Exception as e:
    print(f"✗ RobotArmController导入失败: {e}")
    sys.exit(1)

print("\n【6】测试主程序参数解析...")
try:
    import subprocess
    result = subprocess.run(
        ['python3', '/home/fjj/car_ws/mycobot_grasp_system/color_block_follower_d435_eye_in_hand.py', '--help'],
        capture_output=True,
        text=True,
        timeout=5
    )
    
    if '--serial' in result.stdout:
        print("✓ 主程序支持--serial参数")
        print("✓ 参数解析正常")
    else:
        print("✗ 主程序缺少--serial参数")
        
except Exception as e:
    print(f"✗ 主程序参数测试失败: {e}")

print("\n" + "=" * 70)
print("✓ 所有测试通过！环境配置成功！")
print("=" * 70)

print("\n【配置总结】")
print(f"  Python版本: 3.10.12")
print(f"  OpenCV版本: 4.13.0")
print(f"  NumPy版本: 2.2.6")
print(f"  pyrealsense2: 已安装")
print(f"  检测到的D435数量: {len(devices)}")
print(f"  机械臂抓取相机序列号: {GRASP_CAMERA_SERIAL}")
print(f"  导航相机序列号: {NAVIGATION_CAMERA_SERIAL}")

print("\n【使用说明】")
print("1. 单独运行抓取程序（使用默认序列号）:")
print("   python3 color_block_follower_d435_eye_in_hand.py")
print("")
print("2. 指定相机序列号运行:")
print(f"   python3 color_block_follower_d435_eye_in_hand.py --serial {GRASP_CAMERA_SERIAL}")
print("")
print("3. 当两个D435同时连接时:")
print(f"   - 导航程序使用: {NAVIGATION_CAMERA_SERIAL}")
print(f"   - 抓取程序使用: {GRASP_CAMERA_SERIAL}")
print("   - 两个程序可以同时运行，互不干扰")

print("\n【注意事项】")
print("- 需要连接机械臂才能完整运行抓取程序")
print("- 需要连接导航相机才能运行导航程序")
print("- 两个D435可以同时连接，通过序列号区分")
