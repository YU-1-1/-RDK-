#!/usr/bin/env python3
"""
测试指定序列号的D435相机
"""

import sys
sys.path.insert(0, '/home/fjj/car_ws/mycobot_grasp_system')

from detection.d435_camera import D435Camera
from utils.logger import GraspLogger

print("=" * 60)
print("测试指定序列号的D435相机")
print("=" * 60)

logger = GraspLogger()

GRASP_CAMERA_SERIAL = "152222070872"
NAVIGATION_CAMERA_SERIAL = "136522070687"

print(f"\n机械臂抓取相机序列号: {GRASP_CAMERA_SERIAL}")
print(f"导航相机序列号: {NAVIGATION_CAMERA_SERIAL}")

print(f"\n正在测试机械臂抓取相机 (序列号: {GRASP_CAMERA_SERIAL})...")
try:
    camera = D435Camera(
        logger=logger,
        width=640,
        height=480,
        fps=30,
        serial_number=GRASP_CAMERA_SERIAL
    )
    
    print("✓ 相机初始化成功！")
    
    print("\n获取相机内参...")
    camera_matrix = camera.get_camera_matrix()
    dist_coeffs = camera.get_dist_coeffs()
    
    print("相机内参矩阵:")
    print(camera_matrix)
    print("\n畸变系数:")
    print(dist_coeffs)
    
    print("\n尝试获取图像帧...")
    color_image, depth_image = camera.get_frames()
    
    if color_image is not None and depth_image is not None:
        print(f"✓ 成功获取图像帧")
        print(f"  彩色图像尺寸: {color_image.shape}")
        print(f"  深度图像尺寸: {depth_image.shape}")
    else:
        print("✗ 无法获取图像帧")
    
    camera.stop()
    print("\n✓ 相机已停止")
    
except Exception as e:
    print(f"✗ 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
print("\n使用说明:")
print(f"  1. 机械臂抓取程序默认使用序列号: {GRASP_CAMERA_SERIAL}")
print(f"  2. 导航程序使用序列号: {NAVIGATION_CAMERA_SERIAL}")
print("  3. 当两个D435同时连接时，程序会自动选择指定的设备")
print("\n运行抓取程序:")
print(f"  python3 color_block_follower_d435_eye_in_hand.py --serial {GRASP_CAMERA_SERIAL}")
