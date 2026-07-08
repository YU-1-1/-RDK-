#!/usr/bin/env python3
"""
环境配置测试脚本
测试所有必要的依赖和模块是否正确安装
"""

import sys
import os

print("=" * 60)
print("环境配置测试")
print("=" * 60)

print("\n1. 测试Python版本...")
print(f"   Python版本: {sys.version}")

print("\n2. 测试基础库导入...")
try:
    import cv2
    print(f"   ✓ OpenCV版本: {cv2.__version__}")
except ImportError as e:
    print(f"   ✗ OpenCV导入失败: {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"   ✓ NumPy版本: {np.__version__}")
except ImportError as e:
    print(f"   ✗ NumPy导入失败: {e}")
    sys.exit(1)

try:
    import yaml
    print(f"   ✓ PyYAML导入成功")
except ImportError as e:
    print(f"   ✗ PyYAML导入失败: {e}")
    sys.exit(1)

try:
    import scipy
    print(f"   ✓ SciPy版本: {scipy.__version__}")
except ImportError as e:
    print(f"   ✗ SciPy导入失败: {e}")
    sys.exit(1)

print("\n3. 测试RealSense库导入...")
try:
    import pyrealsense2 as rs
    print(f"   ✓ pyrealsense2导入成功")
except ImportError as e:
    print(f"   ✗ pyrealsense2导入失败: {e}")
    sys.exit(1)

print("\n4. 测试项目模块导入...")
sys.path.insert(0, '/home/fjj/car_ws/mycobot_grasp_system')

try:
    from utils.config_manager import ConfigManager
    print("   ✓ ConfigManager导入成功")
except ImportError as e:
    print(f"   ✗ ConfigManager导入失败: {e}")
    sys.exit(1)

try:
    from detection.d435_camera import D435Camera
    print("   ✓ D435Camera导入成功")
except ImportError as e:
    print(f"   ✗ D435Camera导入失败: {e}")
    sys.exit(1)

try:
    from control.robot_arm import RobotArmController
    print("   ✓ RobotArmController导入成功")
except ImportError as e:
    print(f"   ✗ RobotArmController导入失败: {e}")
    sys.exit(1)

try:
    from utils.logger import GraspLogger
    print("   ✓ GraspLogger导入成功")
except ImportError as e:
    print(f"   ✗ GraspLogger导入失败: {e}")
    sys.exit(1)

print("\n5. 测试配置文件加载...")
try:
    config = ConfigManager('/home/fjj/car_ws/mycobot_grasp_system/config')
    print(f"   ✓ 配置管理器初始化成功")
    print(f"   ✓ 系统已标定: {config.is_calibrated()}")
    if config.hand_eye_params:
        print("   ✓ 手眼标定参数加载成功")
        hand_eye_matrix = config.get_hand_eye_matrix()
        print(f"   ✓ 手眼矩阵形状: {hand_eye_matrix.shape}")
except Exception as e:
    print(f"   ✗ 配置加载失败: {e}")
    sys.exit(1)

print("\n6. 测试OpenCV功能...")
try:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img = cv2.circle(img, (50, 50), 30, (0, 255, 0), -1)
    print("   ✓ OpenCV基本功能正常")
except Exception as e:
    print(f"   ✗ OpenCV功能测试失败: {e}")
    sys.exit(1)

print("\n7. 测试NumPy功能...")
try:
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5, 6], [7, 8]])
    c = np.dot(a, b)
    print("   ✓ NumPy矩阵运算正常")
except Exception as e:
    print(f"   ✗ NumPy功能测试失败: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ 所有测试通过！环境配置成功！")
print("=" * 60)
print("\n注意:")
print("  - RealSense相机未连接，需要连接相机才能运行完整程序")
print("  - 机械臂未连接，需要连接机械臂才能运行完整程序")
print("  - 环境配置已完成，可以正常运行程序")
