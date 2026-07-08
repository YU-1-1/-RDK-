#!/usr/bin/env python3
"""
简单测试脚本 - 测试黑色物块检测和坐标变换
直接运行此脚本，不需要沙箱
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, '/home/mox22/nav2_ws/mycobot_grasp_system')

# 导入主程序
from color_block_follower_d435_eye_in_hand import main

if __name__ == "__main__":
    print("\n" + "="*80)
    print(" 机械臂抓取系统测试")
    print("="*80)
    print("\n测试说明:")
    print("  1. 请确保D435相机已连接")
    print("  2. 请确保机械臂已连接到 /dev/ttyACM2")
    print("  3. 将黑色物块放在距离机械臂末端约20cm处")
    print("  4. 观察检测到的距离是否正确")
    print("  5. 观察坐标变换是否正确")
    print("\n按 Ctrl+C 退出")
    print("="*80 + "\n")
    
    # 运行主程序
    main()
