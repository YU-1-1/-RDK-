#!/usr/bin/env python3
"""
手动保存D435手眼标定数据

使用方法:
1. 运行标定程序: python3 run_d435_calibration.py
2. 从终端复制输出的旋转矩阵和平移向量
3. 粘贴到本文件中的相应位置
4. 运行本文件: python3 save_d435_manual_calibration.py
"""

import numpy as np
import os

print("=" * 70)
print("D435手眼标定参数手动保存工具")
print("=" * 70)

# ============================================================
# 请将从标定程序终端输出的参数复制到下面
# ============================================================

# 旋转矩阵 (从终端复制)
rotation_matrix = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])

# 平移向量 (从终端复制，单位: mm)
translation_vector = np.array([
    0.0,
    0.0,
    0.0
])

# ============================================================
# 保存参数
# ============================================================

config_dir = "config"
os.makedirs(config_dir, exist_ok=True)
filepath = os.path.join(config_dir, "hand_eye_params.npz")

print(f"\n保存路径: {filepath}")
print("\n【旋转矩阵】:")
print(rotation_matrix)
print("\n【平移向量 (mm)】:")
print(translation_vector)

try:
    np.savez(filepath,
             rotation_matrix=rotation_matrix,
             translation_vector=translation_vector)
    
    print("\n✓ 手眼标定数据已保存成功!")
    
    print("\n【验证加载】:")
    data = np.load(filepath)
    print("加载的旋转矩阵形状:", data['rotation_matrix'].shape)
    print("加载的平移向量形状:", data['translation_vector'].shape)
    
    T = np.eye(4)
    T[:3, :3] = data['rotation_matrix']
    T[:3, 3] = data['translation_vector']
    print("\n【4x4变换矩阵 T_cam2gripper】:")
    print(T)
    
    print("\n" + "=" * 70)
    print("保存完成！现在可以运行抓取程序了:")
    print("  python3 color_block_follower_d435.py  # 色块检测")
    print("  python3 yolo_follower_d435.py         # YOLO检测")
    print("=" * 70)
    
except Exception as e:
    print(f"\n✗ 保存失败: {e}")
    print("\n请检查:")
    print("  1. 旋转矩阵和平移向量是否正确复制")
    print("  2. 数组格式是否正确")
    print("  3. 是否有权限写入config目录")
