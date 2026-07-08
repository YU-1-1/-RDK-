#!/usr/bin/env python3
"""手动保存手眼标定数据"""

import numpy as np
import os

# 手动输入的标定数据（从日志中提取）
# 2026-04-27 09:58:51 的标定结果
rotation_matrix = np.array([
    [ 6.77536393e-01,  7.35394520e-01,  1.18040612e-02],
    [-7.35489140e-01,  6.77440245e-01,  1.14210303e-02],
    [ 4.02416988e-04, -1.64199225e-02,  9.99865103e-01]
])

# 平移向量需要flatten成一维
translation_vector = np.array([
    27.74613394,
    -33.12314072,
    12.89258936
])

# 保存路径
config_dir = "config"
os.makedirs(config_dir, exist_ok=True)
filepath = os.path.join(config_dir, "hand_eye_params.npz")

# 保存数据
np.savez(filepath,
         rotation_matrix=rotation_matrix,
         translation_vector=translation_vector)

print("手眼标定数据已手动保存!")
print(f"保存位置: {filepath}")
print()
print("旋转矩阵形状:", rotation_matrix.shape)
print("平移向量形状:", translation_vector.shape)
print()
print("旋转矩阵:")
print(rotation_matrix)
print()
print("平移向量 (mm):")
print(translation_vector)
print()

# 验证可以正确加载
data = np.load(filepath)
print("验证加载成功!")
print("加载的旋转矩阵形状:", data['rotation_matrix'].shape)
print("加载的平移向量形状:", data['translation_vector'].shape)

# 计算变换矩阵
T = np.eye(4)
T[:3, :3] = data['rotation_matrix']
T[:3, 3] = data['translation_vector']
print()
print("4x4变换矩阵:")
print(T)
