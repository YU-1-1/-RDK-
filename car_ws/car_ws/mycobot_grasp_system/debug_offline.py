#!/usr/bin/env python3
"""
离线调试工具 - 检查手眼标定矩阵和单位问题
不需要实际硬件连接
"""

import numpy as np
import os
from utils.config_manager import ConfigManager


def print_separator(title):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def analyze_hand_eye_matrix():
    """分析手眼标定矩阵"""
    print_separator("手眼标定矩阵分析")
    
    config_manager = ConfigManager("config")
    
    hand_eye_matrix = config_manager.get_hand_eye_matrix()
    if hand_eye_matrix is None:
        print("❌ 错误：无法加载手眼标定矩阵！")
        print("\n请检查文件是否存在：")
        print("  - config/hand_eye_params.npz")
        print("  - config/hand_eye_params_rgb.npz")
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
    print(f"  行列式 = {det:.6f} (应该接近1.0或-1.0)")
    
    R_RT = R @ R.T
    print(f"  R @ R.T = ")
    print(f"    [{R_RT[0, 0]:.6f}, {R_RT[0, 1]:.6f}, {R_RT[0, 2]:.6f}]")
    print(f"    [{R_RT[1, 0]:.6f}, {R_RT[1, 1]:.6f}, {R_RT[1, 2]:.6f}]")
    print(f"    [{R_RT[2, 0]:.6f}, {R_RT[2, 1]:.6f}, {R_RT[2, 2]:.6f}]")
    print(f"  是否正交: {np.allclose(R_RT, np.eye(3))}")
    
    print("\n【坐标系方向分析】:")
    print("  相机X轴在法兰坐标系中的方向: [{:.3f}, {:.3f}, {:.3f}]".format(R[0, 0], R[1, 0], R[2, 0]))
    print("  相机Y轴在法兰坐标系中的方向: [{:.3f}, {:.3f}, {:.3f}]".format(R[0, 1], R[1, 1], R[2, 1]))
    print("  相机Z轴在法兰坐标系中的方向: [{:.3f}, {:.3f}, {:.3f}]".format(R[0, 2], R[1, 2], R[2, 2]))
    
    print("\n【测试点变换】:")
    test_point = np.array([0, 0, 0, 1])
    result = hand_eye_matrix @ test_point
    print(f"  相机原点 [0, 0, 0] -> 法兰坐标系: [{result[0]:.1f}, {result[1]:.1f}, {result[2]:.1f}] mm")
    
    test_point2 = np.array([100, 0, 0, 1])  # 相机X轴正方向100mm
    result2 = hand_eye_matrix @ test_point2
    print(f"  相机X轴100mm [100, 0, 0] -> 法兰坐标系: [{result2[0]:.1f}, {result2[1]:.1f}, {result2[2]:.1f}] mm")
    
    test_point3 = np.array([0, 100, 0, 1])  # 相机Y轴正方向100mm
    result3 = hand_eye_matrix @ test_point3
    print(f"  相机Y轴100mm [0, 100, 0] -> 法兰坐标系: [{result3[0]:.1f}, {result3[1]:.1f}, {result3[2]:.1f}] mm")
    
    test_point4 = np.array([0, 0, 100, 1])  # 相机Z轴正方向100mm（前方）
    result4 = hand_eye_matrix @ test_point4
    print(f"  相机Z轴100mm [0, 0, 100] -> 法兰坐标系: [{result4[0]:.1f}, {result4[1]:.1f}, {result4[2]:.1f}] mm")
    
    return hand_eye_matrix


def test_unit_consistency():
    """测试单位一致性"""
    print_separator("单位一致性测试")
    
    print("\n【D435相机坐标系】:")
    print("  X轴：向右（图像水平方向）")
    print("  Y轴：向下（图像垂直方向）")
    print("  Z轴：向前（深度方向）")
    print("  单位：米 (m)")
    
    print("\n【手眼标定矩阵】:")
    print("  单位：毫米 (mm)")
    
    print("\n【机械臂坐标系】:")
    print("  单位：毫米 (mm)")
    
    print("\n【单位不一致问题】:")
    print("  ⚠️  D435返回的3D点单位是米")
    print("  ⚠️  手眼标定矩阵单位是毫米")
    print("  ⚠️  机械臂坐标单位是毫米")
    print("  ⚠️  必须先转换单位！")
    
    print("\n【正确的坐标变换流程】:")
    print("  1. 从D435获取3D点（单位：米）")
    print("  2. 转换单位：点 × 1000 = 点（单位：毫米）")
    print("  3. 使用手眼标定矩阵变换")
    print("  4. 获取当前机器人位姿")
    print("  5. 计算最终坐标")
    
    print("\n【示例】:")
    print("  假设相机前方20cm处有物体:")
    
    point_camera_m = np.array([0.0, 0.0, 0.2, 1.0])
    print(f"    相机坐标系（米）: {point_camera_m[:3]}")
    
    point_camera_mm = point_camera_m.copy()
    point_camera_mm[:3] *= 1000
    print(f"    相机坐标系（毫米）: {point_camera_mm[:3]}")
    
    config_manager = ConfigManager("config")
    hand_eye_matrix = config_manager.get_hand_eye_matrix()
    
    if hand_eye_matrix is not None:
        point_flange = hand_eye_matrix @ point_camera_mm
        print(f"    法兰坐标系（毫米）: {point_flange[:3]}")
        
        print("\n  假设当前机器人位姿: [120, 60, 222, -120, 0, -90]")
        robot_coords = [120, 60, 222, -120, 0, -90]
        
        T_base_to_flange = get_robot_pose_matrix(robot_coords)
        T_flange_to_camera = hand_eye_matrix
        T_base_to_camera = T_base_to_flange @ T_flange_to_camera
        
        point_base = T_base_to_camera @ point_camera_mm
        print(f"    基坐标系（毫米）: {point_base[:3]}")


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


def check_calibration_files():
    """检查标定文件"""
    print_separator("标定文件检查")
    
    config_dir = "config"
    files = [
        "hand_eye_params.npz",
        "hand_eye_params_rgb.npz",
        "camera_params.npz",
        "d435_camera_params.npz",
        "items_config.yaml"
    ]
    
    print("\n【标定文件状态】:")
    for file in files:
        filepath = os.path.join(config_dir, file)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            print(f"  ✅ {file} ({size} bytes)")
        else:
            print(f"  ❌ {file} (不存在)")
    
    print("\n【加载手眼标定参数】:")
    config_manager = ConfigManager("config")
    
    if config_manager.hand_eye_params is not None:
        print("  ✅ 手眼标定参数已加载")
        print(f"    旋转矩阵形状: {config_manager.hand_eye_params.rotation_matrix.shape}")
        print(f"    平移向量形状: {config_manager.hand_eye_params.translation_vector.shape}")
    else:
        print("  ❌ 手眼标定参数未加载")
    
    if config_manager.camera_params is not None:
        print("  ✅ 相机参数已加载")
        print(f"    相机矩阵形状: {config_manager.camera_params.camera_matrix.shape}")
        print(f"    畸变系数形状: {config_manager.camera_params.dist_coeffs.shape}")
    else:
        print("  ❌ 相机参数未加载")


def main():
    print("\n" + "=" * 80)
    print(" 离线调试工具 - 手眼标定矩阵分析")
    print("=" * 80)
    
    check_calibration_files()
    hand_eye_matrix = analyze_hand_eye_matrix()
    test_unit_consistency()
    
    print("\n" + "=" * 80)
    print(" 分析完成")
    print("=" * 80)
    
    print("\n【关键发现】:")
    print("  1. D435相机返回的3D点单位是米")
    print("  2. 手眼标定矩阵单位是毫米")
    print("  3. 机械臂坐标单位是毫米")
    print("  4. 必须先转换单位再进行坐标变换")
    print("  5. 眼在手上系统必须使用当前机器人位姿")
    
    print("\n【下一步】:")
    print("  1. 连接相机和机械臂")
    print("  2. 运行 debug_grasp_system.py 进行实际测试")
    print("  3. 修正 color_block_follower_d435_eye_in_hand.py 中的单位问题")


if __name__ == "__main__":
    main()
