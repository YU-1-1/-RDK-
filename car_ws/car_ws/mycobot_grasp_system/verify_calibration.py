#!/usr/bin/env python3
"""
验证相机标定参数是否正确
通过已知距离的ArUco码来验证距离测量准确性
"""

import cv2
import numpy as np
import time
import argparse
import os

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.aruco_detector import ArucoDetector


def verify_calibration(camera_id: int = 0,
                       marker_id: int = 1,
                       marker_size: float = 30.0,
                       known_distance: float = None):
    """
    验证标定参数
    
    Args:
        known_distance: 已知的实际距离（mm），如果提供会计算误差
    """
    print("=" * 70)
    print("相机标定参数验证")
    print("=" * 70)
    
    # 加载配置
    config_manager = ConfigManager("config")
    
    if not config_manager.is_calibrated():
        print("❌ 错误: 系统未标定!")
        return False
    
    camera_matrix = config_manager.get_camera_matrix()
    dist_coeffs = config_manager.get_dist_coeffs()
    
    print("\n当前标定参数:")
    print(f"相机矩阵:\n{camera_matrix}")
    print(f"畸变系数: {dist_coeffs.flatten()}")
    
    # 提取焦距
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    
    print(f"\n焦距: fx={fx:.2f}, fy={fy:.2f}")
    print(f"主点: cx={cx:.2f}, cy={cy:.2f}")
    
    # 创建检测器
    detector = ArucoDetector(
        dictionary_name="DICT_6X6_250",
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs
    )
    
    # 打开相机
    print(f"\n打开相机 (ID: {camera_id})...")
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print("❌ 无法打开相机")
        return False
    
    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"分辨率: {actual_width}x{actual_height}")
    
    # 创建窗口
    window_name = "Calibration Verification"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    
    print("\n" + "=" * 70)
    print("验证方法:")
    print("  1. 将ArUco码放在已知距离处（如100mm、200mm、300mm）")
    print("  2. 观察检测到的距离值")
    print("  3. 如果检测值与实际值差异大，说明标定参数有问题")
    print("\n  按 'q' 退出")
    print("  按 's' 保存当前测量")
    print("=" * 70)
    
    measurements = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            display = frame.copy()
            
            # 检测ArUco码
            # 注意：marker_size 单位是毫米，需要转换为米
            marker_sizes = {marker_id: marker_size / 1000.0}
            markers = detector.detect_and_estimate_pose(display, marker_sizes, draw=True)
            
            # 查找目标marker
            target_marker = None
            for marker in markers:
                if marker.id == marker_id:
                    target_marker = marker
                    break
            
            if target_marker is not None and target_marker.tvec is not None:
                tvec = target_marker.tvec
                
                # 计算距离
                distance = np.linalg.norm(tvec) * 1000  # mm
                z_distance = tvec[2] * 1000  # Z方向距离（通常是最准确的）
                
                # 显示信息
                info_texts = [
                    f"Marker ID: {marker_id}",
                    f"Distance: {distance:.1f} mm",
                    f"Z distance: {z_distance:.1f} mm",
                    f"Position: ({tvec[0]*1000:.1f}, {tvec[1]*1000:.1f}, {tvec[2]*1000:.1f}) mm"
                ]
                
                if known_distance is not None:
                    error = abs(distance - known_distance)
                    error_percent = (error / known_distance) * 100
                    info_texts.append(f"Error: {error:.1f} mm ({error_percent:.1f}%)")
                
                y_offset = 30
                for text in info_texts:
                    cv2.putText(display, text, (10, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    y_offset += 25
                
                # 绘制坐标轴
                display = detector.draw_axis(display, target_marker, marker_size, axis_length=0.03)
                
                # 绘制marker框
                if target_marker.corners is not None:
                    corners = target_marker.corners.astype(int)
                    cv2.polylines(display, [corners], True, (0, 255, 0), 2)
            else:
                cv2.putText(display, "No marker detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # 显示画面
            cv2.imshow(window_name, display)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                if target_marker is not None and target_marker.tvec is not None:
                    measurement = {
                        'distance': float(np.linalg.norm(target_marker.tvec) * 1000),
                        'z_distance': float(target_marker.tvec[2] * 1000),
                        'tvec': target_marker.tvec.tolist(),
                        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
                    }
                    measurements.append(measurement)
                    print(f"\n保存测量: Distance={measurement['distance']:.1f} mm, "
                          f"Z={measurement['z_distance']:.1f} mm")
    
    except KeyboardInterrupt:
        print("\n程序被中断")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        if measurements:
            print("\n" + "=" * 70)
            print("测量记录:")
            for i, m in enumerate(measurements):
                print(f"  {i+1}. Distance: {m['distance']:.1f} mm, Z: {m['z_distance']:.1f} mm")
            print("=" * 70)
    
    return True


def estimate_correct_square_size(current_square_size: float, 
                                  measured_distance: float,
                                  actual_distance: float) -> float:
    """
    估算正确的棋盘格尺寸
    
    原理：如果标定时使用的square_size是实际值的K倍，
    那么计算出的焦距也是实际值的K倍，
    最终测量的距离也是实际值的K倍
    
    所以：correct_square_size = current_square_size * (actual_distance / measured_distance)
    """
    ratio = actual_distance / measured_distance
    correct_size = current_square_size * ratio
    return correct_size


def main():
    parser = argparse.ArgumentParser(description="验证相机标定参数")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--marker-id", type=int, default=1, help="ArUco Marker ID (默认: 1)")
    parser.add_argument("--marker-size", type=float, default=30.0, help="Marker边长 (毫米, 默认: 30)")
    parser.add_argument("--known-distance", type=float, default=None, 
                       help="已知的实际距离 (毫米)，用于计算误差")
    parser.add_argument("--current-square-size", type=float, default=25.0,
                       help="当前标定使用的棋盘格尺寸 (毫米, 默认: 25)")
    parser.add_argument("--measured-distance", type=float, default=None,
                       help="程序测量的距离 (毫米)")
    parser.add_argument("--actual-distance", type=float, default=None,
                       help="实际的真实距离 (毫米)")
    
    args = parser.parse_args()
    
    # 如果提供了测量值和实际值，计算正确的棋盘格尺寸
    if args.measured_distance is not None and args.actual_distance is not None:
        print("=" * 70)
        print("计算正确的棋盘格尺寸")
        print("=" * 70)
        print(f"当前使用的棋盘格尺寸: {args.current_square_size} mm")
        print(f"程序测量的距离: {args.measured_distance} mm")
        print(f"实际的真实距离: {args.actual_distance} mm")
        
        correct_size = estimate_correct_square_size(
            args.current_square_size,
            args.measured_distance,
            args.actual_distance
        )
        
        print(f"\n估算的正确棋盘格尺寸: {correct_size:.2f} mm")
        print("\n建议:")
        print(f"  重新运行相机标定，使用 --square-size {correct_size:.1f}")
        print("=" * 70)
        return
    
    # 否则运行验证程序
    verify_calibration(
        camera_id=args.camera,
        marker_id=args.marker_id,
        marker_size=args.marker_size,
        known_distance=args.known_distance
    )


if __name__ == "__main__":
    main()
