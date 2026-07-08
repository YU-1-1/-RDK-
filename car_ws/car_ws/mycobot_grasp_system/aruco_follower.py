#!/usr/bin/env python3
"""
ArUco码跟随程序 - 参考官方例程实现
关键改进：
1. 使用官方推荐的初始位置坐标
2. 使用send_coords进行坐标控制
3. 保持固定的姿态角
4. 按's'键触发靠近动作，然后自动回到原位

重要：官方代码的核心思想是：
- 相机检测到的marker位置是相对于相机的偏移量
- 用这个偏移量去调整机械臂的位置（基准位置 - 偏移量）


此版本封存，用于rgb相机识别0号40mm
我们在180行加了修正，用于手眼标定误差
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys

# 设置Qt平台避免字体警告
os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.aruco_detector import ArucoDetector
from control.robot_arm import RobotArmController


class ArucoFollower:
    def __init__(self, 
                 camera_id: int = 0,
                 marker_id: int = 1,
                 marker_size: float = 30,  # mm
                 aruco_dict: str = "DICT_6X6_250",
                 port: str = "/dev/ttyACM0",
                 baudrate: int = 115200,
                 x_direction: int = 1,  # X方向系数：1或-1
                 y_direction: int = 1):  # Y方向系数：1或-1
        
        self.camera_id = camera_id
        self.marker_id = marker_id
        self.marker_size = marker_size
        self.x_direction = x_direction  # X方向调整
        self.y_direction = y_direction  # Y方向调整
        
        # 初始化配置管理器
        self.config_manager = ConfigManager("config")
        
        # 检查标定状态
        if not self.config_manager.is_calibrated():
            print("❌ 错误: 系统未标定!")
            print("请先完成相机标定和手眼标定:")
            print("  python3 run_calibration.py --mode both")
            sys.exit(1)
        
        # 创建检测器
        self.detector = ArucoDetector(
            dictionary_name=aruco_dict,
            camera_matrix=self.config_manager.get_camera_matrix(),
            dist_coeffs=self.config_manager.get_dist_coeffs()
        )
        
        # 连接机械臂
        print("连接机械臂...")
        self.robot_arm = RobotArmController(port, baudrate)
        result = self.robot_arm.connect()
        if result.status.value != "success":
            print(f"❌ 机械臂连接失败: {result.message}")
            sys.exit(1)
        print("✓ 机械臂已连接")
        
        # 参考官方代码的初始位置
        # 官方代码: [135.0, -65.5, 280.1, 178.99, 5.38, -179.9]
        self.home_coords = [210.0, 114.5, 222.2, -178.98, 10.06, -131.68]
        
        # 移动到初始位置
        print(f"移动到初始位置: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            print("✓ 初始位置命令已发送，等待到达...")
            time.sleep(3)
        else:
            print(f"⚠ 移动失败: {result.message}")
        
        # 记录当前位置
        current = self.robot_arm.get_coords()
        if current:
            print(f"✓ 当前位置: {current}")
        
        # 打开相机
        print("打开相机...")
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            print(f"❌ 无法打开相机 (ID: {camera_id})")
            self.robot_arm.disconnect()
            sys.exit(1)
        
        # 等待相机稳定
        for _ in range(10):
            ret, frame = self.cap.read()
            if ret:
                break
            time.sleep(0.1)
        
        if not ret:
            print("❌ 相机无法读取画面")
            self.cleanup()
            sys.exit(1)
        
        print(f"✓ 相机已就绪 ({frame.shape[1]}x{frame.shape[0]})")
        
        # 状态变量
        self.running = True
        self.marker_detected = False
        self.marker_offset = None  # [x, y, z] marker相对于相机的偏移 (mm)
        self.last_detection_time = time.time()
        
        # 偏移量（参考官方代码的 pump_x, pump_y）
        # 官方代码: pump_y = -55, pump_x = 15
        self.pump_x = 15   # X轴偏移（相机坐标Y -> 机械臂X）
        self.pump_y = -55  # Y轴偏移（相机坐标X -> 机械臂Y）
        
    def cleanup(self):
        """清理资源"""
        if hasattr(self, 'cap') and self.cap:
            self.cap.release()
        if hasattr(self, 'robot_arm'):
            # 回到初始位置
            print("\n回到初始位置...")
            self.robot_arm.send_coords(self.home_coords, 30, mode=1)
            time.sleep(2)
            self.robot_arm.disconnect()
        cv2.destroyAllWindows()
    
    def get_marker_offset(self, frame):
        """
        检测ArUco码并获取其相对于相机的偏移量
        
        参考官方代码：
        xyz = tvec[0, 0, :]  # [x, y, z] in meters
        xyz = [xyz[0]*1000+pump_y, xyz[1]*1000+pump_x, xyz[2]*1000]
        
        Returns:
            (success, offset, display_image)
            offset: [x, y, z] marker相对于相机的偏移 (mm)
        """
        display = frame.copy()
        
        # 检测ArUco码
        # 注意：marker_size 单位是毫米，需要转换为米
        marker_sizes = {self.marker_id: self.marker_size / 1000.0}
        markers = self.detector.detect_and_estimate_pose(
            display, marker_sizes, draw=True
        )
        
        # 查找目标marker
        target_marker = None
        for marker in markers:
            if marker.id == self.marker_id:
                target_marker = marker
                break
        
        if target_marker is not None and target_marker.tvec is not None:
            # tvec是相对于相机的位置 [x, y, z] in meters
            # 参考官方代码的转换方式
            tvec = target_marker.tvec
            
            # 官方代码: xyz[0]*1000+pump_y, xyz[1]*1000+pump_x
            # tvec[0] = 相机坐标X -> 机械臂Y（带偏移）
            # tvec[1] = 相机坐标Y -> 机械臂X（带偏移）
            # 注意：Y方向反了，所以将 tvec[0] 取反
            x = tvec[0] * 1000 + self.pump_y  # 相机X -> 机械臂Y的偏移（取反修正Y方向）
            y = tvec[1] * 1000 + self.pump_x  # 相机Y -> 机械臂X的偏移
            z = tvec[2] * 1000  # Z保持不变
            
            # 误差补偿：当相机末端和物品实际距离为0时，检测显示为x=-43, y=24
            # 所以需要加上这个偏移量来消除误差
            x_error_offset = -80.0  # X方向误差
            y_error_offset = 24.0   # Y方向误差
            x = x - x_error_offset  # 减去误差，使实际距离为0时显示为0
            y = y - y_error_offset
            
            offset = [x, y, z]
            
            # 安全检查：偏移量不能太大（说明检测有问题）
            if abs(x) > 500 or abs(y) > 500 or abs(z) > 1000:
                print(f"⚠ 偏移量异常: X={x:.1f}, Y={y:.1f}, Z={z:.1f}，可能是检测错误")
                cv2.putText(display, "ABNORMAL OFFSET - Check detection", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                return False, None, display
            
            # 显示信息
            info_texts = [
                f"ID: {self.marker_id} DETECTED",
                f"Offset: X={x:.1f} Y={y:.1f} Z={z:.1f} mm",
                f"Press 's' to approach"
            ]
            
            for i, text in enumerate(info_texts):
                color = (0, 255, 0) if i == 0 else (255, 255, 0)
                cv2.putText(display, text, (10, 30 + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            return True, offset, display
        
        # 未检测到
        cv2.putText(display, "NO TARGET - Press 's' when detected", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return False, None, display
    
    def approach_marker(self, marker_offset):
        """
        靠近ArUco码
        
        参考官方代码的实现：
        - 基准位置 coords[0] = [135.0, -65.5, 280.1, ...]
        - 目标位置 = [coords[0][0]-x, coords[0][1]-y, z, ...]
        
        Args:
            marker_offset: [x, y, z] marker相对于相机的偏移 (mm)
        """
        print("\n" + "=" * 60)
        print("开始靠近ArUco码")
        print("=" * 60)
        
        x, y, z = marker_offset
        print(f"Marker偏移: X={x:.1f}, Y={y:.1f}, Z={z:.1f} mm")
        print(f"基准位置: {self.home_coords}")
        print(f"方向系数: X={self.x_direction}, Y={self.y_direction}")
        
        # 参考官方代码的移动策略
        # 官方代码: [coords[0][0]-x, coords[0][1]-y, 240, ...]
        # 使用方向系数调整：如果方向反了，将系数改为-1
        
        target_x = self.home_coords[0] + self.x_direction * (-y)  # X方向可调
        target_y = self.home_coords[1] + self.y_direction * (-x)  # Y方向可调
        
        # 限制目标位置范围（安全检查）
        if abs(target_x) > 300 or abs(target_y) > 300:
            print(f"❌ 目标位置超出安全范围: X={target_x:.1f}, Y={target_y:.1f}")
            return False
        
        # 保持固定的姿态角（参考官方代码）
        target_rx = 179.0
        target_ry = 5.0
        target_rz = -180.0
        
        print(f"\n计算目标位置: X={target_x:.1f}, Y={target_y:.1f}")
        
        print(f"\n步骤1: 移动到目标上方")
        target_high = [target_x, target_y, 240.0, target_rx, target_ry, target_rz]
        print(f"  目标位置: {target_high}")
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        if result.status.value != "success":
            print(f"  ❌ 发送失败: {result.message}")
            return False
        time.sleep(3)
        
        print(f"\n步骤2: 下降到接近高度")
        target_mid = [target_x, target_y, 50.0, target_rx, target_ry, target_rz]
        print(f"  目标位置: {target_mid}")
        result = self.robot_arm.send_coords(target_mid, 25, mode=1)
        if result.status.value != "success":
            print(f"  ❌ 发送失败: {result.message}")
            return False
        time.sleep(2)
        
        print(f"\n步骤3: 下降到抓取高度")
        target_low = [target_x, target_y, 90.0, target_rx, target_ry, target_rz]
        print(f"  目标位置: {target_low}")
        result = self.robot_arm.send_coords(target_low, 25, mode=1)
        if result.status.value != "success":
            print(f"  ❌ 发送失败: {result.message}")
            return False
        time.sleep(2)
        
        print("\n✓ 靠近完成")
        return True
    
    def return_to_home(self):
        """回到初始位置"""
        print("\n" + "=" * 60)
        print("回到初始位置")
        print("=" * 60)
        
        # 先提升到安全高度
        print("步骤1: 提升到安全高度")
        current = self.robot_arm.get_coords()
        if current:
            safe_pos = [current[0], current[1], 240.0, current[3], current[4], current[5]]
            self.robot_arm.send_coords(safe_pos, 30, mode=1)
            time.sleep(2)
        
        # 回到初始位置
        print("步骤2: 回到初始位置")
        print(f"  目标: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            print("✓ 回到初始位置命令已发送")
            time.sleep(3)
            return True
        else:
            print(f"❌ 失败: {result.message}")
            return False
    
    def run(self):
        """主循环"""
        print()
        print("=" * 60)
        print("ArUco码跟踪程序已启动")
        print("=" * 60)
        print(f"目标Marker ID: {self.marker_id}")
        print(f"Marker尺寸: {self.marker_size} mm")
        print(f"基准位置: {self.home_coords}")
        print(f"X方向系数: {self.x_direction} (如果反了，用 --x-dir -1)")
        print(f"Y方向系数: {self.y_direction} (如果反了，用 --y-dir -1)")
        print()
        print("操作说明:")
        print("  - 将ArUco码放在相机视野内（距离约20-30cm）")
        print("  - 当检测到marker时，按 's' 键开始靠近")
        print("  - 靠近后会自动回到初始位置")
        print("  - 按 'q' 或 ESC 键退出")
        print("=" * 60)
        print()
        
        # 创建显示窗口
        window_name = f"ArUco Tracker - ID:{self.marker_id}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1000, 750)
        
        frame_count = 0
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ 读取画面失败")
                    break
                
                frame_count += 1
                
                # 检测marker
                detected, offset, display = self.get_marker_offset(frame)
                
                if detected:
                    self.marker_detected = True
                    self.marker_offset = offset
                    self.last_detection_time = time.time()
                else:
                    self.marker_detected = False
                
                # 显示画面
                cv2.imshow(window_name, display)
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    print("\n用户退出")
                    break
                
                elif key == ord('s'):
                    # 按's'键尝试靠近
                    if self.marker_detected and self.marker_offset is not None:
                        # 执行靠近动作
                        success = self.approach_marker(self.marker_offset)
                        
                        if success:
                            # 等待一下
                            time.sleep(1)
                            
                            # 自动回到初始位置
                            self.return_to_home()
                        else:
                            print("❌ 靠近失败")
                    else:
                        print("\n⚠ 未检测到marker，无法靠近")
                
                # 控制循环频率
                time.sleep(0.01)
                
        except KeyboardInterrupt:
            print("\n\n程序被中断")
        finally:
            self.cleanup()
            
            print()
            print("=" * 60)
            print("程序结束")
            print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="ArUco码跟踪（参考官方例程）")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--marker-id", type=int, default=0, help="追踪的Marker ID (默认: 1)")
    parser.add_argument("--marker-size", type=float, default=40.0, help="Marker边长 (毫米, 默认: 40)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM1", help="机械臂串口")
    parser.add_argument("--x-dir", type=int, default=1, choices=[1, -1],
                       help="X方向系数：1或-1，如果X方向反了就用-1 (默认: 1)")
    parser.add_argument("--y-dir", type=int, default=1, choices=[1, -1],
                       help="Y方向系数：1或-1，如果Y方向反了就用-1 (默认: 1)")
    
    args = parser.parse_args()
    
    follower = ArucoFollower(
        camera_id=args.camera,
        marker_id=args.marker_id,
        marker_size=args.marker_size,
        port=args.port,
        x_direction=args.x_dir,
        y_direction=args.y_dir
    )
    
    follower.run()


if __name__ == "__main__":
    main()
