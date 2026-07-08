#!/usr/bin/env python3
"""
YOLO目标检测跟随程序 - D435深度相机版本
沿用原来的ArUco跟随程序的工作流：
1. 检测物体并获取相对于相机的偏移量
2. 按's'键触发靠近动作
3. 靠近动作：移动到目标上方 -> 下降到接近高度 -> 下降到抓取高度
4. 自动回到初始位置

支持的物体类别：瓶子、杯子、苹果、香蕉、手机等可抓取物体
"""

import cv2
import numpy as np
import time
import argparse
import sys
import os

os.environ['QT_QPA_PLATFORM'] = 'xcb'

from utils.config_manager import ConfigManager
from detection.d435_camera import D435Camera
from detection.yolo_detector import YOLODetector
from control.robot_arm import RobotArmController
from utils.logger import GraspLogger


class YOLOFollowerD435:
    def __init__(self,
                 camera_id: int = 0,
                 model_name: str = "yolov8n.pt",
                 target_classes: list = None,
                 confidence_threshold: float = 0.5,
                 port: str = "/dev/ttyACM0",
                 baudrate: int = 115200,
                 x_direction: int = 1,
                 y_direction: int = 1):
        
        self.target_classes = target_classes
        self.confidence_threshold = confidence_threshold
        self.x_direction = x_direction
        self.y_direction = y_direction
        
        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager("config")
        
        if not self.config_manager.is_calibrated():
            self.logger.error("系统未标定!")
            self.logger.error("请先完成手眼标定:")
            self.logger.error("  python3 run_d435_calibration.py")
            sys.exit(1)
        
        self.logger.info("初始化D435相机...")
        try:
            self.camera = D435Camera(
                logger=self.logger,
                width=640,
                height=480,
                fps=30
            )
            self.logger.info("D435相机初始化成功")
        except Exception as e:
            self.logger.error(f"D435相机初始化失败: {e}")
            sys.exit(1)
        
        self.logger.info("加载YOLO模型...")
        try:
            self.detector = YOLODetector(
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                logger=self.logger
            )
            self.logger.info("YOLO模型加载成功")
        except Exception as e:
            self.logger.error(f"YOLO模型加载失败: {e}")
            self.camera.stop()
            sys.exit(1)
        
        self.logger.info("连接机械臂...")
        self.robot_arm = RobotArmController(port, baudrate, self.logger)
        result = self.robot_arm.connect()
        if result.status.value != "success":
            self.logger.error(f"机械臂连接失败: {result.message}")
            self.camera.stop()
            sys.exit(1)
        self.logger.info("机械臂连接成功")
        
        self.home_coords = [210.0, 114.5, 222.2, -178.98, 10.06, -131.68]
        
        self.logger.info(f"移动到初始位置: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("初始位置命令已发送，等待到达...")
            time.sleep(3)
        else:
            self.logger.warning(f"移动失败: {result.message}")
        
        current = self.robot_arm.get_coords()
        if current:
            self.logger.info(f"当前位置: {current}")
        
        self.running = True
        self.object_detected = False
        self.object_offset = None
        self.target_object = None
        
        self.pump_x = 15
        self.pump_y = -55
    
    def cleanup(self):
        self.logger.info("\n清理资源...")
        if hasattr(self, 'camera'):
            self.camera.stop()
        if hasattr(self, 'robot_arm'):
            self.logger.info("回到初始位置...")
            self.robot_arm.send_coords(self.home_coords, 30, mode=1)
            time.sleep(2)
            self.robot_arm.disconnect()
        cv2.destroyAllWindows()
    
    def get_object_offset(self, frame, depth_image):
        """
        检测物体并获取其相对于相机的偏移量
        
        Returns:
            (success, offset, display_image, all_objects)
            offset: [x, y, z] object相对于相机的偏移
        """
        display = frame.copy()
        
        if self.target_classes:
            detections = self.detector.detect(display, target_classes=self.target_classes, draw=True)
        else:
            detections = self.detector.detect(display, draw=True)
        
        graspable_objects = self.detector.get_graspable_objects(detections)
        
        if graspable_objects:
            self.object_detected = True
            
            target = graspable_objects[0]
            self.target_object = target
            
            center_x = int(target.center[0])
            center_y = int(target.center[1])
            
            point_3d = self.camera.pixel_to_3d(center_x, center_y, depth_image)
            
            if point_3d is not None:
                point_3d_mm = point_3d * 1000
                
                x = point_3d_mm[0] + self.pump_y
                y = point_3d_mm[1] + self.pump_x
                z = point_3d_mm[2]
                
                x_error_offset = -80.0
                y_error_offset = 24.0
                x = x - x_error_offset
                y = y - y_error_offset
                
                offset = [x, y, z]
                
                if abs(x) > 500 or abs(y) > 500 or abs(z) > 1000:
                    self.logger.warning(f"偏移量异常: X={x:.1f}, Y={y:.1f}, Z={z:.1f}，可能是检测错误")
                    cv2.putText(display, "ABNORMAL OFFSET - Check detection", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    return False, None, display, []
                
                info_texts = [
                    f"TARGET: {target.class_name.upper()}",
                    f"Offset: X={x:.1f} Y={y:.1f} Z={z:.1f} mm",
                    f"Press 's' to approach | 'n' for next"
                ]
                
                for i, text in enumerate(info_texts):
                    color = (0, 255, 0) if i == 0 else (255, 255, 0)
                    cv2.putText(display, text, (10, 30 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                return True, offset, display, graspable_objects
        
        self.object_detected = False
        self.object_offset = None
        self.target_object = None
        
        cv2.putText(display, "NO GRASPABLE OBJECT - Press 's' when detected", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return False, None, display, []
    
    def approach_object(self, object_offset):
        """
        靠近物体
        
        沿用原来的ArUco跟随程序的工作流：
        - 基准位置 home_coords
        - 目标位置 = [home_coords[0]-x, home_coords[1]-y, z, ...]
        
        Args:
            object_offset: [x, y, z] object相对于相机的偏移
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"开始靠近物体: {self.target_object.class_name if self.target_object else 'Unknown'}")
        self.logger.info("=" * 60)
        
        x, y, z = object_offset
        self.logger.info(f"Object偏移: X={x:.1f}, Y={y:.1f}, Z={z:.1f} mm")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info(f"方向系数: X={self.x_direction}, Y={self.y_direction}")
        
        target_x = self.home_coords[0] + self.x_direction * (-y)
        target_y = self.home_coords[1] + self.y_direction * (-x)
        
        if abs(target_x) > 300 or abs(target_y) > 300:
            self.logger.error(f"目标位置超出安全范围: X={target_x:.1f}, Y={target_y:.1f}")
            return False
        
        target_rx = 179.0
        target_ry = 5.0
        target_rz = -180.0
        
        self.logger.info(f"\n计算目标位置: X={target_x:.1f}, Y={target_y:.1f}")
        
        self.logger.info(f"\n步骤1: 移动到目标上方")
        target_high = [target_x, target_y, 240.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_high}")
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(3)
        
        self.logger.info(f"\n步骤2: 下降到接近高度")
        target_mid = [target_x, target_y, 50.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_mid}")
        result = self.robot_arm.send_coords(target_mid, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info(f"\n步骤3: 下降到抓取高度")
        target_low = [target_x, target_y, 90.0, target_rx, target_ry, target_rz]
        self.logger.info(f"  目标位置: {target_low}")
        result = self.robot_arm.send_coords(target_low, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"  发送失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info("\n✓ 靠近完成")
        return True
    
    def return_to_home(self):
        """回到初始位置"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("回到初始位置")
        self.logger.info("=" * 60)
        
        self.logger.info("步骤1: 提升到安全高度")
        current = self.robot_arm.get_coords()
        if current:
            safe_pos = [current[0], current[1], 240.0, current[3], current[4], current[5]]
            self.robot_arm.send_coords(safe_pos, 30, mode=1)
            time.sleep(2)
        
        self.logger.info("步骤2: 回到初始位置")
        self.logger.info(f"  目标: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("✓ 回到初始位置命令已发送")
            time.sleep(3)
            return True
        else:
            self.logger.error(f"失败: {result.message}")
            return False
    
    def run(self):
        """主循环"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("YOLO目标检测跟随程序已启动 (D435版本)")
        self.logger.info("=" * 60)
        self.logger.info(f"YOLO模型: {self.detector.model_name}")
        self.logger.info(f"置信度阈值: {self.confidence_threshold}")
        if self.target_classes:
            self.logger.info(f"目标类别: {', '.join(self.target_classes)}")
        else:
            self.logger.info(f"目标类别: 所有可抓取物体 ({len(self.detector.GRASPABLE_OBJECTS)} 个)")
        self.logger.info(f"基准位置: {self.home_coords}")
        self.logger.info(f"X方向系数: {self.x_direction} (如果反了，用 --x-dir -1)")
        self.logger.info(f"Y方向系数: {self.y_direction} (如果反了，用 --y-dir -1)")
        self.logger.info("")
        self.logger.info("操作说明:")
        self.logger.info("  - 将物体放在相机视野内（距离约20-40cm）")
        self.logger.info("  - 当检测到可抓取物体时，按 's' 键开始靠近")
        self.logger.info("  - 按 'n' 键切换到下一个检测到的物体")
        self.logger.info("  - 靠近后会自动回到初始位置")
        self.logger.info("  - 按 'q' 或 ESC 键退出")
        self.logger.info("")
        self.logger.info("可抓取物体列表:")
        for i, obj in enumerate(self.detector.GRASPABLE_OBJECTS[:10], 1):
            self.logger.info(f"  {i}. {obj}")
        if len(self.detector.GRASPABLE_OBJECTS) > 10:
            self.logger.info(f"  ... 以及其他 {len(self.detector.GRASPABLE_OBJECTS) - 10} 个物体")
        self.logger.info("=" * 60)
        
        cv2.namedWindow("YOLO Tracker - D435", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLO Tracker - D435", 1000, 750)
        
        current_object_index = 0
        all_graspable_objects = []
        
        try:
            while self.running:
                color_image, depth_image = self.camera.get_frames()
                
                if color_image is None or depth_image is None:
                    self.logger.warning("无法获取图像")
                    time.sleep(0.1)
                    continue
                
                detected, offset, display, graspable_objects = self.get_object_offset(color_image, depth_image)
                
                if graspable_objects:
                    all_graspable_objects = graspable_objects
                    
                    if current_object_index >= len(all_graspable_objects):
                        current_object_index = 0
                    
                    if len(all_graspable_objects) > 1:
                        cv2.putText(display, 
                                   f"Object {current_object_index + 1}/{len(all_graspable_objects)} (Press 'n' for next)",
                                   (10, display.shape[0] - 20),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow("YOLO Tracker - D435", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    self.logger.info("\n用户退出")
                    break
                
                elif key == ord('s'):
                    if self.object_detected and self.object_offset is not None:
                        success = self.approach_object(self.object_offset)
                        
                        if success:
                            time.sleep(1)
                            self.return_to_home()
                        else:
                            self.logger.error("靠近失败")
                    else:
                        self.logger.warning("\n未检测到目标物体，无法靠近")
                
                elif key == ord('n'):
                    if all_graspable_objects:
                        current_object_index = (current_object_index + 1) % len(all_graspable_objects)
                        self.target_object = all_graspable_objects[current_object_index]
                        self.logger.info(f"\n切换到物体 {current_object_index + 1}: {self.target_object.class_name}")
                
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            self.logger.info("\n程序被中断")
        finally:
            self.cleanup()
            
            self.logger.info("\n" + "=" * 60)
            self.logger.info("程序结束")
            self.logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="YOLO目标检测跟随程序 (D435版本)")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                       help="YOLO模型名称 (默认: yolov8n.pt)")
    parser.add_argument("--classes", type=str, nargs='+', default=None,
                       help="目标类别 (默认: 所有可抓取物体)")
    parser.add_argument("--confidence", type=float, default=0.5,
                       help="置信度阈值 (默认: 0.5)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="机械臂串口")
    parser.add_argument("--x-dir", type=int, default=1, choices=[1, -1],
                       help="X方向系数：1或-1，如果X方向反了就用-1 (默认: 1)")
    parser.add_argument("--y-dir", type=int, default=1, choices=[1, -1],
                       help="Y方向系数：1或-1，如果Y方向反了就用-1 (默认: 1)")
    
    args = parser.parse_args()
    
    follower = YOLOFollowerD435(
        model_name=args.model,
        target_classes=args.classes,
        confidence_threshold=args.confidence,
        port=args.port,
        x_direction=args.x_dir,
        y_direction=args.y_dir
    )
    
    follower.run()


if __name__ == "__main__":
    main()
