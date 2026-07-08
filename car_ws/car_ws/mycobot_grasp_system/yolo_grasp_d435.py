#!/usr/bin/env python3
"""
YOLO目标检测抓取程序 - D435深度相机版本
功能：
1. 使用D435的RGB图像进行YOLO目标检测（COCO数据集）
2. 使用深度信息获取3D坐标
3. 结合手眼标定结果转换为机械臂坐标
4. 控制机械臂进行抓取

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
from detection.yolo_detector import YOLODetector, DetectedObject
from control.robot_arm import RobotArmController
from control.gripper import GripperController
from utils.logger import GraspLogger
from utils.coordinate_transform import CoordinateTransformer


class YOLOGraspD435:
    def __init__(self,
                 camera_id: int = 0,
                 model_name: str = "yolov8n.pt",
                 target_classes: list = None,
                 confidence_threshold: float = 0.5,
                 port: str = "/dev/ttyACM0",
                 baudrate: int = 115200):
        
        self.target_classes = target_classes
        self.confidence_threshold = confidence_threshold
        
        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager("config")
        self.transformer = CoordinateTransformer()
        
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
            sys.exit(1)
        
        self.logger.info("连接机械臂...")
        self.robot_arm = RobotArmController(port, baudrate, self.logger)
        result = self.robot_arm.connect()
        if result.status.value != "success":
            self.logger.error(f"机械臂连接失败: {result.message}")
            sys.exit(1)
        self.logger.info("机械臂连接成功")
        
        self.gripper = GripperController(self.robot_arm)
        
        self.home_coords = [210.0, 114.5, 222.2, -178.98, 10.06, -131.68]
        
        self.logger.info(f"移动到初始位置: {self.home_coords}")
        result = self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        if result.status.value == "success":
            self.logger.info("初始位置命令已发送，等待到达...")
            time.sleep(3)
        
        self.hand_eye_matrix = self.config_manager.get_hand_eye_matrix()
        self.logger.info("手眼标定矩阵已加载")
        
        self.running = True
        self.object_detected = False
        self.target_object = None
        self.object_position_3d = None
    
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
    
    def pixel_to_robot_coords(self, pixel_x: int, pixel_y: int, depth_image: np.ndarray) -> np.ndarray:
        point_3d_camera = self.camera.pixel_to_3d(pixel_x, pixel_y, depth_image)
        
        if point_3d_camera is None:
            return None
        
        point_3d_camera = point_3d_camera * 1000
        
        point_homo = np.append(point_3d_camera, 1.0)
        
        if self.hand_eye_matrix is None:
            self.logger.error("手眼标定矩阵未加载")
            return None
        
        gripper_coords = self.robot_arm.get_coords()
        if gripper_coords is None:
            self.logger.error("无法获取机械臂坐标")
            return None
        
        R_gripper2base = self.transformer.euler_to_rotation_matrix(
            gripper_coords[3], gripper_coords[4], gripper_coords[5]
        )
        t_gripper2base = np.array(gripper_coords[:3])
        
        T_gripper2base = self.transformer.create_transformation_matrix(
            R_gripper2base, t_gripper2base
        )
        
        T_cam2base = T_gripper2base @ self.hand_eye_matrix
        
        point_base = T_cam2base @ point_homo
        
        return point_base[:3]
    
    def detect_object(self, frame, depth_image):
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
            
            robot_coords = self.pixel_to_robot_coords(center_x, center_y, depth_image)
            
            if robot_coords is not None:
                self.object_position_3d = robot_coords
                
                depth = self.camera.get_depth_at_point(depth_image, center_x, center_y)
                
                info_texts = [
                    f"TARGET: {target.class_name.upper()}",
                    f"Confidence: {target.confidence:.2f}",
                    f"Pixel: ({center_x}, {center_y})",
                    f"Depth: {depth*1000:.1f} mm",
                    f"Robot: X={robot_coords[0]:.1f}, Y={robot_coords[1]:.1f}, Z={robot_coords[2]:.1f}",
                    f"Press 's' to grasp | 'n' for next object"
                ]
                
                for i, text in enumerate(info_texts):
                    color = (0, 255, 0) if i == 0 else (255, 255, 0)
                    cv2.putText(display, text, (10, 30 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                return True, display, graspable_objects
        
        self.object_detected = False
        self.target_object = None
        self.object_position_3d = None
        
        cv2.putText(display, "NO GRASPABLE OBJECT - Press 's' when detected", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return False, display, []
    
    def grasp_object(self):
        if self.object_position_3d is None or self.target_object is None:
            self.logger.error("未检测到目标物体，无法抓取")
            return False
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"开始抓取: {self.target_object.class_name}")
        self.logger.info("=" * 60)
        
        target_x = self.object_position_3d[0]
        target_y = self.object_position_3d[1]
        target_z = self.object_position_3d[2]
        
        self.logger.info(f"目标位置: X={target_x:.1f}, Y={target_y:.1f}, Z={target_z:.1f}")
        
        target_rx = -178.98
        target_ry = 10.06
        target_rz = -131.68
        
        approach_height = 100.0
        
        self.logger.info("\n步骤1: 打开夹爪")
        self.gripper.open()
        time.sleep(1)
        
        self.logger.info(f"\n步骤2: 移动到目标上方 (Z={approach_height})")
        target_high = [target_x, target_y, approach_height, target_rx, target_ry, target_rz]
        result = self.robot_arm.send_coords(target_high, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"移动失败: {result.message}")
            return False
        time.sleep(3)
        
        self.logger.info(f"\n步骤3: 下降到抓取高度")
        grasp_height = 70.0
        target_low = [target_x, target_y, grasp_height, target_rx, target_ry, target_rz]
        result = self.robot_arm.send_coords(target_low, 20, mode=1)
        if result.status.value != "success":
            self.logger.error(f"下降失败: {result.message}")
            return False
        time.sleep(2)
        
        self.logger.info("\n步骤4: 关闭夹爪")
        self.gripper.close()
        time.sleep(1.5)
        
        self.logger.info("\n步骤5: 提升")
        current = self.robot_arm.get_coords()
        if current:
            lift_pos = [current[0], current[1], approach_height, current[3], current[4], current[5]]
            self.robot_arm.send_coords(lift_pos, 25, mode=1)
            time.sleep(2)
        
        self.logger.info("\n步骤6: 移动到放置位置")
        place_position = [250.0, 0.0, 150.0, target_rx, target_ry, target_rz]
        result = self.robot_arm.send_coords(place_position, 25, mode=1)
        if result.status.value != "success":
            self.logger.error(f"移动到放置位置失败: {result.message}")
            return False
        time.sleep(3)
        
        self.logger.info("\n步骤7: 放置")
        place_low = [place_position[0], place_position[1], 80.0, target_rx, target_ry, target_rz]
        self.robot_arm.send_coords(place_low, 20, mode=1)
        time.sleep(2)
        
        self.gripper.open()
        time.sleep(1)
        
        self.logger.info("\n步骤8: 回到初始位置")
        self.robot_arm.send_coords(self.home_coords, 30, mode=1)
        time.sleep(3)
        
        self.logger.info("\n✓ 抓取完成")
        return True
    
    def run(self):
        self.logger.info("\n" + "=" * 60)
        self.logger.info("YOLO目标检测抓取程序已启动 (D435版本)")
        self.logger.info("=" * 60)
        self.logger.info(f"YOLO模型: {self.detector.model_name}")
        self.logger.info(f"置信度阈值: {self.confidence_threshold}")
        if self.target_classes:
            self.logger.info(f"目标类别: {', '.join(self.target_classes)}")
        else:
            self.logger.info(f"目标类别: 所有可抓取物体 ({len(self.detector.GRASPABLE_OBJECTS)} 个)")
        self.logger.info(f"初始位置: {self.home_coords}")
        self.logger.info("")
        self.logger.info("操作说明:")
        self.logger.info("  - 将物体放在相机视野内（距离约20-40cm）")
        self.logger.info("  - 当检测到可抓取物体时，按 's' 键开始抓取")
        self.logger.info("  - 按 'n' 键切换到下一个检测到的物体")
        self.logger.info("  - 按 'q' 或 ESC 键退出")
        self.logger.info("")
        self.logger.info("可抓取物体列表:")
        for i, obj in enumerate(self.detector.GRASPABLE_OBJECTS[:10], 1):
            self.logger.info(f"  {i}. {obj}")
        if len(self.detector.GRASPABLE_OBJECTS) > 10:
            self.logger.info(f"  ... 以及其他 {len(self.detector.GRASPABLE_OBJECTS) - 10} 个物体")
        self.logger.info("=" * 60)
        
        cv2.namedWindow("YOLO Grasp - D435", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLO Grasp - D435", 1400, 600)
        
        current_object_index = 0
        all_graspable_objects = []
        
        try:
            while self.running:
                color_image, depth_image = self.camera.get_frames()
                
                if color_image is None or depth_image is None:
                    self.logger.warning("无法获取图像")
                    time.sleep(0.1)
                    continue
                
                detected, display, graspable_objects = self.detect_object(color_image, depth_image)
                
                if graspable_objects:
                    all_graspable_objects = graspable_objects
                    
                    if current_object_index >= len(all_graspable_objects):
                        current_object_index = 0
                    
                    if len(all_graspable_objects) > 1:
                        cv2.putText(display, 
                                   f"Object {current_object_index + 1}/{len(all_graspable_objects)} (Press 'n' for next)",
                                   (10, display.shape[0] - 20),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                depth_colormap = self.camera.visualize_depth(depth_image)
                display_combined = np.hstack((display, depth_colormap))
                
                cv2.imshow("YOLO Grasp - D435", display_combined)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    self.logger.info("\n用户退出")
                    break
                
                elif key == ord('s'):
                    if self.object_detected and self.object_position_3d is not None:
                        success = self.grasp_object()
                        if not success:
                            self.logger.error("抓取失败")
                    else:
                        self.logger.warning("\n未检测到目标物体，无法抓取")
                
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
    parser = argparse.ArgumentParser(description="YOLO目标检测抓取程序 (D435版本)")
    parser.add_argument("--camera", type=int, default=0, help="相机ID (默认: 0)")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                       help="YOLO模型名称 (默认: yolov8n.pt)")
    parser.add_argument("--classes", type=str, nargs='+', default=None,
                       help="目标类别 (默认: 所有可抓取物体)")
    parser.add_argument("--confidence", type=float, default=0.5,
                       help="置信度阈值 (默认: 0.5)")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="机械臂串口")
    
    args = parser.parse_args()
    
    grasp_system = YOLOGraspD435(
        model_name=args.model,
        target_classes=args.classes,
        confidence_threshold=args.confidence,
        port=args.port
    )
    
    grasp_system.run()


if __name__ == "__main__":
    main()
