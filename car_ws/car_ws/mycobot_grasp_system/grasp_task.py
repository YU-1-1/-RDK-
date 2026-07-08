import cv2
import numpy as np
import time
from typing import Optional, Dict, Any, List

from utils.logger import GraspLogger, TaskResult, TaskStatus
from utils.config_manager import ConfigManager, ItemConfig
from utils.coordinate_transform import CoordinateTransformer
from detection.aruco_detector import ArucoDetector, ArucoMarker
from control.robot_arm import RobotArmController
from control.gripper import GripperController


class GraspSystem:
    def __init__(self,
                 config_dir: str = "config",
                 port: str = "/dev/ttyACM0",
                 baudrate: int = 115200,
                 camera_id: int = 0,
                 aruco_dict: str = "DICT_6X6_250"):
        
        self.logger = GraspLogger(log_dir="logs")
        self.config_manager = ConfigManager(config_dir)
        self.camera_id = camera_id
        
        self.robot_arm = RobotArmController(port, baudrate, self.logger)
        self.gripper = GripperController(logger=self.logger)
        
        self.transformer = CoordinateTransformer()
        
        self.aruco_detector: Optional[ArucoDetector] = None
        self.aruco_dict = aruco_dict
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.initialized = False
    
    def initialize(self) -> TaskResult:
        self.logger.log_task_start("系统初始化")
        
        if not self.config_manager.is_calibrated():
            result = TaskResult(
                status=TaskStatus.FAILED,
                message="系统未标定，请先运行标定程序",
                error_code=5001
            )
            self.logger.log_task_end("系统初始化", result)
            return result
        
        camera_matrix = self.config_manager.get_camera_matrix()
        dist_coeffs = self.config_manager.get_dist_coeffs()
        hand_eye_matrix = self.config_manager.get_hand_eye_matrix()
        
        self.aruco_detector = ArucoDetector(
            logger=self.logger,
            dictionary_name=self.aruco_dict,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs
        )
        
        self.transformer.set_hand_eye_matrix(hand_eye_matrix)
        
        arm_result = self.robot_arm.connect()
        if arm_result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("系统初始化", arm_result)
            return arm_result
        
        self.gripper.set_mycobot(self.robot_arm.mycobot)
        
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            result = TaskResult(
                status=TaskStatus.FAILED,
                message="无法打开相机",
                error_code=5002
            )
            self.logger.log_task_end("系统初始化", result)
            return result
        
        self.initialized = True
        result = TaskResult(
            status=TaskStatus.SUCCESS,
            message="系统初始化成功"
        )
        self.logger.log_task_end("系统初始化", result)
        return result
    
    def shutdown(self):
        self.logger.info("关闭系统...")
        
        if self.cap:
            self.cap.release()
        
        self.robot_arm.disconnect()
        self.logger.info("系统已关闭")
    
    def capture_image(self) -> Optional[np.ndarray]:
        if self.cap is None or not self.cap.isOpened():
            self.logger.error("相机未打开")
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            self.logger.error("无法读取相机画面")
            return None
        
        return frame
    
    def detect_target(self, 
                      target_id: int,
                      timeout: float = 10.0) -> TaskResult:
        self.logger.log_task_start(f"目标检测 (ID: {target_id})")
        
        if not self.initialized:
            result = TaskResult(
                status=TaskStatus.FAILED,
                message="系统未初始化",
                error_code=5003
            )
            self.logger.log_task_end(f"目标检测 (ID: {target_id})", result)
            return result
        
        item_config = self.config_manager.get_item(target_id)
        if item_config is None:
            result = TaskResult(
                status=TaskStatus.FAILED,
                message=f"未找到物品配置，ArUco ID: {target_id}",
                error_code=5004
            )
            self.logger.log_task_end(f"目标检测 (ID: {target_id})", result)
            return result
        
        marker_sizes = {item_config.aruco_id: item_config.aruco_size}
        
        start_time = time.time()
        detected_marker: Optional[ArucoMarker] = None
        
        while time.time() - start_time < timeout:
            frame = self.capture_image()
            if frame is None:
                time.sleep(0.1)
                continue
            
            markers = self.aruco_detector.detect_and_estimate_pose(
                frame, marker_sizes, draw=False
            )
            
            for marker in markers:
                if marker.id == target_id:
                    detected_marker = marker
                    break
            
            if detected_marker:
                break
            
            time.sleep(0.1)
        
        if detected_marker is None:
            result = TaskResult(
                status=TaskStatus.FAILED,
                message=f"未检测到目标ArUco码，ID: {target_id}",
                error_code=5005
            )
            self.logger.log_task_end(f"目标检测 (ID: {target_id})", result)
            return result
        
        self.logger.log_vision_result(
            detected_marker.id,
            {
                "x": detected_marker.tvec[0] * 1000,
                "y": detected_marker.tvec[1] * 1000,
                "z": detected_marker.tvec[2] * 1000
            },
            {
                "rx": np.degrees(detected_marker.rvec[0]),
                "ry": np.degrees(detected_marker.rvec[1]),
                "rz": np.degrees(detected_marker.rvec[2])
            }
        )
        
        result = TaskResult(
            status=TaskStatus.SUCCESS,
            message=f"成功检测到目标，ID: {target_id}",
            data={
                "marker": detected_marker.to_dict(),
                "item_config": item_config.to_dict()
            }
        )
        self.logger.log_task_end(f"目标检测 (ID: {target_id})", result)
        return result
    
    def calculate_grasp_position(self,
                                  marker: ArucoMarker,
                                  item_config: ItemConfig) -> TaskResult:
        self.logger.log_task_start("计算抓取位置")
        
        aruco_position = marker.tvec
        aruco_rotation = marker.rvec
        
        grasp_data = self.transformer.calculate_grasp_coords(
            aruco_position=aruco_position,
            aruco_rotation=aruco_rotation,
            item_offset=(item_config.offset_x, item_config.offset_y, item_config.offset_z),
            item_rotation_offset=item_config.gripper_rotation,
            approach_height=item_config.approach_height
        )
        
        hand_eye_matrix = self.config_manager.get_hand_eye_matrix()
        current_coords = self.robot_arm.get_coords()
        
        if current_coords is None:
            result = TaskResult(
                status=TaskStatus.FAILED,
                message="无法获取机械臂当前坐标",
                error_code=5006
            )
            self.logger.log_task_end("计算抓取位置", result)
            return result
        
        T_ee_to_base = self.transformer.create_transformation_matrix(
            self.transformer.euler_to_rotation_matrix(
                current_coords[3], current_coords[4], current_coords[5]
            ),
            np.array(current_coords[:3])
        )
        
        T_cam_to_ee = hand_eye_matrix
        T_cam_to_base = T_ee_to_base @ T_cam_to_ee
        
        grasp_pos_camera = grasp_data["grasp_position"]
        approach_pos_camera = grasp_data["approach_position"]
        
        grasp_pos_base = self.transformer.transform_point(grasp_pos_camera, T_cam_to_base)
        approach_pos_base = self.transformer.transform_point(approach_pos_camera, T_cam_to_base)
        
        grasp_rotation = grasp_data["grasp_rotation"]
        
        self.logger.info(f"抓取位置(基座坐标系): x={grasp_pos_base[0]*1000:.2f}, y={grasp_pos_base[1]*1000:.2f}, z={grasp_pos_base[2]*1000:.2f}")
        self.logger.info(f"接近位置(基座坐标系): x={approach_pos_base[0]*1000:.2f}, y={approach_pos_base[1]*1000:.2f}, z={approach_pos_base[2]*1000:.2f}")
        
        result = TaskResult(
            status=TaskStatus.SUCCESS,
            message="计算抓取位置成功",
            data={
                "grasp_position_base": grasp_pos_base.tolist(),
                "approach_position_base": approach_pos_base.tolist(),
                "grasp_rotation": grasp_rotation,
                "gripper_width": item_config.gripper_width
            }
        )
        self.logger.log_task_end("计算抓取位置", result)
        return result
    
    def execute_grasp(self,
                      approach_pos: List[float],
                      grasp_pos: List[float],
                      grasp_rotation: Dict[str, float],
                      gripper_width: int,
                      speed: int = 20) -> TaskResult:
        self.logger.log_task_start("执行抓取")
        
        approach_coords = [
            approach_pos[0] * 1000,
            approach_pos[1] * 1000,
            approach_pos[2] * 1000,
            grasp_rotation["rx"],
            grasp_rotation["ry"],
            grasp_rotation["rz"]
        ]
        
        result = self.gripper.open()
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("执行抓取", result)
            return result
        
        result = self.robot_arm.move_to_coords_and_wait(approach_coords, speed)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("执行抓取", result)
            return result
        
        self.logger.info("已到达接近位置")
        
        grasp_coords = [
            grasp_pos[0] * 1000,
            grasp_pos[1] * 1000,
            grasp_pos[2] * 1000,
            grasp_rotation["rx"],
            grasp_rotation["ry"],
            grasp_rotation["rz"]
        ]
        
        result = self.robot_arm.move_to_coords_and_wait(grasp_coords, speed)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("执行抓取", result)
            return result
        
        self.logger.info("已到达抓取位置")
        
        result = self.gripper.grasp_object(gripper_width)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("执行抓取", result)
            return result
        
        time.sleep(0.5)
        
        result = self.robot_arm.move_relative(dz=50, speed=speed)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("执行抓取", result)
            return result
        
        self.logger.info("抓取完成，已抬起物体")
        
        result = TaskResult(
            status=TaskStatus.SUCCESS,
            message="抓取执行成功"
        )
        self.logger.log_task_end("执行抓取", result)
        return result
    
    def grasp_item(self, target_id: int) -> TaskResult:
        self.logger.log_task_start(f"抓取物品 (ID: {target_id})")
        
        detect_result = self.detect_target(target_id)
        if detect_result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end(f"抓取物品 (ID: {target_id})", detect_result)
            return detect_result
        
        marker_data = detect_result.data["marker"]
        item_config = ItemConfig.from_dict(detect_result.data["item_config"])
        
        marker = ArucoMarker(
            id=marker_data["id"],
            corners=np.array(marker_data.get("corners", [[0, 0]])),
            center=np.array(marker_data["center"]),
            rvec=np.array(marker_data["rvec"]) if marker_data["rvec"] else None,
            tvec=np.array(marker_data["tvec"]) if marker_data["tvec"] else None
        )
        
        calc_result = self.calculate_grasp_position(marker, item_config)
        if calc_result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end(f"抓取物品 (ID: {target_id})", calc_result)
            return calc_result
        
        grasp_data = calc_result.data
        
        execute_result = self.execute_grasp(
            approach_pos=grasp_data["approach_position_base"],
            grasp_pos=grasp_data["grasp_position_base"],
            grasp_rotation=grasp_data["grasp_rotation"],
            gripper_width=grasp_data["gripper_width"]
        )
        
        self.logger.log_task_end(f"抓取物品 (ID: {target_id})", execute_result)
        return execute_result
    
    def place_item(self, 
                   place_coords: List[float],
                   speed: int = 20) -> TaskResult:
        self.logger.log_task_start("放置物品")
        
        approach_coords = place_coords.copy()
        approach_coords[2] += 50
        
        result = self.robot_arm.move_to_coords_and_wait(approach_coords, speed)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("放置物品", result)
            return result
        
        self.logger.info("已到达放置接近位置")
        
        result = self.robot_arm.move_to_coords_and_wait(place_coords, speed)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("放置物品", result)
            return result
        
        self.logger.info("已到达放置位置")
        
        result = self.gripper.release_object()
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("放置物品", result)
            return result
        
        time.sleep(0.5)
        
        result = self.robot_arm.move_relative(dz=50, speed=speed)
        if result.status != TaskStatus.SUCCESS:
            self.logger.log_task_end("放置物品", result)
            return result
        
        self.logger.info("放置完成")
        
        result = TaskResult(
            status=TaskStatus.SUCCESS,
            message="放置成功"
        )
        self.logger.log_task_end("放置物品", result)
        return result
    
    def get_summary(self) -> Dict[str, Any]:
        return self.logger.get_summary()
    
    def add_item_config(self, item: ItemConfig):
        self.config_manager.add_item(item)
        self.logger.info(f"添加物品配置: {item.name} (ArUco ID: {item.aruco_id})")
    
    def list_items(self) -> List[Dict[str, Any]]:
        return [item.to_dict() for item in self.config_manager.items.values()]


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="myCobot抓取系统")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="机械臂串口")
    parser.add_argument("--baudrate", type=int, default=115200, help="波特率")
    parser.add_argument("--camera", type=int, default=0, help="相机ID")
    parser.add_argument("--target", type=int, default=None, help="目标ArUco ID")
    parser.add_argument("--config-dir", type=str, default="config", help="配置目录")
    
    args = parser.parse_args()
    
    system = GraspSystem(
        config_dir=args.config_dir,
        port=args.port,
        baudrate=args.baudrate,
        camera_id=args.camera
    )
    
    try:
        init_result = system.initialize()
        if init_result.status != TaskStatus.SUCCESS:
            print(f"初始化失败: {init_result.message}")
            return
        
        if args.target is not None:
            result = system.grasp_item(args.target)
            print(f"抓取结果: {result.message}")
        else:
            print("可用物品列表:")
            for item in system.list_items():
                print(f"  - ID: {item['aruco_id']}, 名称: {item['name']}")
            print("\n使用 --target <ID> 指定要抓取的物品")
        
        summary = system.get_summary()
        print(f"\n任务统计: 成功 {summary['success_count']}/{summary['total_tasks']}")
        
    finally:
        system.shutdown()


if __name__ == "__main__":
    main()
