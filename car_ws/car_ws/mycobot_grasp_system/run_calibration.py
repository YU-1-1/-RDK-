import cv2
import numpy as np
import argparse
import os

from utils.logger import GraspLogger, TaskStatus
from calibration.camera_calibration import CameraCalibrator, run_interactive_calibration
from calibration.hand_eye_calibration import HandEyeCalibrator, run_interactive_hand_eye_calibration
from control.robot_arm import RobotArmController
from utils.config_manager import ConfigManager


def run_camera_calibration(config_manager: ConfigManager, 
                           logger: GraspLogger,
                           camera_id: int = 0,
                           chessboard_size: tuple = (9, 6),
                           square_size: float = 25.0,
                           num_images: int = 20):
    logger.info("=" * 60)
    logger.info("相机内参标定程序")
    logger.info("=" * 60)
    logger.info("")
    logger.info("准备工作:")
    logger.info(f"  1. 准备一个 {chessboard_size[0]}x{chessboard_size[1]} 格的棋盘格")
    logger.info(f"  2. 每格大小为 {square_size}mm")
    logger.info(f"  3. 需要采集 {num_images} 张不同角度的图像")
    logger.info("")
    logger.info("操作建议:")
    logger.info("  - 棋盘格应充满画面的 1/3 到 2/3")
    logger.info("  - 从不同角度拍摄：正面、侧面、倾斜等")
    logger.info("  - 从不同距离拍摄：近景、中景、远景")
    logger.info("  - 确保棋盘格完全可见，无遮挡")
    logger.info("")
    
    calibrator = CameraCalibrator(
        logger=logger,
        chessboard_size=chessboard_size,
        square_size=square_size
    )
    
    camera_matrix, dist_coeffs = run_interactive_calibration(
        calibrator, camera_id, num_images
    )
    
    if camera_matrix is not None and dist_coeffs is not None:
        config_manager.save_camera_params(camera_matrix, dist_coeffs)
        logger.info("相机内参标定完成并已保存!")
        return True
    else:
        logger.error("相机内参标定失败!")
        return False


def run_hand_eye_calibration(config_manager: ConfigManager,
                              logger: GraspLogger,
                              robot_arm: RobotArmController,
                              camera_id: int = 0,
                              chessboard_size: tuple = (9, 6),
                              square_size: float = 25.0,
                              num_samples: int = 15):
    logger.info("=" * 60)
    logger.info("手眼标定程序")
    logger.info("=" * 60)
    logger.info("")
    
    if config_manager.camera_params is None:
        logger.error("请先完成相机内参标定!")
        return False
    
    logger.info("准备工作:")
    logger.info(f"  1. 将 {chessboard_size[0]}x{chessboard_size[1]} 格的棋盘格固定在相机视野内")
    logger.info(f"  2. 棋盘格位置固定不动")
    logger.info(f"  3. 需要移动机械臂到 {num_samples} 个不同位置")
    logger.info("")
    logger.info("操作建议:")
    logger.info("  - 机械臂移动范围要尽可能大")
    logger.info("  - 末端姿态变化要丰富（旋转不同角度）")
    logger.info("  - 确保每个位置都能清晰看到棋盘格")
    logger.info("  - 避免机械臂姿态过于相似")
    logger.info("")
    
    calibrator = HandEyeCalibrator(
        logger=logger,
        camera_matrix=config_manager.camera_params.camera_matrix,
        dist_coeffs=config_manager.camera_params.dist_coeffs,
        chessboard_size=chessboard_size,
        square_size=square_size
    )
    
    R, t = run_interactive_hand_eye_calibration(
        calibrator, robot_arm, camera_id, num_samples
    )
    
    if R is not None and t is not None:
        config_manager.save_hand_eye_params(R, t)
        logger.info("手眼标定完成并已保存!")
        return True
    else:
        logger.error("手眼标定失败!")
        return False


def generate_aruco_markers(output_dir: str = "markers",
                           dictionary_name: str = "DICT_6X6_250",
                           start_id: int = 0,
                           num_markers: int = 10,
                           marker_size: int = 200):
    from detection.aruco_detector import ArucoDetector
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"生成ArUco标记码...")
    print(f"字典: {dictionary_name}")
    print(f"ID范围: {start_id} - {start_id + num_markers - 1}")
    print(f"输出目录: {output_dir}")
    print()
    
    for i in range(num_markers):
        marker_id = start_id + i
        filepath = os.path.join(output_dir, f"aruco_{marker_id}.png")
        
        if ArucoDetector.save_marker(dictionary_name, marker_id, filepath, marker_size):
            print(f"  生成: {filepath}")
        else:
            print(f"  失败: ID {marker_id}")
    
    print()
    print("标记码生成完成!")
    print()
    print("使用说明:")
    print("  1. 打印生成的标记码图片")
    print("  2. 确保打印尺寸与配置中的 aruco_size 一致")
    print("  3. 将标记码粘贴或放置在被抓取物品上")


def main():
    parser = argparse.ArgumentParser(description="myCobot标定工具")
    parser.add_argument("--mode", type=str, choices=["camera", "handeye", "both", "markers"],
                       default="both", help="标定模式")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="机械臂串口")
    parser.add_argument("--baudrate", type=int, default=115200, help="波特率")
    parser.add_argument("--camera", type=int, default=0, help="相机ID")
    parser.add_argument("--config-dir", type=str, default="config", help="配置目录")
    parser.add_argument("--chessboard-cols", type=int, default=9, help="棋盘格列数")
    parser.add_argument("--chessboard-rows", type=int, default=6, help="棋盘格行数")
    parser.add_argument("--square-size", type=float, default=24.0, help="棋盘格每格大小(mm)")
    parser.add_argument("--num-images", type=int, default=20, help="相机标定图像数量")
    parser.add_argument("--num-samples", type=int, default=15, help="手眼标定样本数量")
    parser.add_argument("--marker-output", type=str, default="markers", help="ArUco标记输出目录")
    parser.add_argument("--marker-dict", type=str, default="DICT_6X6_250", help="ArUco字典")
    parser.add_argument("--marker-start-id", type=int, default=0, help="起始标记ID")
    parser.add_argument("--marker-count", type=int, default=10, help="生成标记数量")
    
    args = parser.parse_args()
    
    logger = GraspLogger(log_dir="logs")
    config_manager = ConfigManager(args.config_dir)
    
    chessboard_size = (args.chessboard_cols, args.chessboard_rows)
    
    if args.mode == "markers":
        generate_aruco_markers(
            output_dir=args.marker_output,
            dictionary_name=args.marker_dict,
            start_id=args.marker_start_id,
            num_markers=args.marker_count
        )
        return
    
    if args.mode in ["camera", "both"]:
        success = run_camera_calibration(
            config_manager, logger, args.camera,
            chessboard_size, args.square_size, args.num_images
        )
        if not success:
            return
    
    if args.mode in ["handeye", "both"]:
        robot_arm = RobotArmController(args.port, args.baudrate, logger)
        connect_result = robot_arm.connect()
        
        if connect_result.status == TaskStatus.SUCCESS:
            run_hand_eye_calibration(
                config_manager, logger, robot_arm, args.camera,
                chessboard_size, args.square_size, args.num_samples
            )
            robot_arm.disconnect()
        else:
            logger.error(f"无法连接机械臂: {connect_result.message}")


if __name__ == "__main__":
    main()
