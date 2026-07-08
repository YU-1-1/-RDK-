#!/usr/bin/env python3
import argparse
import sys
import os

from utils.logger import GraspLogger
from utils.config_manager import ConfigManager
from detection.d435_camera import D435Camera
from calibration.d435_hand_eye_calibration import (
    D435HandEyeCalibrator,
    run_interactive_d435_calibration,
    print_calibration_tips
)
from control.robot_arm import RobotArmController


def run_d435_hand_eye_calibration(config_manager: ConfigManager,
                                   logger: GraspLogger,
                                   robot_arm: RobotArmController,
                                   chessboard_size: tuple = (9, 6),
                                   square_size: float = 24.0,
                                   num_samples: int = 15,
                                   use_charuco: bool = False):
    
    logger.info("=" * 70)
    logger.info("D435手眼标定程序")
    logger.info("=" * 70)
    logger.info("")
    logger.info("优势:")
    logger.info("  - 自动获取相机内参，无需标定")
    logger.info("  - 支持多种标定方法")
    logger.info("  - 提供标定质量评估")
    logger.info("  - 支持Charuco板（更精准）")
    logger.info("")
    
    try:
        camera = D435Camera(
            logger=logger,
            width=640,
            height=480,
            fps=30
        )
        
        logger.info("D435相机已初始化")
        logger.info(f"相机内参矩阵:\n{camera.get_camera_matrix()}")
        logger.info(f"畸变系数:\n{camera.get_dist_coeffs()}")
        
        camera_params_file = os.path.join(config_manager.config_dir, "d435_camera_params.npz")
        camera.save_camera_params(camera_params_file)
        logger.info(f"相机参数已保存到: {camera_params_file}")
        
        calibrator = D435HandEyeCalibrator(
            logger=logger,
            camera=camera,
            chessboard_size=chessboard_size,
            square_size=square_size,
            use_charuco=use_charuco
        )
        
        R, t = run_interactive_d435_calibration(
            calibrator, robot_arm, num_samples
        )
        
        if R is not None and t is not None:
            try:
                config_manager.save_hand_eye_params(R, t)
                logger.info("手眼标定完成并已保存!")
            except Exception as e:
                logger.error(f"自动保存失败: {e}")
                logger.info("请使用手动保存程序保存参数")
                logger.info("运行: python3 save_d435_manual_calibration.py")
                
                print("\n" + "=" * 70)
                print("【重要】自动保存失败，请手动保存以下参数")
                print("=" * 70)
                
                print("\n【旋转矩阵 R_cam2gripper】:")
                print("rotation_matrix = np.array([")
                for i, row in enumerate(R):
                    if i < len(R) - 1:
                        print(f"    [{row[0]:.10e}, {row[1]:.10e}, {row[2]:.10e}],")
                    else:
                        print(f"    [{row[0]:.10e}, {row[1]:.10e}, {row[2]:.10e}]")
                print("])")
                
                print("\n【平移向量 t_cam2gripper (mm)】:")
                t_flat = t.flatten()
                print("translation_vector = np.array([")
                for i, val in enumerate(t_flat):
                    if i < len(t_flat) - 1:
                        print(f"    {val:.10e},")
                    else:
                        print(f"    {val:.10e}")
                print("])")
                
                print("\n请将上述参数复制到 save_d435_manual_calibration.py 文件中")
                print("=" * 70)
            
            if calibrator.calibration_quality:
                print("\n【标定质量报告】:")
                print(f"  旋转误差: {calibrator.calibration_quality.rotation_error:.6f} rad")
                print(f"  平移误差: {calibrator.calibration_quality.translation_error:.6f} mm")
                print(f"  重投影误差: {calibrator.calibration_quality.reprojection_error:.6f} mm")
                print(f"  一致性得分: {calibrator.calibration_quality.consistency_score:.6f}")
                print(f"  建议: {calibrator.calibration_quality.recommendation}")
            
            camera.stop()
            return True
        else:
            logger.error("手眼标定失败!")
            camera.stop()
            return False
            
    except Exception as e:
        logger.error(f"标定过程出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="D435手眼标定工具")
    parser.add_argument("--mode", type=str, choices=["calibrate", "tips"],
                       default="calibrate", help="运行模式")
    parser.add_argument("--port", type=str, default="/dev/ttyACM1", help="机械臂串口")
    parser.add_argument("--baudrate", type=int, default=115200, help="波特率")
    parser.add_argument("--config-dir", type=str, default="config", help="配置目录")
    parser.add_argument("--chessboard-cols", type=int, default=9, help="棋盘格列数")
    parser.add_argument("--chessboard-rows", type=int, default=6, help="棋盘格行数")
    parser.add_argument("--square-size", type=float, default=24.0, help="棋盘格每格大小(mm)")
    parser.add_argument("--num-samples", type=int, default=15, help="手眼标定样本数量")
    parser.add_argument("--use-charuco", action="store_true", help="使用Charuco板（更精准）")
    
    args = parser.parse_args()
    
    if args.mode == "tips":
        print_calibration_tips()
        return
    
    logger = GraspLogger(log_dir="logs")
    config_manager = ConfigManager(args.config_dir)
    
    chessboard_size = (args.chessboard_cols, args.chessboard_rows)
    
    logger.info("连接机械臂...")
    robot_arm = RobotArmController(args.port, args.baudrate, logger)
    connect_result = robot_arm.connect()
    
    if connect_result.status.value == "success":
        logger.info("机械臂连接成功")
        
        success = run_d435_hand_eye_calibration(
            config_manager, logger, robot_arm,
            chessboard_size, args.square_size, args.num_samples,
            args.use_charuco
        )
        
        robot_arm.disconnect()
        
        if success:
            logger.info("\n标定成功！")
            logger.info("下一步:")
            logger.info("  1. 运行色块检测抓取: python3 color_block_grasp_d435.py")
            logger.info("  2. 运行YOLO检测抓取: python3 yolo_grasp_d435.py")
        else:
            logger.error("\n标定失败，请检查:")
            logger.error("  1. 标定板是否正确放置")
            logger.error("  2. 机械臂是否正常工作")
            logger.error("  3. 相机是否正常工作")
            logger.error("  4. 参考 --mode tips 获取标定建议")
    else:
        logger.error(f"无法连接机械臂: {connect_result.message}")


if __name__ == "__main__":
    main()
