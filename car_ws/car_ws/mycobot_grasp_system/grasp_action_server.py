#!/usr/bin/env python3
"""
抓取动作服务脚本
用于AI决策系统调用，执行物体抓取和释放操作
夹取使用VLM视觉抓取系统(vlm_grasp_d435.py)，释放使用轻量机械臂控制

用法：
    # 夹取指定物体
    python3 grasp_action_server.py --target "red cup"
    python3 grasp_action_server.py --target "black block"
    
    # 释放物体
    python3 grasp_action_server.py --release
    python3 grasp_action_server.py --release --location "table"

输出格式（stdout供C++解析）：
    SUCCESS: <详细信息>
    FAIL: <失败原因>

ROS话题（web画面显示）：
    /arm_camera/image_raw - 抓取过程的相机画面
    /arm_status - 抓取状态信息
"""

import sys
import os
import argparse
import signal
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_grasp(target_object: str) -> dict:
    from vlm_grasp_d435 import VLMGraspD435
    
    grasp_system = VLMGraspD435(
        target_object=target_object,
        enable_ros=True
    )
    
    result = grasp_system.run_auto(
        max_detect_attempts=10,
        detect_interval=1.0
    )
    
    return result


def run_release(location: str = "") -> dict:
    from utils.logger import GraspLogger
    from control.robot_arm import RobotArmController
    from control.gripper import GripperController
    
    logger = GraspLogger(log_dir="logs")
    
    logger.info("=" * 60)
    logger.info("释放物体模式")
    logger.info("=" * 60)
    
    if location:
        logger.info(f"目标释放位置: {location}")
    
    logger.info("连接机械臂...")
    robot_arm = RobotArmController("/dev/ttyACM_mycobot", 115200, logger)
    result = robot_arm.connect()
    if result.status.value != "success":
        logger.error(f"机械臂连接失败: {result.message}")
        return {"success": False, "message": f"机械臂连接失败: {result.message}"}
    logger.info("机械臂连接成功")
    
    gripper = GripperController(robot_arm.mycobot, logger)
    
    try:
        home_coords = [190.0, 60, 260.0, -180.0, 0.00, -90.0]
        
        logger.info("步骤1: 提升到安全高度")
        current = robot_arm.get_coords()
        if current:
            safe_pos = [current[0], current[1], 240.0, current[3], current[4], current[5]]
            result = robot_arm.send_coords(safe_pos, 30, mode=1)
            if result.status.value == "success":
                logger.info("安全高度移动成功")
            else:
                logger.warning(f"提升失败: {result.message}")
            time.sleep(2)
        
        logger.info("步骤2: 回到初始位置")
        result = robot_arm.send_coords(home_coords, 30, mode=1)
        if result.status.value != "success":
            logger.error(f"回到初始位置失败: {result.message}")
            return {"success": False, "message": f"回到初始位置失败: {result.message}"}
        time.sleep(3)
        logger.info("已到达初始位置")
        
        logger.info("步骤3: 打开夹爪释放物体")
        result = gripper.open()
        if result.status.value == "success":
            logger.info("夹爪已打开，物体已释放")
        else:
            logger.warning(f"打开夹爪失败: {result.message}")
        time.sleep(1)
        
        logger.info("步骤4: 关闭夹爪复位")
        result = gripper.close()
        if result.status.value == "success":
            logger.info("夹爪已关闭")
        else:
            logger.warning(f"关闭夹爪失败: {result.message}")
        time.sleep(1)
        
        logger.info("SUCCESS: 物体释放完成")
        return {"success": True, "message": "物体释放完成"}
    
    except Exception as e:
        logger.error(f"释放过程异常: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"success": False, "message": f"释放过程异常: {str(e)}"}
    
    finally:
        try:
            robot_arm.disconnect()
        except Exception:
            pass
        logger.info("释放模式结束")


def main():
    parser = argparse.ArgumentParser(description="抓取动作服务 - AI决策系统调用接口")
    parser.add_argument("--target", type=str, default=None,
                       help="夹取目标物体名称（英文描述，如 'red cup'）")
    parser.add_argument("--release", action="store_true",
                       help="释放模式：放下当前夹取的物体")
    parser.add_argument("--location", type=str, default="",
                       help="释放位置（可选）")
    
    args = parser.parse_args()
    
    if not args.release and not args.target:
        parser.error("夹取模式需要 --target 参数，释放模式需要 --release 参数")
    
    def signal_handler(sig, frame):
        sys.exit(1)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    if args.release:
        result = run_release(args.location)
    else:
        result = run_grasp(args.target)
    
    if result["success"]:
        print(f"SUCCESS: {result['message']}")
        sys.exit(0)
    else:
        print(f"FAIL: {result['message']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
