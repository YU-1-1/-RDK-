import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config_manager import ConfigManager, ItemConfig
from utils.logger import GraspLogger


def list_items(config_manager: ConfigManager):
    print("\n已配置的物品列表:")
    print("-" * 80)
    if not config_manager.items:
        print("  (无)")
    else:
        for item in config_manager.items.values():
            print(f"\n  ArUco ID: {item.aruco_id}")
            print(f"  名称: {item.name}")
            print(f"  ArUco尺寸: {item.aruco_size * 1000:.1f} mm")
            print(f"  偏移量: ({item.offset_x * 1000:.1f}, {item.offset_y * 1000:.1f}, {item.offset_z * 1000:.1f}) mm")
            print(f"  夹爪宽度: {item.gripper_width}")
            print(f"  夹爪旋转: {item.gripper_rotation:.1f}°")
            print(f"  接近高度: {item.approach_height:.1f} mm")
    print("-" * 80)


def add_item(config_manager: ConfigManager, args):
    item = ItemConfig(
        name=args.name,
        aruco_id=args.aruco_id,
        aruco_size=args.aruco_size / 1000.0,
        offset_x=args.offset_x / 1000.0,
        offset_y=args.offset_y / 1000.0,
        offset_z=args.offset_z / 1000.0,
        gripper_width=args.gripper_width,
        gripper_rotation=args.gripper_rotation,
        approach_height=args.approach_height
    )
    
    config_manager.add_item(item)
    print(f"\n成功添加物品: {item.name} (ArUco ID: {item.aruco_id})")


def remove_item(config_manager: ConfigManager, args):
    if args.aruco_id in config_manager.items:
        item = config_manager.items[args.aruco_id]
        config_manager.remove_item(args.aruco_id)
        print(f"\n成功删除物品: {item.name} (ArUco ID: {args.aruco_id})")
    else:
        print(f"\n未找到 ArUco ID 为 {args.aruco_id} 的物品")


def show_calibration_status(config_manager: ConfigManager):
    print("\n标定状态:")
    print("-" * 40)
    if config_manager.camera_params is not None:
        print("  相机内参: 已标定 ✓")
    else:
        print("  相机内参: 未标定 ✗")
    
    if config_manager.hand_eye_params is not None:
        print("  手眼标定: 已标定 ✓")
    else:
        print("  手眼标定: 未标定 ✗")
    print("-" * 40)


def main():
    parser = argparse.ArgumentParser(description="物品配置管理工具")
    parser.add_argument("--config-dir", type=str, default="config", help="配置目录")
    
    subparsers = parser.add_subparsers(dest="command", help="子命令")
    
    list_parser = subparsers.add_parser("list", help="列出所有物品配置")
    
    add_parser = subparsers.add_parser("add", help="添加物品配置")
    add_parser.add_argument("--name", type=str, required=True, help="物品名称")
    add_parser.add_argument("--aruco-id", type=int, required=True, help="ArUco标记ID")
    add_parser.add_argument("--aruco-size", type=float, required=True, help="ArUco标记尺寸(mm)")
    add_parser.add_argument("--offset-x", type=float, default=0, help="X偏移量(mm)")
    add_parser.add_argument("--offset-y", type=float, default=0, help="Y偏移量(mm)")
    add_parser.add_argument("--offset-z", type=float, default=0, help="Z偏移量(mm)")
    add_parser.add_argument("--gripper-width", type=int, default=50, help="夹爪宽度(0-100)")
    add_parser.add_argument("--gripper-rotation", type=float, default=0, help="夹爪旋转角度(度)")
    add_parser.add_argument("--approach-height", type=float, default=50, help="接近高度(mm)")
    
    remove_parser = subparsers.add_parser("remove", help="删除物品配置")
    remove_parser.add_argument("--aruco-id", type=int, required=True, help="要删除的ArUco标记ID")
    
    status_parser = subparsers.add_parser("status", help="查看标定状态")
    
    args = parser.parse_args()
    
    config_manager = ConfigManager(args.config_dir)
    
    if args.command == "list":
        list_items(config_manager)
    elif args.command == "add":
        add_item(config_manager, args)
    elif args.command == "remove":
        remove_item(config_manager, args)
    elif args.command == "status":
        show_calibration_status(config_manager)
    else:
        list_items(config_manager)
        show_calibration_status(config_manager)


if __name__ == "__main__":
    main()
