#!/usr/bin/env python3
"""机械臂连接诊断工具"""

import sys
import time
import argparse

try:
    from pymycobot import MyCobot
except ImportError:
    print("错误: pymycobot库未安装")
    print("请运行: pip install pymycobot")
    sys.exit(1)


def diagnose_robot(port: str = "/dev/ttyACM0", baudrate: int = 115200):
    print("=" * 60)
    print("机械臂连接诊断")
    print("=" * 60)
    print(f"串口: {port}")
    print(f"波特率: {baudrate}")
    print()
    
    # 1. 检查串口设备是否存在
    import os
    if not os.path.exists(port):
        print(f"❌ 串口设备不存在: {port}")
        print("可用的串口设备:")
        import glob
        devices = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
        for dev in devices:
            print(f"   - {dev}")
        return False
    else:
        print(f"✓ 串口设备存在: {port}")
    
    # 2. 尝试连接
    print("\n正在连接机械臂...")
    try:
        mc = MyCobot(port, baudrate)
        time.sleep(1)  # 等待连接稳定
        print("✓ 连接成功")
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        return False
    
    # 3. 检查电源状态
    print("\n检查电源状态...")
    try:
        power_status = mc.is_power_on()
        if power_status:
            print(f"✓ 机械臂已上电")
        else:
            print(f"❌ 机械臂未上电")
            print("提示: 请检查电源连接，然后运行 mc.power_on()")
    except Exception as e:
        print(f"⚠ 无法获取电源状态: {e}")
    
    # 4. 尝试获取坐标
    print("\n尝试获取坐标...")
    for i in range(3):
        try:
            coords = mc.get_coords()
            print(f"尝试 {i+1}: {coords}")
            
            if isinstance(coords, (list, tuple)) and len(coords) >= 6:
                print(f"✓ 成功获取坐标")
                print(f"   位置: X={coords[0]:.1f}, Y={coords[1]:.1f}, Z={coords[2]:.1f}")
                print(f"   姿态: RX={coords[3]:.1f}, RY={coords[4]:.1f}, RZ={coords[5]:.1f}")
                break
            elif isinstance(coords, int):
                print(f"⚠ 返回错误码: {coords}")
                if coords == -1:
                    print("   错误码 -1: 通常表示机械臂未响应或通信超时")
                time.sleep(0.5)
            else:
                print(f"⚠ 未知返回值: {coords}")
                time.sleep(0.5)
        except Exception as e:
            print(f"❌ 获取坐标失败: {e}")
            time.sleep(0.5)
    
    # 5. 检查版本信息
    print("\n检查固件版本...")
    try:
        version = mc.get_system_version()
        print(f"✓ 系统版本: {version}")
    except Exception as e:
        print(f"⚠ 无法获取版本: {e}")
    
    # 6. 尝试上电（如果未上电）
    print("\n检查是否可以控制...")
    try:
        angles = mc.get_angles()
        print(f"当前角度: {angles}")
    except Exception as e:
        print(f"⚠ 获取角度失败: {e}")
    
    print("\n" + "=" * 60)
    print("诊断完成")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="机械臂连接诊断")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="串口")
    parser.add_argument("--baudrate", type=int, default=115200, help="波特率")
    
    args = parser.parse_args()
    diagnose_robot(args.port, args.baudrate)
