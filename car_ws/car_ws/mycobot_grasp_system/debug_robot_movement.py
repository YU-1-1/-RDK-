#!/usr/bin/env python3
"""
机械臂运动调试程序
功能：
1. 检查坐标是否在有效范围内
2. 提供详细的调试信息
3. 测试不同距离的坐标响应
4. 检查机械臂状态和错误信息

根据大象机械臂官方文档：
- myCobot 280 工作半径: 280mm
- 坐标范围: X, Y, Z: -300 到 300 mm
- 姿态范围: RX, RY, RZ: -180 到 180 度
"""

import sys
import os
import time
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from control.robot_arm import RobotArmController
from utils.logger import GraspLogger, TaskStatus


class RobotMovementDebugger:
    """机械臂运动调试器"""
    
    # myCobot 280 官方规格参数
    WORKING_RADIUS = 280  # mm，工作半径
    COORD_LIMITS = {
        'x': (-300, 300),
        'y': (-300, 300),
        'z': (-300, 300),
        'rx': (-180, 180),
        'ry': (-180, 180),
        'rz': (-180, 180)
    }
    
    def __init__(self, port="/dev/ttyACM2", baudrate=115200):
        self.logger = GraspLogger(log_dir="logs")
        self.robot_arm = RobotArmController(port, baudrate, self.logger)
        
        print("=" * 70)
        print("机械臂运动调试程序")
        print("=" * 70)
        print(f"工作半径: {self.WORKING_RADIUS} mm")
        print(f"坐标范围: X,Y,Z ∈ [{self.COORD_LIMITS['x'][0]}, {self.COORD_LIMITS['x'][1]}] mm")
        print(f"姿态范围: RX,RY,RZ ∈ [{self.COORD_LIMITS['rx'][0]}, {self.COORD_LIMITS['rx'][1]}] °")
        print("=" * 70)
    
    def connect(self):
        """连接机械臂"""
        print("\n连接机械臂...")
        result = self.robot_arm.connect()
        
        if result.status == TaskStatus.SUCCESS:
            print("✓ 机械臂连接成功")
            return True
        else:
            print(f"✗ 连接失败: {result.message}")
            return False
    
    def disconnect(self):
        """断开连接"""
        self.robot_arm.disconnect()
        print("✓ 机械臂已断开")
    
    def check_coordinate_validity(self, coords):
        """检查坐标是否在有效范围内"""
        x, y, z, rx, ry, rz = coords
        
        print(f"\n【坐标有效性检查】")
        print(f"目标坐标: X={x:.1f}, Y={y:.1f}, Z={z:.1f}")
        print(f"目标姿态: RX={rx:.1f}, RY={ry:.1f}, RZ={rz:.1f}")
        
        # 检查坐标范围
        valid = True
        issues = []
        
        # 检查X范围
        if not (self.COORD_LIMITS['x'][0] <= x <= self.COORD_LIMITS['x'][1]):
            valid = False
            issues.append(f"X={x} 超出范围 [{self.COORD_LIMITS['x'][0]}, {self.COORD_LIMITS['x'][1]}]")
        
        # 检查Y范围
        if not (self.COORD_LIMITS['y'][0] <= y <= self.COORD_LIMITS['y'][1]):
            valid = False
            issues.append(f"Y={y} 超出范围 [{self.COORD_LIMITS['y'][0]}, {self.COORD_LIMITS['y'][1]}]")
        
        # 检查Z范围
        if not (self.COORD_LIMITS['z'][0] <= z <= self.COORD_LIMITS['z'][1]):
            valid = False
            issues.append(f"Z={z} 超出范围 [{self.COORD_LIMITS['z'][0]}, {self.COORD_LIMITS['z'][1]}]")
        
        # 检查姿态范围
        for name, value in [('RX', rx), ('RY', ry), ('RZ', rz)]:
            if not (self.COORD_LIMITS['rx'][0] <= value <= self.COORD_LIMITS['rx'][1]):
                valid = False
                issues.append(f"{name}={value} 超出范围 [{self.COORD_LIMITS['rx'][0]}, {self.COORD_LIMITS['rx'][1]}]")
        
        # 检查工作半径
        distance_from_base = math.sqrt(x**2 + y**2 + z**2)
        print(f"\n距离底座中心: {distance_from_base:.1f} mm")
        print(f"工作半径限制: {self.WORKING_RADIUS} mm")
        
        if distance_from_base > self.WORKING_RADIUS:
            valid = False
            issues.append(f"距离底座中心 {distance_from_base:.1f}mm 超出工作半径 {self.WORKING_RADIUS}mm")
        
        # 检查结果
        if valid:
            print("✓ 坐标在有效范围内")
        else:
            print("✗ 坐标无效:")
            for issue in issues:
                print(f"  - {issue}")
        
        return valid, issues
    
    def test_coordinate(self, coords, description=""):
        """测试单个坐标"""
        print("\n" + "=" * 70)
        if description:
            print(f"【测试】{description}")
        
        # 检查坐标有效性
        valid, issues = self.check_coordinate_validity(coords)
        
        if not valid:
            print("\n⚠ 坐标无效，跳过测试")
            return False
        
        # 获取当前坐标
        print(f"\n【当前状态】")
        current = self.robot_arm.get_coords()
        if current:
            print(f"当前坐标: X={current[0]:.1f}, Y={current[1]:.1f}, Z={current[2]:.1f}")
            
            # 计算距离
            dx = coords[0] - current[0]
            dy = coords[1] - current[1]
            dz = coords[2] - current[2]
            distance = math.sqrt(dx**2 + dy**2 + dz**2)
            print(f"目标距离: {distance:.1f} mm")
        else:
            print("无法获取当前坐标")
        
        # 发送坐标
        print(f"\n【发送坐标】")
        print(f"正在发送: {coords}")
        
        result = self.robot_arm.send_coords(coords, speed=30, mode=1)
        
        print(f"发送结果: {result.status.value}")
        print(f"返回消息: {result.message}")
        
        if result.status == TaskStatus.SUCCESS:
            print("✓ 命令发送成功")
            print("等待3秒让机械臂移动...")
            time.sleep(3)
            
            # 检查实际位置
            actual = self.robot_arm.get_coords()
            if actual:
                print(f"\n【实际位置】")
                print(f"实际坐标: X={actual[0]:.1f}, Y={actual[1]:.1f}, Z={actual[2]:.1f}")
                
                # 计算误差
                error_x = abs(actual[0] - coords[0])
                error_y = abs(actual[1] - coords[1])
                error_z = abs(actual[2] - coords[2])
                print(f"位置误差: ΔX={error_x:.1f}, ΔY={error_y:.1f}, ΔZ={error_z:.1f}")
                
                if error_x < 5 and error_y < 5 and error_z < 5:
                    print("✓ 位置准确")
                else:
                    print("⚠ 位置有偏差")
            
            return True
        else:
            print(f"✗ 发送失败: {result.message}")
            if result.error_code:
                print(f"错误码: {result.error_code}")
            return False
    
    def run_diagnostic_tests(self):
        """运行诊断测试"""
        print("\n" + "=" * 70)
        print("开始诊断测试")
        print("=" * 70)
        
        # 获取当前位置
        current = self.robot_arm.get_coords()
        if not current:
            print("✗ 无法获取当前坐标，测试中止")
            return
        
        print(f"\n当前位置: {current}")
        
        # 测试1: 近距离移动（50mm）
        test1_coords = [
            current[0] + 50,
            current[1],
            current[2],
            current[3], current[4], current[5]
        ]
        self.test_coordinate(test1_coords, "近距离移动 +50mm X")
        time.sleep(2)
        
        # 测试2: 中距离移动（100mm）
        test2_coords = [
            current[0] + 100,
            current[1],
            current[2],
            current[3], current[4], current[5]
        ]
        self.test_coordinate(test2_coords, "中距离移动 +100mm X")
        time.sleep(2)
        
        # 测试3: 远距离移动（200mm）
        test3_coords = [
            current[0] + 200,
            current[1],
            current[2],
            current[3], current[4], current[5]
        ]
        self.test_coordinate(test3_coords, "远距离移动 +200mm X")
        time.sleep(2)
        
        # 测试4: 回到初始位置
        print("\n" + "=" * 70)
        print("【测试】回到初始位置")
        home = [210.0, 114.5, 250.0, -178.98, 10.06, -131.68]
        self.test_coordinate(home, "初始位置")
    
    def interactive_test(self):
        """交互式测试"""
        print("\n" + "=" * 70)
        print("交互式坐标测试")
        print("=" * 70)
        print("输入格式: x,y,z,rx,ry,rz")
        print("示例: 200,100,200,-180,0,-180")
        print("输入 'q' 退出")
        print("=" * 70)
        
        while True:
            try:
                user_input = input("\n输入坐标 (或 'q' 退出): ").strip()
                
                if user_input.lower() == 'q':
                    break
                
                # 解析坐标
                coords = [float(x.strip()) for x in user_input.split(',')]
                
                if len(coords) != 6:
                    print(f"✗ 需要6个值，收到{len(coords)}个")
                    continue
                
                # 测试坐标
                self.test_coordinate(coords, "用户输入")
                
            except ValueError as e:
                print(f"✗ 输入格式错误: {e}")
            except Exception as e:
                print(f"✗ 错误: {e}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="机械臂运动调试程序")
    parser.add_argument("--port", type=str, default="/dev/ttyACM2",
                       help="机械臂串口 (默认: /dev/ttyACM2)")
    parser.add_argument("--baudrate", type=int, default=115200,
                       help="波特率 (默认: 115200)")
    parser.add_argument("--mode", type=str, choices=["auto", "interactive"],
                       default="auto", help="测试模式")
    
    args = parser.parse_args()
    
    # 创建调试器
    debugger = RobotMovementDebugger(args.port, args.baudrate)
    
    # 连接机械臂
    if not debugger.connect():
        print("\n无法连接机械臂，请检查:")
        print("1. 机械臂是否上电")
        print("2. 串口是否正确")
        print("3. 波特率是否匹配")
        return
    
    try:
        # 运行测试
        if args.mode == "auto":
            debugger.run_diagnostic_tests()
        else:
            debugger.interactive_test()
    
    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        # 断开连接
        debugger.disconnect()
        
        print("\n" + "=" * 70)
        print("调试完成")
        print("=" * 70)


if __name__ == "__main__":
    main()
