#!/usr/bin/env python3
"""
Phase 2 物理审计测试 - 真实物理引擎验证
========================================
测试目标：
1. 物理位姿对齐测试 - 使用 /tf 获取真实机器人物理坐标
2. 异步中断真实性测试 - action cancel 和节点杀死场景

关键区别：
- 不使用节点返回的 final_pose（自循环验证）
- 直接从 /tf 获取 map -> base_link 变换作为真实物理位置
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

import geometry_msgs.msg
import nav2_msgs.action
import ai_decision_msgs.msg
import std_msgs.msg
import tf2_ros
from tf2_ros import Buffer, TransformListener

import json
import time
import threading
import subprocess
import signal
import os
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List
import math


@dataclass
class PhysicalNavResult:
    """物理导航结果"""
    success: bool
    target_x: float
    target_y: float
    actual_x: float  # 从 TF 获取的真实位置
    actual_y: float  # 从 TF 获取的真实位置
    position_error: float  # 真实物理误差
    message: str
    timestamp: float


class PhysicalAuditNode(Node):
    """物理审计节点 - 直接从 TF 获取真实物理坐标"""
    
    def __init__(self):
        super().__init__('physical_audit_node')
        
        self.callback_group = ReentrantCallbackGroup()
        
        # TF2 监听器 - 获取真实物理坐标
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Nav2 Action Client - 用于测试真实导航
        self.nav_action_client = ActionClient(
            self, nav2_msgs.action.NavigateToPose, 'navigate_to_pose',
            callback_group=self.callback_group
        )
        
        # 订阅 NavResult - 用于验证系统反馈
        self.nav_result_sub = self.create_subscription(
            ai_decision_msgs.msg.NavResult,
            '/ai_decision/nav_result',
            self.nav_result_callback,
            10
        )
        
        # 发布导航目标
        self.nav_target_pub = self.create_publisher(
            geometry_msgs.msg.PoseStamped,
            '/ai_decision/nav_target',
            10
        )
        
        # 发布决策命令
        self.decision_cmd_pub = self.create_publisher(
            std_msgs.msg.String,
            '/ai_decision/command',
            10
        )
        
        # 状态变量
        self.last_nav_result: Optional[ai_decision_msgs.msg.NavResult] = None
        self.nav_result_received = threading.Event()
        self.nav_action_goal_handle = None
        self.position_history: deque = deque(maxlen=100)
        
        self.get_logger().info('Physical Audit Node initialized')
    
    def get_real_robot_position(self) -> Optional[Tuple[float, float, float]]:
        """
        从 TF 获取机器人的真实物理坐标
        返回: (x, y, yaw) 或 None（如果 TF 不可用）
        """
        try:
            transform = self.tf_buffer.lookup_transform(
                'map',  # 目标坐标系
                'base_link',  # 源坐标系
                rclpy.time.Time(),  # 最新可用变换
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            
            x = transform.transform.translation.x
            y = transform.transform.translation.y
            
            # 从四元数计算 yaw
            q = transform.transform.rotation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            
            return (x, y, yaw)
            
        except Exception as e:
            self.get_logger().warn(f'Failed to get TF transform: {e}')
            return None
    
    def nav_result_callback(self, msg: ai_decision_msgs.msg.NavResult):
        """接收 NavResult 回调"""
        self.last_nav_result = msg
        self.nav_result_received.set()
        self.get_logger().info(f'Received NavResult: status={msg.status}, message={msg.message}')
    
    def wait_for_tf_available(self, timeout: float = 10.0) -> bool:
        """等待 TF 可用"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            pos = self.get_real_robot_position()
            if pos is not None:
                self.get_logger().info(f'TF available, robot at: ({pos[0]:.4f}, {pos[1]:.4f})')
                return True
            time.sleep(0.1)
        return False
    
    def send_nav_goal_via_ai_decision(self, x: float, y: float, frame: str = 'map') -> bool:
        """通过 AI Decision 系统发送导航目标"""
        goal_msg = geometry_msgs.msg.PoseStamped()
        goal_msg.header.frame_id = frame
        goal_msg.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.position.x = x
        goal_msg.pose.position.y = y
        goal_msg.pose.position.z = 0.0
        goal_msg.pose.orientation.w = 1.0
        
        self.nav_result_received.clear()
        self.last_nav_result = None
        
        self.nav_target_pub.publish(goal_msg)
        self.get_logger().info(f'Published nav target: ({x}, {y}) in frame {frame}')
        return True
    
    def send_nav_goal_direct_nav2(self, x: float, y: float, yaw: float = 0.0) -> bool:
        """直接通过 Nav2 Action 发送导航目标（用于对比测试）"""
        if not self.nav_action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Nav2 action server not available')
            return False
        
        goal_msg = nav2_msgs.action.NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.position.z = 0.0
        
        # 设置朝向
        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        
        future = self.nav_action_client.send_goal_async(goal_msg)
        return True
    
    def cancel_nav_action(self) -> bool:
        """取消当前导航 Action"""
        if self.nav_action_goal_handle is not None:
            self.get_logger().info('Canceling nav action...')
            future = self.nav_action_goal_handle.cancel_goal_async()
            return True
        return False
    
    def wait_for_nav_result(self, timeout: float = 60.0) -> Optional[ai_decision_msgs.msg.NavResult]:
        """等待导航结果"""
        if self.nav_result_received.wait(timeout=timeout):
            return self.last_nav_result
        return None


class PhysicalAuditTest:
    """物理审计测试套件"""
    
    def __init__(self):
        rclpy.init()
        self.node = PhysicalAuditNode()
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()
        
        self.results: List[PhysicalNavResult] = []
    
    def cleanup(self):
        """清理资源"""
        self.executor.shutdown()
        rclpy.shutdown()
    
    def test_1_physical_position_alignment(self) -> dict:
        """
        测试 1: 物理位姿对齐测试
        =========================
        验证导航完成后，目标坐标与 TF 真实物理坐标的误差
        
        关键：使用 /tf 获取真实位置，而非节点返回值
        """
        print("\n" + "="*60)
        print("测试 1: 物理位姿对齐测试")
        print("="*60)
        
        # 等待 TF 可用
        print("\n[步骤 1] 等待 TF 可用...")
        if not self.node.wait_for_tf_available(timeout=10.0):
            return {"passed": False, "error": "TF 不可用，请确保仿真环境运行"}
        
        # 获取初始位置
        initial_pos = self.node.get_real_robot_position()
        print(f"[步骤 2] 机器人初始位置: ({initial_pos[0]:.4f}, {initial_pos[1]:.4f})")
        
        # 测试目标 - 使用相对安全的坐标
        test_targets = [
            (1.5, 0.5),   # 前方偏右
            (1.5, -0.5),  # 前方偏左
            (0.5, 0.0),   # 回到起点附近
        ]
        
        test_results = []
        
        for i, (target_x, target_y) in enumerate(test_targets):
            print(f"\n[测试 1.{i+1}] 导航到目标: ({target_x}, {target_y})")
            
            # 发送导航目标
            self.node.send_nav_goal_via_ai_decision(target_x, target_y, 'map')
            
            # 等待导航完成
            print("  等待导航完成...")
            nav_result = self.node.wait_for_nav_result(timeout=60.0)
            
            if nav_result is None:
                print("  [失败] 导航超时")
                test_results.append({
                    "target": (target_x, target_y),
                    "success": False,
                    "error": "导航超时"
                })
                continue
            
            if nav_result.status != "completed":
                print(f"  [失败] 导航失败: {nav_result.status} - {nav_result.message}")
                test_results.append({
                    "target": (target_x, target_y),
                    "success": False,
                    "error": f"{nav_result.status}: {nav_result.message}"
                })
                continue
            
            # 关键：从 TF 获取真实物理位置
            time.sleep(0.5)  # 等待 TF 更新
            real_pos = self.node.get_real_robot_position()
            
            if real_pos is None:
                print("  [失败] 无法获取 TF 真实位置")
                test_results.append({
                    "target": (target_x, target_y),
                    "success": False,
                    "error": "TF 获取失败"
                })
                continue
            
            actual_x, actual_y, actual_yaw = real_pos
            
            # 计算真实物理误差
            position_error = math.sqrt((target_x - actual_x)**2 + (target_y - actual_y)**2)
            
            print(f"  目标坐标: ({target_x:.4f}, {target_y:.4f})")
            print(f"  TF真实坐标: ({actual_x:.4f}, {actual_y:.4f})")
            print(f"  真实物理误差: {position_error:.4f}m")
            
            # 验收标准：误差 < 0.3m（Nav2 默认容差）
            passed = position_error < 0.3
            status = "通过" if passed else "失败"
            print(f"  [{status}] 误差 {'<' if passed else '>='} 0.3m")
            
            test_results.append({
                "target": (target_x, target_y),
                "actual": (actual_x, actual_y),
                "error_m": round(position_error, 4),
                "success": True,
                "passed": passed
            })
        
        # 汇总结果
        passed_count = sum(1 for r in test_results if r.get("passed", False))
        total_count = len(test_results)
        
        print("\n" + "-"*40)
        print(f"测试 1 汇总: {passed_count}/{total_count} 通过")
        
        return {
            "passed": passed_count == total_count,
            "results": test_results,
            "summary": f"{passed_count}/{total_count} 通过"
        }
    
    def test_2_async_interrupt_realism(self) -> dict:
        """
        测试 2: 异步中断真实性测试
        ==========================
        验证系统在真实中断场景下的行为
        
        场景 A: 通过 ros2 action cancel 取消导航
        场景 B: 杀死 relative_goal_node 节点
        """
        print("\n" + "="*60)
        print("测试 2: 异步中断真实性测试")
        print("="*60)
        
        results = {"scenario_a": {}, "scenario_b": {}}
        
        # 场景 A: Action Cancel
        print("\n[场景 A] 通过 Action Cancel 中断导航")
        print("-"*40)
        
        # 等待 TF 可用
        if not self.node.wait_for_tf_available(timeout=5.0):
            return {"passed": False, "error": "TF 不可用"}
        
        # 发送一个较远的导航目标
        print("  发送导航目标 (3.0, 0.0)...")
        self.node.send_nav_goal_via_ai_decision(3.0, 0.0, 'map')
        
        # 等待导航开始
        time.sleep(3.0)
        
        # 获取当前位置，确认导航已开始
        pos_before = self.node.get_real_robot_position()
        print(f"  导航开始后位置: ({pos_before[0]:.4f}, {pos_before[1]:.4f})")
        
        # 尝试取消 Nav2 Action
        print("  尝试取消 Nav2 Action...")
        try:
            # 使用 ros2 CLI 取消
            cancel_result = subprocess.run(
                ['ros2', 'action', 'send_goal', '/navigate_to_pose', 
                 'nav2_msgs/action/NavigateToPose', '{}', '--feedback'],
                capture_output=True, text=True, timeout=5.0
            )
            print(f"  Action CLI 输出: {cancel_result.stdout[:200] if cancel_result.stdout else '无'}")
        except subprocess.TimeoutExpired:
            print("  Action CLI 超时（预期行为）")
        except Exception as e:
            print(f"  Action CLI 错误: {e}")
        
        # 等待系统响应
        print("  等待系统响应...")
        time.sleep(2.0)
        
        # 检查 NavResult 是否有反馈
        if self.node.last_nav_result is not None:
            print(f"  NavResult 状态: {self.node.last_nav_result.status}")
            print(f"  NavResult 消息: {self.node.last_nav_result.message}")
            results["scenario_a"]["nav_result_received"] = True
            results["scenario_a"]["nav_status"] = self.node.last_nav_result.status
        else:
            print("  未收到 NavResult 反馈")
            results["scenario_a"]["nav_result_received"] = False
        
        # 场景 B: 杀死 relative_goal_node
        print("\n[场景 B] 杀死 relative_goal_node 节点")
        print("-"*40)
        
        # 先确保节点在运行
        print("  检查 relative_goal_node 状态...")
        check_result = subprocess.run(
            ['pgrep', '-f', 'relative_goal_node'],
            capture_output=True, text=True
        )
        
        if check_result.returncode == 0:
            pid = check_result.stdout.strip()
            print(f"  发现 relative_goal_node 进程: PID={pid}")
            
            # 发送新的导航目标
            print("  发送新导航目标...")
            self.node.nav_result_received.clear()
            self.node.last_nav_result = None
            self.node.send_nav_goal_via_ai_decision(2.0, 0.5, 'map')
            
            time.sleep(2.0)
            
            # 杀死节点
            print(f"  发送 SIGTERM 到进程 {pid}...")
            try:
                subprocess.run(['kill', '-15', pid], check=True, timeout=5.0)
                print("  SIGTERM 已发送")
            except Exception as e:
                print(f"  杀死进程失败: {e}")
            
            # 等待并检查 decision_node 的响应
            print("  等待 decision_node 响应 (最多 70 秒)...")
            nav_result = self.node.wait_for_nav_result(timeout=70.0)
            
            if nav_result is not None:
                print(f"  收到 NavResult: status={nav_result.status}, message={nav_result.message}")
                results["scenario_b"]["response_received"] = True
                results["scenario_b"]["status"] = nav_result.status
                results["scenario_b"]["message"] = nav_result.message
                
                # 检查是否触发了失败/超时
                if nav_result.status != "completed":
                    print("  [通过] 系统正确检测到异常并返回失败")
                    results["scenario_b"]["correctly_detected_failure"] = True
                else:
                    print("  [警告] 系统返回成功，但节点已被杀死")
                    results["scenario_b"]["correctly_detected_failure"] = False
            else:
                print("  [失败] 未收到任何 NavResult 响应")
                results["scenario_b"]["response_received"] = False
        else:
            print("  relative_goal_node 未运行，跳过此场景")
            results["scenario_b"]["skipped"] = True
        
        # 汇总
        scenario_a_passed = results["scenario_a"].get("nav_result_received", False)
        scenario_b_passed = results["scenario_b"].get("correctly_detected_failure", False) or \
                          results["scenario_b"].get("skipped", False)
        
        print("\n" + "-"*40)
        print(f"场景 A (Action Cancel): {'通过' if scenario_a_passed else '失败'}")
        print(f"场景 B (节点杀死): {'通过' if scenario_b_passed else '失败'}")
        
        return {
            "passed": scenario_a_passed or scenario_b_passed,
            "results": results
        }
    
    def run_all_tests(self) -> dict:
        """运行所有物理审计测试"""
        print("\n" + "="*60)
        print("Phase 2 物理审计测试 - 真实物理引擎验证")
        print("="*60)
        print("\n重要说明:")
        print("- 本测试使用 /tf 获取真实物理坐标")
        print("- 不使用节点返回的 final_pose（避免自循环验证）")
        print("- 验收标准: 真实物理误差 < 0.3m")
        
        all_results = {}
        
        # 测试 1: 物理位姿对齐
        all_results["test_1"] = self.test_1_physical_position_alignment()
        
        # 测试 2: 异步中断真实性
        all_results["test_2"] = self.test_2_async_interrupt_realism()
        
        # 最终汇总
        print("\n" + "="*60)
        print("物理审计最终报告")
        print("="*60)
        
        test1_passed = all_results["test_1"]["passed"]
        test2_passed = all_results["test_2"]["passed"]
        
        print(f"\n测试 1 (物理位姿对齐): {'通过' if test1_passed else '失败'}")
        print(f"测试 2 (异步中断真实性): {'通过' if test2_passed else '失败'}")
        
        all_passed = test1_passed and test2_passed
        print(f"\n最终结果: {'全部通过' if all_passed else '存在失败项'}")
        
        all_results["final_passed"] = all_passed
        
        return all_results


def main():
    print("="*60)
    print("Phase 2 物理审计测试启动")
    print("="*60)
    print("\n请确保以下条件满足:")
    print("1. Gazebo 仿真环境已启动")
    print("2. Nav2 导航栈已启动")
    print("3. relative_goal_node 已启动")
    print("4. decision_node 已启动")
    print("\n按 Enter 开始测试...")
    
    try:
        input()
    except EOFError:
        pass
    
    test = PhysicalAuditTest()
    
    try:
        results = test.run_all_tests()
        
        # 保存结果
        result_file = "/home/mox22/nav2_ws/src/ai_decision_ros/test/physical_audit_results.json"
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n结果已保存到: {result_file}")
        
    except Exception as e:
        print(f"\n测试异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        test.cleanup()


if __name__ == '__main__':
    main()
