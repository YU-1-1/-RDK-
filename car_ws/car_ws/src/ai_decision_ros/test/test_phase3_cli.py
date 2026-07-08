
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Empty
from geometry_msgs.msg import PoseStamped
from ai_decision_msgs.msg import TaskStatus, NavResult
import json
import time
import threading
from tf2_ros import Buffer, TransformListener
import math

class Phase3TestNode(Node):
    def __init__(self):
        super().__init__('phase3_test_node')
        
        # Publishers
        self.instruction_pub = self.create_publisher(String, '/ai_decision/instruction', 10)
        self.cancel_pub = self.create_publisher(Empty, '/ai_decision/cancel_task', 10)
        
        # Subscribers
        self.task_status_sub = self.create_subscription(
            TaskStatus, '/ai_decision/task_status', self.task_status_callback, 10)
        
        self.nav_target_sub = self.create_subscription(
            PoseStamped, '/ai_decision/nav_target', self.nav_target_callback, 10)
            
        self.nav_result_sub = self.create_subscription(
            NavResult, '/ai_decision/nav_result', self.nav_result_callback, 10)
            
        # TF Buffer
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # State tracking
        self.task_history = []
        self.nav_targets = []
        self.nav_results = []
        self.start_pose = None
        self.current_pose = None
        self.test_start_time = None
        
        self.get_logger().info("Phase 3 Test Node Initialized")

    def task_status_callback(self, msg):
        self.get_logger().info(f"[TaskStatus] ID: {msg.task_id} | Status: {msg.status} | Progress: {msg.progress_percentage:.1f}% | Subtask: {msg.current_subtask_id}/{msg.total_subtasks} ({msg.current_action})")
        self.task_history.append(msg)

    def nav_target_callback(self, msg):
        self.get_logger().info(f"[NavTarget] Frame: {msg.header.frame_id} | Pos: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})")
        self.nav_targets.append(msg)

    def nav_result_callback(self, msg):
        self.get_logger().info(f"[NavResult] Status: {msg.status} | Message: {msg.message}")
        self.nav_results.append(msg)

    def get_robot_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            z = trans.transform.translation.z
            
            qx = trans.transform.rotation.x
            qy = trans.transform.rotation.y
            qz = trans.transform.rotation.z
            qw = trans.transform.rotation.w
            
            # Calculate yaw from quaternion
            siny_cosp = 2 * (qw * qz + qx * qy)
            cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            
            return (x, y, z, yaw)
        except Exception as e:
            return None

    def send_instruction(self, text):
        msg = String()
        msg.data = json.dumps({"instruction": text})
        self.instruction_pub.publish(msg)
        self.get_logger().info(f"Sent instruction: {text}")
        self.test_start_time = time.time()
        
        # Record start pose
        time.sleep(1.0) # Wait for TF buffer
        self.start_pose = self.get_robot_pose()
        if self.start_pose:
            self.get_logger().info(f"Start Pose: ({self.start_pose[0]:.2f}, {self.start_pose[1]:.2f}, {self.start_pose[2]:.2f}) | Yaw: {math.degrees(self.start_pose[3]):.1f}°")
        else:
            self.get_logger().warn("Could not get start pose from TF")

    def send_cancel(self):
        msg = Empty()
        self.cancel_pub.publish(msg)
        self.get_logger().info("Sent cancel command")

def run_test():
    rclpy.init()
    node = Phase3TestNode()
    
    # Spin in a separate thread
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    
    try:
        print("\n=== Test 1: Complex Move (Turn then Move) ===")
        print("Instruction: '向左转90度后前进1米'")
        
        # Wait for connections
        time.sleep(2.0)
        
        node.send_instruction("向左转90度后前进1米")
        
        # Monitor for completion (timeout 60s)
        start_time = time.time()
        completed = False
        while time.time() - start_time < 60:
            if node.task_history and node.task_history[-1].status == "completed":
                completed = True
                break
            elif node.task_history and node.task_history[-1].status == "failed":
                print(f"[FAIL] Task failed detected.")
                break
            
            time.sleep(1.0)
            
        if completed:
            print("\n[SUCCESS] Task reported as completed!")
            final_pose = node.get_robot_pose()
            if final_pose and node.start_pose:
                # Calculate relative change in start frame
                dx = final_pose[0] - node.start_pose[0]
                dy = final_pose[1] - node.start_pose[1]
                
                # Rotate dx,dy by -start_yaw to get local change
                start_yaw = node.start_pose[3]
                local_x = dx * math.cos(-start_yaw) - dy * math.sin(-start_yaw)
                local_y = dx * math.sin(-start_yaw) + dy * math.cos(-start_yaw)
                
                yaw_diff = math.degrees(final_pose[3] - node.start_pose[3])
                # Normalize yaw diff
                while yaw_diff > 180: yaw_diff -= 360
                while yaw_diff < -180: yaw_diff += 360
                
                print(f"[PHYSICAL CHECK] Local Move: x={local_x:.2f}m, y={local_y:.2f}m")
                print(f"[PHYSICAL CHECK] Yaw change: {yaw_diff:.1f}°")
                
                if 80 < yaw_diff < 100 and local_y > 0.8:
                     print("[PASS] Physical movement confirmed: Turned Left ~90° and Moved ~1m")
                elif 80 < yaw_diff < 100 and local_x > 0.8:
                     print("[WARN] Robot turned but moved in ORIGINAL x-axis direction? (x>0.8)")
                else:
                     print("[FAIL] Physical movement mismatch!")
            else:
                print("[WARN] Could not get robot pose for verification")
        else:
            print("\n[FAIL] Task timed out or did not complete.")

    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    run_test()
