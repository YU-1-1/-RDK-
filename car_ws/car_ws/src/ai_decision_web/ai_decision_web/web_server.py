import os
import json
import base64
import threading
import time
import cv2
import numpy as np
import requests
import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Any

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point, Twist, PoseStamped
from std_msgs.msg import String, Empty
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import MarkerArray, Marker
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener
import math

import uvicorn
from fastapi import FastAPI, WebSocket, Request, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

try:
    from ament_index_python.packages import get_package_share_directory
    HAS_AMENT = True
except ImportError:
    HAS_AMENT = False

try:
    from ai_decision_msgs.msg import TaskStatus, SemanticMap, CoverageGrid, NavResult
    HAS_CUSTOM_MSGS = True
except ImportError:
    HAS_CUSTOM_MSGS = False


# 物体类型映射表
OBJECT_TYPE_ICONS = {
    'table': '🪑',
    'chair': '💺',
    'door': '🚪',
    'desk': '🖥️',
    'cup': '🥤',
    'bottle': '🍶',
    'plant': '🌿',
    'lamp': '💡',
    'tv': '📺',
    'sofa': '🛋️',
    'bed': '🛏️',
    'book': '📚',
    'bookcase': '📖',
    'window': '🪟',
    'person': '👤',
    'cat': '🐱',
    'dog': '🐕',
    'default': '📦'
}


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.lock = threading.Lock()
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        with self.lock:
            self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        with self.lock:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
    
    async def broadcast(self, message: dict):
        with self.lock:
            connections = self.active_connections.copy()
        for connection in connections:
            try:
                await connection.send_json(message)
            except:
                pass
    
    def broadcast_sync(self, message: dict):
        loop = None
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(self.broadcast(message))
            else:
                loop.run_until_complete(self.broadcast(message))
        except RuntimeError:
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self.broadcast(message))
            except:
                pass


class ROSBridgeNode(Node):
    def __init__(self, connection_manager: ConnectionManager):
        super().__init__('ai_decision_web_bridge')
        
        self.bridge = CvBridge()
        self.connection_manager = connection_manager
        self.latest_image = None
        self.image_lock = threading.Lock()
        self.current_backend = 'qwen'
        self.current_mode = 'control'
        self.api_key = os.environ.get('AI_DECISION_API_KEY', '')
        self.latest_scan_result = None
        self.latest_result = None
        self.result_lock = threading.Lock()
        
        self.task_status = None
        self.task_status_lock = threading.Lock()
        
        self.semantic_map = None
        self.semantic_map_lock = threading.Lock()
        
        self.robot_pose = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0}
        self.robot_pose_lock = threading.Lock()
        
        self.robot_trajectory = []
        self.trajectory_max_points = 500
        
        # 新增数据
        self.latest_map = None
        self.map_lock = threading.Lock()
        
        self.latest_coverage_grid = None
        self.coverage_lock = threading.Lock()
        
        self.latest_frontiers = []
        self.frontier_lock = threading.Lock()
        
        self.llm_thoughts = []
        self.thoughts_lock = threading.Lock()
        self.max_thoughts_count = 20
        
        # 气体传感器数据
        self.gas_data = {
            'CO2': 400.0,
            'CH2O': 0.05,
            'TVOC': 0.3,
            'PM25': 35.0,
            'CH4': 2500.0,
            'Tem': 25.0,
            'Hum': 60.0,
            'SF6': 0.01
        }
        self.gas_data_lock = threading.Lock()
        self.gas_base_values = self.gas_data.copy()
        self.gas_timer = None

        # 机械臂数据
        self.latest_arm_image = None
        self.arm_image_lock = threading.Lock()
        self.arm_status = "等待机械臂连接..."
        self.arm_status_lock = threading.Lock()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )
        
        transient_local_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=10
        )
        
        self.image_sub = self.create_subscription(
            Image, '/camera/color/image_raw', self.image_callback, qos_profile)
        
        self.relative_goal_pub = self.create_publisher(Point, '/relative_goal', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.instruction_pub = self.create_publisher(String, '/ai_decision/instruction', 10)
        self.user_response_pub = self.create_publisher(String, '/ai_decision/user_response', 10)
        
        self.pause_pub = self.create_publisher(Empty, '/ai_decision/pause_task', 10)
        self.resume_pub = self.create_publisher(Empty, '/ai_decision/resume_task', 10)
        self.cancel_pub = self.create_publisher(Empty, '/ai_decision/cancel_task', 10)
        
        self.result_sub = self.create_subscription(
            String, '/ai_decision/result', self.result_callback, 10)
        
        self.relative_goal_sub = self.create_subscription(
            Point, '/relative_goal', self.relative_goal_callback, 10)
        
        if HAS_CUSTOM_MSGS:
            self.task_status_sub = self.create_subscription(
                TaskStatus, '/ai_decision/task_status', self.task_status_callback, 10)
            
            self.semantic_map_sub = self.create_subscription(
                SemanticMap, '/ai_decision/semantic_map', self.semantic_map_callback, 10)
        
        self.current_plan_sub = self.create_subscription(
            String, '/ai_decision/current_plan', self.current_plan_callback, 10)
        
        # 新增订阅
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, transient_local_qos)
        
        if HAS_CUSTOM_MSGS:
            self.coverage_grid_sub = self.create_subscription(
                CoverageGrid, '/ai_decision/coverage_grid', self.coverage_grid_callback, transient_local_qos)
        
        self.frontier_markers_sub = self.create_subscription(
            MarkerArray, '/ai_decision/frontier_markers', self.frontier_markers_callback, 10)
        
        self.ask_user_sub = self.create_subscription(
            String, '/ai_decision/ask_user', self.ask_user_callback, 10)
        
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.robot_pose_timer = self.create_timer(0.2, self.robot_pose_timer_callback)
        self.gas_timer = self.create_timer(5.0, self.gas_timer_callback)

        # 机械臂相关订阅
        self.arm_image_sub = self.create_subscription(
            Image, '/arm_camera/image_raw', self.arm_image_callback, qos_profile)
        self.arm_status_sub = self.create_subscription(
            String, '/arm_status', self.arm_status_callback, 10)

        self.get_logger().info('ROS Bridge Node started (Enhanced with Map & Coverage)')
        self.get_logger().info(f'  Custom messages available: {HAS_CUSTOM_MSGS}')

    def arm_image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self.arm_image_lock:
                self.latest_arm_image = cv_image.copy()
        except Exception as e:
            self.get_logger().error(f'Arm image conversion error: {e}')

    def arm_status_callback(self, msg):
        with self.arm_status_lock:
            self.arm_status = msg.data
        # Broadcast to WebSocket clients
        self.connection_manager.broadcast_sync({
            'type': 'arm_status',
            'status': msg.data,
            'timestamp': datetime.now().isoformat()
        })

    def get_latest_arm_image_base64(self):
        with self.arm_image_lock:
            if self.latest_arm_image is not None:
                _, buffer = cv2.imencode('.jpg', self.latest_arm_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return base64.b64encode(buffer).decode('utf-8')
        return None

    def get_arm_status(self):
        with self.arm_status_lock:
            return self.arm_status

    def gas_timer_callback(self):
        try:
            import random
            simulated = {}
            with self.gas_data_lock:
                for key, base in self.gas_base_values.items():
                    variation = (random.random() - 0.5) * 0.1
                    simulated[key] = base * (1.0 + variation)
                    self.gas_data[key] = simulated[key]
            self.connection_manager.broadcast_sync({
                'type': 'gas_update',
                'data': simulated,
                'timestamp': datetime.now().isoformat()
            })
        except Exception as e:
            self.get_logger().error(f'Gas simulation error: {e}')

    def robot_pose_timer_callback(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_link',
                rclpy.time.Time())
            
            x = transform.transform.translation.x
            y = transform.transform.translation.y
            
            q = transform.transform.rotation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            yaw_rad = math.atan2(siny_cosp, cosy_cosp)
            yaw_deg = math.degrees(yaw_rad)
            
            with self.robot_pose_lock:
                old_pose = (self.robot_pose['x'], self.robot_pose['y'])
                self.robot_pose['x'] = x
                self.robot_pose['y'] = y
                self.robot_pose['z'] = yaw_deg
                self.robot_pose['yaw'] = yaw_deg
                
                if len(self.robot_trajectory) == 0 or \
                   abs(self.robot_pose['x'] - old_pose[0]) > 0.05 or \
                   abs(self.robot_pose['y'] - old_pose[1]) > 0.05:
                    self.robot_trajectory.append({
                        'x': self.robot_pose['x'],
                        'y': self.robot_pose['y'],
                        'timestamp': datetime.now().isoformat()
                    })
                    if len(self.robot_trajectory) > self.trajectory_max_points:
                        self.robot_trajectory = self.robot_trajectory[-self.trajectory_max_points:]
            
            self.connection_manager.broadcast_sync({
                'type': 'robot_pose',
                'data': {
                    'x': x,
                    'y': y,
                    'z': yaw_deg
                },
                'timestamp': datetime.now().isoformat()
            })
        except Exception as e:
            pass

    def ask_user_callback(self, msg):
        self.get_logger().info(f'Question for user: {msg.data}')
        self.connection_manager.broadcast_sync({
            'type': 'ask_user',
            'data': {'message': msg.data},
            'timestamp': datetime.now().isoformat()
        })

    def current_plan_callback(self, msg):
        try:
            plan_data = json.loads(msg.data)
            self.connection_manager.broadcast_sync({
                'type': 'task_plan',
                'data': plan_data,
                'timestamp': datetime.now().isoformat()
            })
            self.get_logger().info(f'Received and broadcasted task plan')
        except Exception as e:
            self.get_logger().error(f'Error parsing task plan: {e}')

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self.image_lock:
                self.latest_image = cv_image.copy()
        except Exception as e:
            self.get_logger().error(f'Image conversion error: {e}')

    def result_callback(self, msg):
        self.get_logger().info(f'Result from AI Decision: {msg.data}')
        try:
            result = json.loads(msg.data)
            
            if result.get('status') == 'completed':
                with self.result_lock:
                    self.latest_result = result
                    self.get_logger().info(f'Instruction completed: {result.get("instruction", "")}')
            
            elif result.get('action') == 'scan' and result.get('success'):
                with self.result_lock:
                    self.latest_scan_result = result
                    self.latest_result = result
                    self.get_logger().info(f'Scan result updated')
            
            self.connection_manager.broadcast_sync({
                'type': 'result',
                'data': result,
                'timestamp': datetime.now().isoformat()
            })
        except Exception as e:
            self.get_logger().error(f'Error parsing result: {e}')
    
    def relative_goal_callback(self, msg):
        self.get_logger().info(f'Relative goal received: x={msg.x}, y={msg.y}, z={msg.z}')
        with self.result_lock:
            if self.latest_result is None or (self.latest_result.get('status') != 'completed' and 
                self.latest_result.get('status') != 'error'):
                self.latest_result = {
                    'status': 'completed',
                    'instruction': 'Movement completed',
                    'message': f'Robot moved to x={msg.x:.2f}, y={msg.y:.2f}, z={msg.z:.2f}'
                }
                self.get_logger().info('Movement completed flag set')
    
    def task_status_callback(self, msg):
        status_data = {
            'task_id': msg.task_id,
            'goal': msg.goal,
            'current_subtask_id': msg.current_subtask_id,
            'total_subtasks': msg.total_subtasks,
            'status': msg.status,
            'current_action': msg.current_action,
            'progress_percentage': msg.progress_percentage,
            'timestamp': msg.timestamp,
            'semantic_map_objects': msg.semantic_map_objects,
            'robot_pose': {
                'x': msg.robot_pose_x,
                'y': msg.robot_pose_y,
                'z': msg.robot_pose_z
            },
            'llm_thought': msg.error_message,
            'error_message': msg.error_message
        }
        
        with self.task_status_lock:
            self.task_status = status_data
        
        # 存储 LLM 思考
        if msg.error_message and msg.error_message.strip():
            with self.thoughts_lock:
                self.llm_thoughts.append({
                    'thought': msg.error_message,
                    'action': msg.current_action,
                    'timestamp': datetime.now().isoformat()
                })
            if len(self.llm_thoughts) > self.max_thoughts_count:
                self.llm_thoughts.pop(0)
        
        self.connection_manager.broadcast_sync({
            'type': 'task_status',
            'data': status_data,
            'timestamp': datetime.now().isoformat()
        })
        
        # 同时发送 LLM thoughts
        with self.thoughts_lock:
            if self.llm_thoughts:
                self.connection_manager.broadcast_sync({
                    'type': 'llm_thoughts',
                    'data': {'thoughts': self.llm_thoughts},
                    'timestamp': datetime.now().isoformat()
                })
        
        self.get_logger().debug(f'Task status updated: {msg.status}')
    
    def semantic_map_callback(self, msg):
        objects_list = []
        for obj in msg.objects:
            objects_list.append({
                'id': obj.id,
                'type': obj.type,
                'position': {
                    'x': obj.position_x,
                    'y': obj.position_y,
                    'z': obj.position_z
                },
                'confidence': obj.confidence,
                'last_seen': obj.last_seen,
                'description': obj.description,
                'icon': OBJECT_TYPE_ICONS.get(obj.type.lower(), OBJECT_TYPE_ICONS['default'])
            })
        
        map_data = {
            'objects': objects_list,
            'total_objects': msg.total_objects,
            'timestamp': msg.timestamp,
            'robot_pose': {
                'x': msg.robot_pose_x,
                'y': msg.robot_pose_y,
                'z': msg.robot_pose_z
            }
        }
        
        with self.semantic_map_lock:
            self.semantic_map = map_data
        
        with self.robot_pose_lock:
            old_pose = (self.robot_pose['x'], self.robot_pose['y'])
            self.robot_pose['x'] = msg.robot_pose_x
            self.robot_pose['y'] = msg.robot_pose_y
            self.robot_pose['z'] = msg.robot_pose_z
            
            if len(self.robot_trajectory) == 0 or \
               abs(self.robot_pose['x'] - old_pose[0]) > 0.05 or \
               abs(self.robot_pose['y'] - old_pose[1]) > 0.05:
                self.robot_trajectory.append({
                    'x': self.robot_pose['x'],
                    'y': self.robot_pose['y'],
                    'timestamp': datetime.now().isoformat()
                })
                if len(self.robot_trajectory) > self.trajectory_max_points:
                    self.robot_trajectory = self.robot_trajectory[-self.trajectory_max_points:]
        
        self.connection_manager.broadcast_sync({
            'type': 'semantic_map',
            'data': map_data,
            'timestamp': datetime.now().isoformat()
        })
        
        self.get_logger().debug(f'Semantic map updated: {msg.total_objects} objects')

    # 新增：地图回调
    def map_callback(self, msg):
        try:
            with self.map_lock:
                self.latest_map = msg
            
            # 将地图转换为图像并通过 WebSocket 广播
            map_image = self.occupancy_grid_to_image(msg)
            if map_image:
                self.connection_manager.broadcast_sync({
                    'type': 'map_update',
                    'data': {
                        'image': map_image,
                        'info': {
                            'width': msg.info.width,
                            'height': msg.info.height,
                            'resolution': msg.info.resolution,
                            'origin_x': msg.info.origin.position.x,
                            'origin_y': msg.info.origin.position.y
                        }
                    },
                    'timestamp': datetime.now().isoformat()
                })
            
            self.get_logger().debug(f'Map updated: {msg.info.width}x{msg.info.height}')
        except Exception as e:
            self.get_logger().error(f'Map callback error: {e}')

    # 新增：覆盖层回调
    def coverage_grid_callback(self, msg):
        try:
            with self.coverage_lock:
                self.latest_coverage_grid = msg
            
            # 将覆盖层转换为图像
            coverage_image = self.coverage_grid_to_image(msg)
            if coverage_image:
                self.connection_manager.broadcast_sync({
                    'type': 'coverage_update',
                    'data': {
                        'image': coverage_image,
                        'percentage': msg.coverage_percentage,
                        'info': {
                            'width': msg.info.width,
                            'height': msg.info.height,
                            'resolution': msg.info.resolution,
                            'origin_x': msg.info.origin.position.x,
                            'origin_y': msg.info.origin.position.y
                        }
                    },
                    'timestamp': datetime.now().isoformat()
                })
            
            self.get_logger().debug(f'Coverage updated: {msg.coverage_percentage*100:.1f}%')
        except Exception as e:
            self.get_logger().error(f'Coverage callback error: {e}')

    # 新增：前沿点回调
    def frontier_markers_callback(self, msg):
        try:
            frontiers = []
            for marker in msg.markers:
                if marker.type == Marker.SPHERE:
                    frontiers.append({
                        'id': marker.id,
                        'x': marker.pose.position.x,
                        'y': marker.pose.position.y,
                        'z': marker.pose.position.z,
                        'type': 'sphere'
                    })
                elif marker.type == Marker.TEXT_VIEW_FACING:
                    # 找到对应的前沿点并添加文本
                    for f in frontiers:
                        if f['id'] == marker.id - 1000:
                            f['label'] = marker.text
                            break
            
            with self.frontier_lock:
                self.latest_frontiers = frontiers
            
            self.connection_manager.broadcast_sync({
                'type': 'frontier_update',
                'data': {'frontiers': frontiers},
                'timestamp': datetime.now().isoformat()
            })
            
            self.get_logger().debug(f'Frontiers updated: {len(frontiers)}')
        except Exception as e:
            self.get_logger().error(f'Frontier callback error: {e}')

    # 辅助函数：将 OccupancyGrid 转换为图像
    def occupancy_grid_to_image(self, grid_msg):
        try:
            width = grid_msg.info.width
            height = grid_msg.info.height
            data = np.array(grid_msg.data, dtype=np.int8)
            
            # 创建灰度图像
            img = np.zeros((height, width, 3), dtype=np.uint8)
            
            for i in range(height):
                for j in range(width):
                    idx = i * width + j
                    val = data[idx]
                    if val == -1:
                        img[i, j] = [128, 128, 128]
                    elif val < 50:
                        img[i, j] = [255, 255, 255]
                    else:
                        img[i, j] = [0, 0, 0]
            
            # 翻转图像（地图坐标系通常原点在左下角）
            img = cv2.flip(img, 0)
            
            _, buffer = cv2.imencode('.png', img)
            return base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            self.get_logger().error(f'Grid to image error: {e}')
            return None

    # 辅助函数：将 CoverageGrid 转换为图像
    def coverage_grid_to_image(self, coverage_msg):
        try:
            width = coverage_msg.info.width
            height = coverage_msg.info.height
            data = np.array(coverage_msg.data, dtype=np.int8)
            
            # 创建 RGBA 图像
            img = np.zeros((height, width, 4), dtype=np.uint8)
            
            for i in range(height):
                for j in range(width):
                    idx = i * width + j
                    val = data[idx]
                    if val == -1:
                        # 未扫描 - 透明
                        img[i, j] = [0, 0, 0, 0]
                    else:
                        # 已扫描 - 半透明蓝色
                        alpha = int(255 * 0.5)
                        img[i, j] = [255, 100, 100, alpha]
            
            # 翻转图像
            img = cv2.flip(img, 0)
            
            _, buffer = cv2.imencode('.png', img)
            return base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            self.get_logger().error(f'Coverage to image error: {e}')
            return None

    def get_latest_image_base64(self):
        with self.image_lock:
            if self.latest_image is not None:
                _, buffer = cv2.imencode('.jpg', self.latest_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return base64.b64encode(buffer).decode('utf-8')
        return None

    def get_latest_image_cv(self):
        with self.image_lock:
            if self.latest_image is not None:
                return self.latest_image.copy()
        return None

    def send_instruction(self, instruction):
        msg = String()
        msg.data = json.dumps({"instruction": instruction})
        self.instruction_pub.publish(msg)
        self.get_logger().info(f'Sent instruction to AI Decision: {instruction}')

    def send_user_response(self, response):
        msg = String()
        msg.data = response
        self.user_response_pub.publish(msg)
        self.get_logger().info(f'Sent user response: {response}')

    def send_move_command(self, distance_cm, forward=True):
        msg = Point()
        msg.x = distance_cm / 100.0 if forward else -distance_cm / 100.0
        msg.y = 0.0
        msg.z = 0.0
        self.relative_goal_pub.publish(msg)
        self.get_logger().info(f'Sent move command: {msg.x} m')

    def send_turn_command(self, angle_deg, left=True):
        msg = Point()
        msg.x = 0.0
        msg.y = 0.0
        msg.z = float(angle_deg if left else -angle_deg)
        self.relative_goal_pub.publish(msg)
        self.get_logger().info(f'Sent turn command: {msg.z} deg')

    def send_cmd_vel(self, linear_x=0.0, angular_z=0.0):
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self.cmd_vel_pub.publish(msg)

    def send_pause(self):
        msg = Empty()
        self.pause_pub.publish(msg)
        self.get_logger().info('Sent pause command')

    def send_resume(self):
        msg = Empty()
        self.resume_pub.publish(msg)
        self.get_logger().info('Sent resume command')

    def send_cancel(self):
        msg = Empty()
        self.cancel_pub.publish(msg)
        self.get_logger().info('Sent cancel command')

    def get_task_status(self):
        with self.task_status_lock:
            return self.task_status

    def get_semantic_map(self):
        with self.semantic_map_lock:
            return self.semantic_map

    def get_robot_pose(self):
        with self.robot_pose_lock:
            return self.robot_pose.copy()

    def get_robot_trajectory(self):
        with self.robot_pose_lock:
            return self.robot_trajectory.copy()

    def get_llm_thoughts(self):
        with self.thoughts_lock:
            return self.llm_thoughts.copy()

    def check_robot_online(self):
        try:
            publishers = self.count_publishers('/ai_decision/task_status')
            return publishers > 0
        except Exception as e:
            self.get_logger().error(f'Error checking robot status: {e}')
            return False


ros_node = None
connection_manager = ConnectionManager()


def get_prompts_dir():
    if HAS_AMENT:
        try:
            pkg_share = get_package_share_directory('ai_decision_core')
            return os.path.join(pkg_share, 'prompts')
        except:
            pass
    return '/home/mox22/nav2_ws/src/ai_decision_core/prompts'


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_static_dir():
    if HAS_AMENT:
        try:
            pkg_share = get_package_share_directory('ai_decision_web')
            static_path = os.path.join(pkg_share, 'static')
            if os.path.exists(static_path):
                return static_path
        except:
            pass
    src_static = os.path.join(os.path.dirname(__file__), '..', 'static')
    if os.path.exists(src_static):
        return src_static
    return src_static


@app.get("/")
async def read_index():
    static_dir = get_static_dir()
    return FileResponse(os.path.join(static_dir, 'index.html'))


@app.get("/static/js/main.js")
async def get_main_js():
    static_dir = get_static_dir()
    return FileResponse(os.path.join(static_dir, 'js', 'main.js'))


@app.get("/static/css/style.css")
async def get_style_css():
    static_dir = get_static_dir()
    return FileResponse(os.path.join(static_dir, 'css', 'style.css'))


@app.get("/v1/ros/video")
async def get_video():
    if ros_node is None:
        return JSONResponse({"frame": None})

    frame_base64 = ros_node.get_latest_image_base64()
    if frame_base64:
        return {"frame": frame_base64}
    return {"frame": None}


@app.get("/v1/ros/arm_video")
async def get_arm_video():
    if ros_node is None:
        return JSONResponse({"frame": None})

    frame_base64 = ros_node.get_latest_arm_image_base64()
    if frame_base64:
        return {"frame": frame_base64}
    return {"frame": None}


@app.get("/v1/ros/arm_status")
async def get_arm_status_api():
    if ros_node is None:
        return JSONResponse({"status": "ROS节点未初始化"})

    status = ros_node.get_arm_status()
    return {"status": status}


@app.post("/v1/ros/screenshot")
async def take_screenshot():
    if ros_node is None:
        return JSONResponse({"success": False, "message": "ROS node not initialized"})
    
    cv_image = ros_node.get_latest_image_cv()
    if cv_image is not None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.jpg"
        filepath = os.path.join("/tmp", filename)
        cv2.imwrite(filepath, cv_image)
        return {"success": True, "path": filepath}
    return {"success": False, "message": "No image available"}


@app.post("/v1/user_response")
async def post_user_response(request: Request):
    data = await request.json()
    response_text = data.get("response", "")
    if not response_text:
        return JSONResponse(content={"status": "error", "message": "Empty response"}, status_code=400)
    
    if ros_node:
        ros_node.send_user_response(response_text)
    
    return {"status": "success", "message": "User response published"}


@app.post("/v1/control")
async def control_api(req: Request):
    data = await req.json()
    instruction = data.get("instruction", "")
    
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    ros_node.send_instruction(instruction)
    
    return {"status": "instruction_sent", "instruction": instruction}


@app.post("/v1/backend/switch")
async def backend_switch(req: Request):
    data = await req.json()
    backend = data.get("backend", "qwen")
    
    if ros_node:
        ros_node.current_backend = backend
    
    return {"success": True, "backend": backend}


@app.post("/v1/mode/switch")
async def mode_switch(req: Request):
    data = await req.json()
    mode = data.get("mode", "control")
    
    if ros_node:
        ros_node.current_mode = mode
    
    return {"success": True, "mode": mode}


@app.post("/v1/config/api")
async def config_api(req: Request):
    data = await req.json()
    api_key = data.get("qwen_api_key", "")
    
    if ros_node:
        ros_node.api_key = api_key
        os.environ['AI_DECISION_API_KEY'] = api_key
    
    return {"success": True}


def get_chat_prompt():
    if HAS_AMENT:
        try:
            pkg_share = get_package_share_directory('ai_decision_core')
            prompt_path = os.path.join(pkg_share, 'prompts', 'chat_prompt.txt')
            if os.path.exists(prompt_path):
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except:
            pass
    return os.path.join(os.path.dirname(__file__), '..', '..', 'ai_decision_core', 'prompts', 'chat_prompt.txt')


def call_llm_api(message, api_key, backend='qwen'):
    prompt_template = get_chat_prompt()
    prompt = prompt_template.replace('{USER_MESSAGE}', message)
    
    if backend == 'qwen':
        url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        body = {
            "model": "qwen-plus",
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": message}
            ],
            "temperature": 0.7
        }
    else:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": message}
            ],
            "temperature": 0.7
        }
    
    try:
        response = requests.post(url, json=body, headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error calling LLM API: {str(e)}"


@app.post("/v1/chat")
async def chat_api(req: Request):
    data = await req.json()
    content = data.get("content", "") or data.get("instruction", "")
    
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    if ros_node.current_mode == 'control':
        ros_node.send_instruction(content)
        return {"reply": f"[Control Mode] 指令已发送: {content}"}
    else:
        reply = call_llm_api(content, ros_node.api_key, ros_node.current_backend)
        return {"reply": reply}


@app.post("/v1/asr")
async def asr_api():
    return {"text": ""}


@app.get("/v1/task/status")
async def get_task_status():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    status = ros_node.get_task_status()
    if status:
        return {"success": True, "status": status}
    return {"success": False, "error": "No task status available"}


@app.get("/v1/semantic/map")
async def get_semantic_map():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    map_data = ros_node.get_semantic_map()
    if map_data:
        return {"success": True, "map": map_data}
    return {"success": False, "error": "No semantic map available"}


@app.get("/v1/robot/pose")
async def get_robot_pose():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    pose = ros_node.get_robot_pose()
    return {"success": True, "pose": pose}


@app.get("/v1/robot/trajectory")
async def get_robot_trajectory():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    trajectory = ros_node.get_robot_trajectory()
    return {"success": True, "trajectory": trajectory}


@app.get("/v1/llm/thoughts")
async def get_llm_thoughts():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    thoughts = ros_node.get_llm_thoughts()
    return {"success": True, "thoughts": thoughts}


@app.post("/v1/task/pause")
async def pause_task():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    ros_node.send_pause()
    return {"success": True, "message": "Pause command sent"}


@app.post("/v1/task/resume")
async def resume_task():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    ros_node.send_resume()
    return {"success": True, "message": "Resume command sent"}


@app.post("/v1/task/cancel")
async def cancel_task():
    if ros_node is None:
        return JSONResponse({"error": "ROS node not initialized"}, status_code=500)
    
    ros_node.send_cancel()
    return {"success": True, "message": "Cancel command sent"}


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await connection_manager.connect(websocket)
    try:
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id,
            "message": "WebSocket connected successfully",
            "timestamp": datetime.now().isoformat()
        })
        
        if ros_node:
            task_status = ros_node.get_task_status()
            if task_status:
                await websocket.send_json({
                    "type": "task_status",
                    "data": task_status,
                    "timestamp": datetime.now().isoformat()
                })
            
            semantic_map = ros_node.get_semantic_map()
            if semantic_map:
                await websocket.send_json({
                    "type": "semantic_map",
                    "data": semantic_map,
                    "timestamp": datetime.now().isoformat()
                })
            
            robot_pose = ros_node.get_robot_pose()
            await websocket.send_json({
                "type": "robot_pose",
                "data": robot_pose,
                "timestamp": datetime.now().isoformat()
            })
            
            llm_thoughts = ros_node.get_llm_thoughts()
            if llm_thoughts:
                await websocket.send_json({
                    "type": "llm_thoughts",
                    "data": {"thoughts": llm_thoughts},
                    "timestamp": datetime.now().isoformat()
                })
        
        while True:
            try:
                robot_online = False
                if ros_node:
                    robot_online = ros_node.check_robot_online()
                
                data = await asyncio.wait_for(websocket.receive_text(), timeout=2.0)
                try:
                    message = json.loads(data)
                    msg_type = message.get("type", "unknown")
                    
                    if msg_type == "ping":
                        await websocket.send_json({
                            "type": "pong",
                            "robot_online": robot_online,
                            "timestamp": datetime.now().isoformat()
                        })
                    elif msg_type == "get_status":
                        if ros_node:
                            task_status = ros_node.get_task_status()
                            if task_status:
                                await websocket.send_json({
                                    "type": "task_status",
                                    "data": task_status,
                                    "robot_online": robot_online,
                                    "timestamp": datetime.now().isoformat()
                                })
                    elif msg_type == "get_semantic_map":
                        if ros_node:
                            semantic_map = ros_node.get_semantic_map()
                            if semantic_map:
                                await websocket.send_json({
                                    "type": "semantic_map",
                                    "data": semantic_map,
                                    "robot_online": robot_online,
                                    "timestamp": datetime.now().isoformat()
                                })
                    elif msg_type == "get_robot_pose":
                        if ros_node:
                            robot_pose = ros_node.get_robot_pose()
                            await websocket.send_json({
                                "type": "robot_pose",
                                "data": robot_pose,
                                "robot_online": robot_online,
                                "timestamp": datetime.now().isoformat()
                            })
                    elif msg_type == "get_llm_thoughts":
                        if ros_node:
                            llm_thoughts = ros_node.get_llm_thoughts()
                            await websocket.send_json({
                                "type": "llm_thoughts",
                                "data": {"thoughts": llm_thoughts},
                                "robot_online": robot_online,
                                "timestamp": datetime.now().isoformat()
                            })
                except json.JSONDecodeError:
                    pass
            except asyncio.TimeoutError:
                robot_online = False
                if ros_node:
                    robot_online = ros_node.check_robot_online()
                    
                await websocket.send_json({
                    "type": "heartbeat",
                    "robot_online": robot_online,
                    "timestamp": datetime.now().isoformat()
                })
    except WebSocketDisconnect:
        connection_manager.disconnect(websocket)
    except Exception as e:
        connection_manager.disconnect(websocket)


@app.post("/v1/test/move")
async def test_move(req: Request):
    data = await req.json()
    distance_cm = data.get("distance_cm", 10)
    forward = data.get("forward", True)
    
    if ros_node:
        ros_node.send_move_command(distance_cm, forward)
        return {"success": True, "command": f"move {'forward' if forward else 'backward'} {distance_cm}cm"}
    return {"success": False, "error": "ROS node not initialized"}


@app.post("/v1/test/turn")
async def test_turn(req: Request):
    data = await req.json()
    angle_deg = data.get("angle_deg", 15)
    left = data.get("left", True)
    
    if ros_node:
        ros_node.send_turn_command(angle_deg, left)
        return {"success": True, "command": f"turn {'left' if left else 'right'} {angle_deg}deg"}
    return {"success": False, "error": "ROS node not initialized"}


@app.post("/v1/test/scan")
async def test_scan():
    if ros_node is None:
        return {"success": False, "message": "ROS node not initialized"}
    
    cv_image = ros_node.get_latest_image_cv()
    if cv_image is None:
        return {"success": False, "message": "No image available"}
    
    return {
        "success": True,
        "message": "Image captured",
        "image_shape": list(cv_image.shape)
    }


@app.post("/v1/manual/dialog")
async def manual_dialog(req: Request):
    data = await req.json()
    message = data.get("message", "")
    image_base64 = data.get("image", None)
    
    if not message:
        return JSONResponse({"status": "error", "message": "Empty message"}, status_code=400)
    
    dialog_data = {
        "type": "manual_dialog",
        "data": {
            "message": message,
            "image": image_base64,
            "timestamp": datetime.now().isoformat()
        },
        "timestamp": datetime.now().isoformat()
    }
    
    connection_manager.broadcast_sync(dialog_data)
    
    return {"status": "success", "message": "Manual dialog broadcasted"}


@app.post("/v1/manual/status")
async def manual_status(req: Request):
    data = await req.json()
    status = data.get("status", "executing")
    action = data.get("action", "explore")
    thought = data.get("thought", "")
    
    status_data = {
        "task_id": "manual_task_" + str(int(time.time())),
        "goal": "手动测试任务",
        "status": status,
        "current_action": action,
        "progress_percentage": 0.0,
        "timestamp": datetime.now().isoformat(),
        "robot_pose": ros_node.get_robot_pose() if ros_node else {"x": 0, "y": 0, "z": 0},
        "llm_thought": thought,
        "error_message": thought
    }
    
    if ros_node:
        with ros_node.task_status_lock:
            ros_node.task_status = status_data
        
        if thought and thought.strip():
            with ros_node.thoughts_lock:
                ros_node.llm_thoughts.append({
                    "thought": thought,
                    "action": action,
                    "timestamp": datetime.now().isoformat()
                })
                if len(ros_node.llm_thoughts) > ros_node.max_thoughts_count:
                    ros_node.llm_thoughts.pop(0)
    
    connection_manager.broadcast_sync({
        "type": "task_status",
        "data": status_data,
        "timestamp": datetime.now().isoformat()
    })
    
    connection_manager.broadcast_sync({
        "type": "llm_thoughts",
        "data": {"thoughts": ros_node.llm_thoughts if ros_node else []},
        "timestamp": datetime.now().isoformat()
    })
    
    return {"status": "success", "message": "Manual status broadcasted", "data": status_data}


@app.post("/v1/manual/clear_thoughts")
async def manual_clear_thoughts():
    if ros_node:
        with ros_node.thoughts_lock:
            ros_node.llm_thoughts.clear()
    
    connection_manager.broadcast_sync({
        "type": "llm_thoughts",
        "data": {"thoughts": []},
        "timestamp": datetime.now().isoformat()
    })
    
    return {"status": "success", "message": "LLM thoughts cleared"}


@app.post("/v1/manual/semantic_anchor")
async def manual_semantic_anchor(req: Request):
    data = await req.json()
    anchor_type = data.get("type", "unknown")
    anchor_name = data.get("name", "")
    x = data.get("x", 0.0)
    y = data.get("y", 0.0)
    z = data.get("z", 0.0)
    confidence = data.get("confidence", 1.0)
    description = data.get("description", "")
    
    if not anchor_name:
        return JSONResponse({"status": "error", "message": "Anchor name is required"}, status_code=400)
    
    OBJECT_TYPE_ICONS = {
        'chair': '🪑', 'table': '🪵', 'desk': '🪵', 'bed': '🛏️',
        'door': '🚪', 'window': '🪟', 'shelf': '📚', 'cabinet': '🗄️',
        'sofa': '🛋️', 'couch': '🛋️', 'fridge': '🧊', 'refrigerator': '🧊',
        'tv': '📺', 'television': '📺', 'lamp': '💡', 'light': '💡',
        'plant': '🌿', 'flower': '🌸', 'book': '📖', 'cup': '☕',
        'bottle': '🍾', 'box': '📦', 'bag': '👜', 'person': '👤',
        'robot': '🤖', 'car': '🚗', 'bike': '🚲', 'device': '🔌',
        'power_distribution': '⚡', 'switch': '🔘', 'cable': '🔗',
        'default': '📍'
    }
    
    anchor_id = f"manual_{int(time.time())}_{anchor_name}"
    
    anchor_data = {
        'id': anchor_id,
        'type': anchor_type,
        'name': anchor_name,
        'position': {
            'x': float(x),
            'y': float(y),
            'z': float(z)
        },
        'confidence': float(confidence),
        'last_seen': datetime.now().isoformat(),
        'description': description or f"手动添加的语义锚点: {anchor_name}",
        'icon': OBJECT_TYPE_ICONS.get(anchor_type.lower(), OBJECT_TYPE_ICONS['default'])
    }
    
    if ros_node:
        with ros_node.semantic_map_lock:
            if ros_node.semantic_map is None:
                ros_node.semantic_map = {'objects': [], 'robot_pose': ros_node.robot_pose}
            ros_node.semantic_map['objects'].append(anchor_data)
    
    connection_manager.broadcast_sync({
        "type": "semantic_map",
        "data": {
            'objects': ros_node.semantic_map['objects'] if ros_node and ros_node.semantic_map else [anchor_data],
            'robot_pose': ros_node.robot_pose if ros_node else {'x': 0, 'y': 0, 'z': 0}
        },
        "timestamp": datetime.now().isoformat()
    })
    
    return {"status": "success", "message": "Semantic anchor added", "anchor": anchor_data}


@app.post("/v1/manual/clear_semantic_map")
async def manual_clear_semantic_map():
    if ros_node:
        with ros_node.semantic_map_lock:
            if ros_node.semantic_map:
                ros_node.semantic_map['objects'] = []
    
    connection_manager.broadcast_sync({
        "type": "semantic_map",
        "data": {
            'objects': [],
            'robot_pose': ros_node.robot_pose if ros_node else {'x': 0, 'y': 0, 'z': 0}
        },
        "timestamp": datetime.now().isoformat()
    })
    
    return {"status": "success", "message": "Semantic map cleared"}


@app.get("/v1/scan/result")
async def get_scan_result():
    if ros_node is None:
        return {"success": False, "message": "ROS node not initialized"}
    
    if ros_node.latest_scan_result:
        return {"success": True, "result": ros_node.latest_scan_result}
    return {"success": False, "message": "No scan result available"}


@app.get("/v1/result")
async def get_result():
    if ros_node is None:
        return {"success": False, "message": "ROS node not initialized"}
    
    with ros_node.result_lock:
        if ros_node.latest_result:
            return {"success": True, "result": ros_node.latest_result}
    return {"success": False, "error": "No result available"}


static_dir = get_static_dir()
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


def main(args=None):
    global ros_node
    
    rclpy.init(args=args)
    ros_node = ROSBridgeNode(connection_manager)
    
    spin_thread = threading.Thread(target=lambda: rclpy.spin(ros_node), daemon=True)
    spin_thread.start()
    
    print(f"Starting web server on http://0.0.0.0:5274")
    print(f"Prompts directory: {get_prompts_dir()}")
    print(f"Static directory: {static_dir}")
    print(f"WebSocket endpoint: ws://localhost:5274/ws/{{session_id}}")
    
    uvicorn.run(app, host="0.0.0.0", port=5274, log_level="info")
    
    ros_node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
