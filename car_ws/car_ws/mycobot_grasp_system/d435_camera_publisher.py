#!/usr/bin/env python3
"""
D435相机ROS2话题发布程序（无头模式）
功能：
1. 初始化D435深度相机
2. 发布RGB图像到ROS2话题
3. 发布状态到ROS2话题
4. 无窗口显示，纯后台运行

使用方法：
  python3 d435_camera_publisher.py [--serial <序列号>] [--width 640] [--height 480] [--fps 30]

机械臂相机（默认）：
  python3 d435_camera_publisher.py --serial 152222070872
  
  发布话题：
    /arm_camera/image_raw - RGB图像
    /arm_status           - 状态信息

车相机：
  python3 d435_camera_publisher.py --camera-type car
  
  发布话题：
    /camera/color/image_raw       - RGB图像
    /camera/depth/image_rect_raw  - 深度图像
"""

import cv2
import numpy as np
import time
import argparse
import sys
import os
import threading
import signal

os.environ['QT_QPA_PLATFORM'] = 'offscreen'

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    rs = None
    print("[ERROR] pyrealsense2未安装")
    sys.exit(1)

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from cv_bridge import CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    HAS_ROS = True
except ImportError:
    HAS_ROS = False
    print("[ERROR] ROS2未安装")


class D435CameraPublisher:
    ARM_CAMERA_SERIAL = '152222070872'
    
    ARM_TOPICS = {
        'rgb': '/arm_camera/image_raw',
        'depth': None,
        'status': '/arm_status'
    }
    
    CAR_TOPICS = {
        'rgb': '/camera/color/image_raw',
        'depth': '/camera/depth/image_rect_raw',
        'status': '/camera/status'
    }

    def __init__(self,
                 serial_number: str = None,
                 camera_type: str = 'arm',
                 width: int = 640,
                 height: int = 480,
                 fps: int = 30):

        self.serial_number = serial_number or self.ARM_CAMERA_SERIAL
        self.camera_type = camera_type
        self.width = width
        self.height = height
        self.fps = fps

        self.topics = self.ARM_TOPICS if camera_type == 'arm' else self.CAR_TOPICS

        self.pipeline = None
        self.profile = None
        self.align = None
        self.depth_scale = 0.001

        self.ros_node = None
        self.image_pub = None
        self.depth_pub = None
        self.status_pub = None
        self.bridge = None
        self.ros_thread = None

        self.running = True
        self.frame_count = 0
        self.start_time = time.time()

        print("=" * 60)
        print(f"D435相机ROS2话题发布程序 ({camera_type}相机)")
        print("=" * 60)

        if not HAS_ROS:
            print("[ERROR] ROS2未安装，无法发布话题")
            sys.exit(1)

        self._init_ros()
        self._init_camera()

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        print(f"\n[INFO] 收到信号 {signum}, 正在退出...")
        self.running = False

    def _init_ros(self):
        try:
            rclpy.init(args=None)
            self.ros_node = Node(f'd435_camera_publisher_{self.camera_type}')
            self.bridge = CvBridge()

            qos = QoSProfile(depth=1)
            qos.reliability = ReliabilityPolicy.BEST_EFFORT

            self.image_pub = self.ros_node.create_publisher(
                Image, self.topics['rgb'], qos
            )
            print(f"[INFO] 发布RGB话题: {self.topics['rgb']}")

            if self.topics['depth']:
                self.depth_pub = self.ros_node.create_publisher(
                    Image, self.topics['depth'], qos
                )
                print(f"[INFO] 发布深度话题: {self.topics['depth']}")

            self.status_pub = self.ros_node.create_publisher(
                String, self.topics['status'], 10
            )
            print(f"[INFO] 发布状态话题: {self.topics['status']}")

            self.ros_thread = threading.Thread(target=self._ros_spin, daemon=True)
            self.ros_thread.start()
            print("[INFO] ROS2节点已初始化")

        except Exception as e:
            print(f"[ERROR] ROS2初始化失败: {e}")
            sys.exit(1)

    def _ros_spin(self):
        if self.ros_node:
            rclpy.spin(self.ros_node)

    def _init_camera(self):
        print(f"[INFO] 正在初始化D435相机...")
        print(f"[INFO] 序列号: {self.serial_number}")

        try:
            self.pipeline = rs.pipeline()
            config = rs.config()

            config.enable_device(self.serial_number)

            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

            self.profile = self.pipeline.start(config)

            device = self.profile.get_device()
            device_serial = device.get_info(rs.camera_info.serial_number)
            device_name = device.get_info(rs.camera_info.name)

            self.align = rs.align(rs.stream.color)

            depth_sensor = self.profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()

            print(f"[INFO] D435相机初始化成功")
            print(f"[INFO]   设备名称: {device_name}")
            print(f"[INFO]   设备序列号: {device_serial}")
            print(f"[INFO]   分辨率: {self.width}x{self.height}")
            print(f"[INFO]   帧率: {self.fps} FPS")
            print(f"[INFO]   深度比例: {self.depth_scale}")

        except Exception as e:
            print(f"[ERROR] D435相机初始化失败: {e}")
            self.cleanup()
            sys.exit(1)

    def get_frames(self):
        if self.pipeline is None:
            return None, None

        try:
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame or not depth_frame:
                return None, None

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            return color_image, depth_image

        except Exception as e:
            print(f"[ERROR] 获取帧失败: {e}")
            return None, None

    def publish_image(self, cv_image):
        if self.image_pub and self.bridge:
            try:
                ros_image = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
                ros_image.header.stamp = self.ros_node.get_clock().now().to_msg()
                ros_image.header.frame_id = f'{self.camera_type}_camera'
                self.image_pub.publish(ros_image)
            except Exception as e:
                pass

    def publish_depth(self, depth_image):
        if self.depth_pub and self.bridge:
            try:
                ros_image = self.bridge.cv2_to_imgmsg(depth_image, encoding='16UC1')
                ros_image.header.stamp = self.ros_node.get_clock().now().to_msg()
                ros_image.header.frame_id = f'{self.camera_type}_camera_depth'
                self.depth_pub.publish(ros_image)
            except Exception as e:
                pass

    def publish_status(self, status_text):
        if self.status_pub and self.ros_node:
            try:
                msg = String()
                msg.data = status_text
                self.status_pub.publish(msg)
            except Exception as e:
                pass

    def cleanup(self):
        print("\n[INFO] 清理资源...")

        self.running = False

        if self.pipeline:
            self.pipeline.stop()
            print("[INFO] D435相机已停止")

        if self.ros_node:
            self.ros_node.destroy_node()
            rclpy.shutdown()
            print("[INFO] ROS2节点已关闭")

        elapsed = time.time() - self.start_time
        print(f"[INFO] 运行时间: {elapsed:.1f}秒")
        print(f"[INFO] 总帧数: {self.frame_count}")
        if elapsed > 0:
            print(f"[INFO] 平均帧率: {self.frame_count/elapsed:.1f} FPS")
        print("=" * 60)

    def run(self):
        print("\n[INFO] 开始发布话题（无头模式）")
        print("[INFO] 按 Ctrl+C 退出")
        print("=" * 60 + "\n")

        fps_counter = 0
        fps_start_time = time.time()
        current_fps = 0.0

        try:
            while self.running:
                color_image, depth_image = self.get_frames()

                if color_image is None or depth_image is None:
                    time.sleep(0.1)
                    continue

                self.frame_count += 1
                fps_counter += 1

                if time.time() - fps_start_time >= 1.0:
                    current_fps = fps_counter / (time.time() - fps_start_time)
                    fps_counter = 0
                    fps_start_time = time.time()
                    print(f"[INFO] FPS: {current_fps:.1f} | 帧数: {self.frame_count}")

                self.publish_image(color_image)

                if self.topics['depth']:
                    self.publish_depth(depth_image)

                status_text = f"运行中 | FPS: {current_fps:.1f} | 帧数: {self.frame_count}"
                self.publish_status(status_text)

                time.sleep(0.001)

        except Exception as e:
            print(f"[ERROR] 运行异常: {e}")
        finally:
            self.cleanup()


def list_devices():
    if not REALSENSE_AVAILABLE:
        print("[ERROR] pyrealsense2未安装")
        return

    ctx = rs.context()
    devices = ctx.query_devices()

    print("\n可用的RealSense设备:")
    print("=" * 60)

    if len(devices) == 0:
        print("未检测到任何RealSense设备")
    else:
        for i, dev in enumerate(devices):
            print(f"设备 {i+1}:")
            print(f"  名称: {dev.get_info(rs.camera_info.name)}")
            print(f"  序列号: {dev.get_info(rs.camera_info.serial_number)}")
            print(f"  固件版本: {dev.get_info(rs.camera_info.firmware_version)}")
            print()

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="D435相机ROS2话题发布程序（无头模式）")
    parser.add_argument("--serial", type=str, default=None,
                       help="相机序列号 (默认: 机械臂相机 152222070872)")
    parser.add_argument("--camera-type", type=str, default='arm',
                       choices=['arm', 'car'],
                       help="相机类型: arm(机械臂) 或 car(车) (默认: arm)")
    parser.add_argument("--width", type=int, default=640,
                       help="图像宽度 (默认: 640)")
    parser.add_argument("--height", type=int, default=480,
                       help="图像高度 (默认: 480)")
    parser.add_argument("--fps", type=int, default=30,
                       help="帧率 (默认: 30)")
    parser.add_argument("--list-devices", action="store_true",
                       help="列出所有可用的RealSense设备")

    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    try:
        publisher = D435CameraPublisher(
            serial_number=args.serial,
            camera_type=args.camera_type,
            width=args.width,
            height=args.height,
            fps=args.fps
        )

        publisher.run()

    except Exception as e:
        print(f"\n[ERROR] 程序运行失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()