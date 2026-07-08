#!/usr/bin/env python3
"""
D435相机拍照程序
拍摄RGB图和深度图，用于测试qwen_vl_server的识别效果

支持两种相机类型：
- arm: 机械臂相机 (序列号: 152222070872)
- car: 车相机 (需要指定序列号或自动检测)

输出格式与 test_qwen_vl_detection.py 相对应：
- RGB图: .jpg 格式
- 深度图: .npy 格式（float32，单位：米）

使用方法：
机械臂相机：
  python3 capture_d435.py --camera-type arm --output-dir ./captured_arm

车相机：
  python3 capture_d435.py --camera-type car --output-dir ./captured_car --serial <车相机序列号>

操作说明：
- 按 's' 或 空格 键拍照
- 按 'q' 或 ESC 键退出
- 按 'a' 键连续拍照（每秒一张）
- 按 'r' 键停止连续拍照
"""

import cv2
import numpy as np
import os
import argparse
from datetime import datetime

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    rs = None
    print("[ERROR] pyrealsense2未安装，请运行: pip install pyrealsense2")
    exit(1)


ARM_CAMERA_SERIAL = '152222070872'


class D435Capture:
    def __init__(self, output_dir: str = "./captured", 
                 width: int = 640, height: int = 480, fps: int = 30,
                 serial_number: str = None,
                 camera_type: str = 'arm',
                 prefix: str = None):
        self.output_dir = output_dir
        self.width = width
        self.height = height
        self.fps = fps
        self.serial_number = serial_number
        self.camera_type = camera_type
        self.prefix = prefix or camera_type
        
        self.pipeline = None
        self.profile = None
        self.align = None
        self.depth_scale = 1.0
        
        os.makedirs(output_dir, exist_ok=True)
        
        self._initialize()
    
    def _initialize(self):
        print("[INFO] 初始化D435相机...")
        print(f"[INFO] 相机类型: {self.camera_type}")
        
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        if self.serial_number:
            config.enable_device(self.serial_number)
            print(f"[INFO] 指定设备序列号: {self.serial_number}")
        elif self.camera_type == 'arm':
            config.enable_device(ARM_CAMERA_SERIAL)
            print(f"[INFO] 使用机械臂相机序列号: {ARM_CAMERA_SERIAL}")
        
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        
        self.profile = self.pipeline.start(config)
        
        device = self.profile.get_device()
        device_serial = device.get_info(rs.camera_info.serial_number)
        device_name = device.get_info(rs.camera_info.name)
        
        depth_sensor = device.first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        self.align = rs.align(rs.stream.color)
        
        color_stream = self.profile.get_stream(rs.stream.color)
        intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        
        print(f"[INFO] D435相机初始化成功")
        print(f"[INFO]   设备名称: {device_name}")
        print(f"[INFO]   设备序列号: {device_serial}")
        print(f"[INFO]   分辨率: {self.width}x{self.height}")
        print(f"[INFO]   帧率: {self.fps} FPS")
        print(f"[INFO]   深度比例: {self.depth_scale}")
        print(f"[INFO]   内参: fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")
        print(f"[INFO]   光心: cx={intrinsics.ppx:.2f}, cy={intrinsics.ppy:.2f}")
    
    def get_frames(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        
        if not color_frame or not depth_frame:
            return None, None
        
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        
        return color_image, depth_image
    
    def depth_to_meters(self, depth_image: np.ndarray) -> np.ndarray:
        return depth_image.astype(np.float32) * self.depth_scale
    
    def visualize_depth(self, depth_image: np.ndarray) -> np.ndarray:
        depth_m = self.depth_to_meters(depth_image)
        
        valid_mask = (depth_m > 0.1) & (depth_m < 10.0)
        
        if np.any(valid_mask):
            min_d = np.min(depth_m[valid_mask])
            max_d = np.max(depth_m[valid_mask])
            
            depth_normalized = np.zeros_like(depth_m)
            depth_normalized[valid_mask] = (depth_m[valid_mask] - min_d) / (max_d - min_d + 0.001)
            
            depth_colored = (depth_normalized * 255).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_colored, cv2.COLORMAP_JET)
        else:
            depth_colored = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        return depth_colored
    
    def save_capture(self, color_image: np.ndarray, depth_image: np.ndarray, 
                     custom_prefix: str = None) -> dict:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        file_prefix = custom_prefix or self.prefix
        filename_base = f"{file_prefix}_{timestamp}"
        
        rgb_path = os.path.join(self.output_dir, f"{filename_base}_rgb.jpg")
        cv2.imwrite(rgb_path, color_image)
        
        depth_m = self.depth_to_meters(depth_image)
        depth_npy_path = os.path.join(self.output_dir, f"{filename_base}_depth.npy")
        np.save(depth_npy_path, depth_m)
        
        depth_vis = self.visualize_depth(depth_image)
        depth_vis_path = os.path.join(self.output_dir, f"{filename_base}_depth_vis.jpg")
        cv2.imwrite(depth_vis_path, depth_vis)
        
        depth_uint16_path = os.path.join(self.output_dir, f"{filename_base}_depth_uint16.png")
        cv2.imwrite(depth_uint16_path, depth_image)
        
        meta_path = os.path.join(self.output_dir, f"{filename_base}_meta.txt")
        with open(meta_path, 'w') as f:
            f.write(f"camera_type={self.camera_type}\n")
            f.write(f"rgb_width={color_image.shape[1]}\n")
            f.write(f"rgb_height={color_image.shape[0]}\n")
            f.write(f"depth_width={depth_image.shape[1]}\n")
            f.write(f"depth_height={depth_image.shape[0]}\n")
            f.write(f"depth_scale={self.depth_scale}\n")
            f.write(f"depth_unit=meters\n")
            f.write(f"depth_encoding=float32\n")
            f.write(f"timestamp={timestamp}\n")
        
        print(f"[INFO] 已保存 ({self.camera_type}相机):")
        print(f"       RGB: {rgb_path}")
        print(f"       深度(NPY): {depth_npy_path}")
        print(f"       深度(可视化): {depth_vis_path}")
        print(f"       深度(UINT16): {depth_uint16_path}")
        print(f"       元数据: {meta_path}")
        
        return {
            'rgb': rgb_path,
            'depth_npy': depth_npy_path,
            'depth_vis': depth_vis_path,
            'depth_uint16': depth_uint16_path,
            'meta': meta_path
        }
    
    def stop(self):
        if self.pipeline:
            self.pipeline.stop()
            print("[INFO] D435相机已停止")


def list_devices():
    ctx = rs.context()
    devices = ctx.query_devices()
    
    print("\n可用的RealSense设备:")
    print("=" * 60)
    
    if len(devices) == 0:
        print("未检测到任何RealSense设备")
    else:
        for i, dev in enumerate(devices):
            serial = dev.get_info(rs.camera_info.serial_number)
            name = dev.get_info(rs.camera_info.name)
            fw = dev.get_info(rs.camera_info.firmware_version)
            
            camera_type = "机械臂相机" if serial == ARM_CAMERA_SERIAL else "车相机(或其他)"
            
            print(f"设备 {i+1}: [{camera_type}]")
            print(f"  名称: {name}")
            print(f"  序列号: {serial}")
            print(f"  固件版本: {fw}")
            print()
    
    print("=" * 60)
    print(f"机械臂相机序列号: {ARM_CAMERA_SERIAL}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="D435相机拍照程序")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="输出目录 (默认: ./captured_arm 或 ./captured_car)")
    parser.add_argument("--width", type=int, default=640,
                       help="图像宽度 (默认: 640)")
    parser.add_argument("--height", type=int, default=480,
                       help="图像高度 (默认: 480)")
    parser.add_argument("--fps", type=int, default=30,
                       help="帧率 (默认: 30)")
    parser.add_argument("--serial", type=str, default=None,
                       help="相机序列号 (可选，默认使用机械臂相机)")
    parser.add_argument("--camera-type", type=str, default='arm',
                       choices=['arm', 'car'],
                       help="相机类型: arm(机械臂) 或 car(车) (默认: arm)")
    parser.add_argument("--prefix", type=str, default=None,
                       help="文件名前缀 (默认: 使用相机类型)")
    parser.add_argument("--list-devices", action="store_true",
                       help="列出所有可用的RealSense设备")
    
    args = parser.parse_args()
    
    if args.list_devices:
        list_devices()
        return
    
    if args.output_dir is None:
        args.output_dir = f"./captured_{args.camera_type}"
    
    print("=" * 60)
    print(f"D435相机拍照程序 ({args.camera_type}相机)")
    print("=" * 60)
    print(f"输出目录: {args.output_dir}")
    print(f"分辨率: {args.width}x{args.height}")
    print(f"帧率: {args.fps} FPS")
    print("")
    print("操作说明:")
    print("  - 按 's' 或 空格 键: 拍照")
    print("  - 按 'a' 键: 开始连续拍照 (每秒一张)")
    print("  - 按 'r' 键: 停止连续拍照")
    print("  - 按 'q' 或 ESC 键: 退出")
    print("=" * 60)
    
    capture = D435Capture(
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        serial_number=args.serial,
        camera_type=args.camera_type,
        prefix=args.prefix
    )
    
    capture_count = 0
    auto_capture = False
    last_capture_time = 0
    
    window_name = f"D435 Capture ({args.camera_type}) - Press 's' to capture, 'q' to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width * 2, args.height)
    
    try:
        while True:
            color_image, depth_image = capture.get_frames()
            
            if color_image is None or depth_image is None:
                continue
            
            depth_vis = capture.visualize_depth(depth_image)
            
            display = np.hstack((color_image, depth_vis))
            
            depth_m = capture.depth_to_meters(depth_image)
            valid_mask = (depth_m > 0.1) & (depth_m < 10.0)
            
            if np.any(valid_mask):
                min_depth = np.min(depth_m[valid_mask])
                max_depth = np.max(depth_m[valid_mask])
                median_depth = np.median(depth_m[valid_mask])
                
                info_text = f"Depth: {min_depth:.2f}m - {max_depth:.2f}m (median: {median_depth:.2f}m)"
                cv2.putText(display, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            camera_type_text = f"Camera: {args.camera_type.upper()}"
            cv2.putText(display, camera_type_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if auto_capture:
                current_time = cv2.getTickCount() / cv2.getTickFrequency()
                if current_time - last_capture_time >= 1.0:
                    capture_count += 1
                    capture.save_capture(color_image, depth_image, prefix=f"{args.camera_type}_auto_{capture_count:03d}")
                    last_capture_time = current_time
                
                cv2.putText(display, "AUTO CAPTURE ON", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.putText(display, f"Captured: {capture_count}", (10, display.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow(window_name, display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                print("\n[INFO] 用户退出")
                break
            
            elif key == ord('s') or key == ord(' '):
                capture_count += 1
                print(f"\n[INFO] 拍照 #{capture_count}")
                saved = capture.save_capture(color_image, depth_image)
                
            elif key == ord('a'):
                auto_capture = True
                last_capture_time = cv2.getTickCount() / cv2.getTickFrequency()
                print("\n[INFO] 开始连续拍照 (每秒一张)")
                
            elif key == ord('r'):
                auto_capture = False
                print("\n[INFO] 停止连续拍照")
    
    except KeyboardInterrupt:
        print("\n[INFO] 程序被中断")
    
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        
        print("\n" + "=" * 60)
        print(f"总共拍摄: {capture_count} 张 ({args.camera_type}相机)")
        print(f"输出目录: {args.output_dir}")
        print("=" * 60)


if __name__ == "__main__":
    main()