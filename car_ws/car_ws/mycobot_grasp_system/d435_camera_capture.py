#!/usr/bin/env python3
"""
D435相机拍照程序
功能：
1. 显示RGB和深度图像
2. 按 's' 键拍照保存
3. 自动按数字排序命名（1.jpg, 2.jpg, 3.jpg...）
4. 保存到指定文件夹

使用方法：
  python3 d435_camera_capture.py --output ./photos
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
    print("警告: pyrealsense2未安装，将使用普通摄像头")


class D435CameraCapture:
    def __init__(self, output_dir="./photos", width=640, height=480, fps=30):
        self.output_dir = output_dir
        self.width = width
        self.height = height
        self.fps = fps
        self.photo_count = 0
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"照片将保存到: {os.path.abspath(self.output_dir)}")
        
        # 查找已存在的照片，确定起始编号
        self.photo_count = self._get_existing_photo_count()
        print(f"起始编号: {self.photo_count + 1}")
        
        if REALSENSE_AVAILABLE:
            self._init_d435()
        else:
            self._init_webcam()
    
    def _get_existing_photo_count(self):
        """获取已存在的照片数量"""
        count = 0
        if os.path.exists(self.output_dir):
            for filename in os.listdir(self.output_dir):
                # 匹配数字命名的图片文件
                name, ext = os.path.splitext(filename)
                if ext.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    try:
                        num = int(name)
                        count = max(count, num)
                    except ValueError:
                        pass
        return count
    
    def _init_d435(self):
        """初始化D435相机"""
        print("正在初始化D435相机...")
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        # 配置RGB流
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        # 配置深度流
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        
        self.pipeline.start(config)
        
        # 对齐深度到颜色
        self.align = rs.align(rs.stream.color)
        
        # 获取深度比例
        profile = self.pipeline.get_active_profile()
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        print(f"D435相机已启动: {self.width}x{self.height} @ {self.fps}fps")
        print(f"深度比例: {self.depth_scale}")
    
    def _init_webcam(self):
        """初始化普通摄像头（备用）"""
        print("正在初始化普通摄像头...")
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头")
        
        print(f"普通摄像头已启动")
    
    def get_frames(self):
        """获取图像帧"""
        if REALSENSE_AVAILABLE:
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                return None, None
            
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())
            
            return color_image, depth_image
        else:
            ret, frame = self.cap.read()
            if ret:
                return frame, None
            return None, None
    
    def visualize_depth(self, depth_image):
        """深度图像可视化"""
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )
        return depth_colormap
    
    def save_photo(self, color_image, depth_image=None):
        """保存照片"""
        self.photo_count += 1
        
        # 生成文件名
        color_filename = os.path.join(self.output_dir, f"{self.photo_count}.jpg")
        
        # 保存RGB图像
        cv2.imwrite(color_filename, color_image)
        print(f"✓ 已保存: {color_filename}")
        
        # 如果存在深度图像，也保存
        if depth_image is not None:
            depth_filename = os.path.join(self.output_dir, f"{self.photo_count}_depth.png")
            depth_colormap = self.visualize_depth(depth_image)
            cv2.imwrite(depth_filename, depth_colormap)
            print(f"✓ 已保存深度图: {depth_filename}")
        
        return color_filename
    
    def add_info_overlay(self, image, depth_image=None):
        """添加信息覆盖层"""
        h, w = image.shape[:2]
        
        # 背景条
        cv2.rectangle(image, (0, 0), (w, 100), (0, 0, 0), -1)
        
        # 标题
        cv2.putText(image, "D435 Camera Capture", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 操作提示
        cv2.putText(image, "Press 's' to save | 'q' to quit", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # 已保存数量
        cv2.putText(image, f"Saved: {self.photo_count}", (10, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        # 分辨率信息
        cv2.putText(image, f"{w}x{h}", (w - 120, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return image
    
    def run(self):
        """主循环"""
        print("\n" + "=" * 60)
        print("D435相机拍照程序已启动")
        print("=" * 60)
        print("操作说明:")
        print("  - 按 's' 键: 拍照保存")
        print("  - 按 'q' 键: 退出程序")
        print("=" * 60 + "\n")
        
        # 创建显示窗口
        window_name = "D435 Camera Capture"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1200, 600)
        
        try:
            while True:
                # 获取图像
                color_image, depth_image = self.get_frames()
                
                if color_image is None:
                    print("无法获取图像")
                    continue
                
                # 创建显示图像
                display = color_image.copy()
                
                # 添加信息覆盖层
                display = self.add_info_overlay(display, depth_image)
                
                # 如果有深度图像，创建组合显示
                if depth_image is not None:
                    depth_colormap = self.visualize_depth(depth_image)
                    depth_colormap = self.add_info_overlay(depth_colormap, depth_image)
                    
                    # 水平拼接
                    combined = np.hstack((display, depth_colormap))
                    cv2.imshow(window_name, combined)
                else:
                    cv2.imshow(window_name, display)
                
                # 等待按键
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n用户退出")
                    break
                
                elif key == ord('s'):
                    # 保存照片
                    filename = self.save_photo(color_image, depth_image)
                    
                    # 显示保存提示
                    save_msg = f"Saved: {os.path.basename(filename)}"
                    cv2.putText(display, save_msg, (display.shape[1]//2 - 100, display.shape[0]//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    cv2.imshow(window_name, display)
                    cv2.waitKey(500)  # 显示0.5秒
                
        except KeyboardInterrupt:
            print("\n程序被中断")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        print("\n清理资源...")
        
        if REALSENSE_AVAILABLE:
            if hasattr(self, 'pipeline'):
                self.pipeline.stop()
                print("D435相机已停止")
        else:
            if hasattr(self, 'cap'):
                self.cap.release()
                print("摄像头已释放")
        
        cv2.destroyAllWindows()
        
        print(f"\n共保存 {self.photo_count} 张照片到: {os.path.abspath(self.output_dir)}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="D435相机拍照程序")
    parser.add_argument("--output", "-o", type=str, default="./photos",
                       help="照片保存目录 (默认: ./photos)")
    parser.add_argument("--width", type=int, default=640,
                       help="图像宽度 (默认: 640)")
    parser.add_argument("--height", type=int, default=480,
                       help="图像高度 (默认: 480)")
    parser.add_argument("--fps", type=int, default=30,
                       help="帧率 (默认: 30)")
    
    args = parser.parse_args()
    
    try:
        # 创建拍照程序实例
        capture = D435CameraCapture(
            output_dir=args.output,
            width=args.width,
            height=args.height,
            fps=args.fps
        )
        
        # 运行主循环
        capture.run()
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
