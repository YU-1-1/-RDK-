#!/usr/bin/env python3
"""
D435相机棋盘格标定程序
使用棋盘格对D435相机进行内参标定

使用方法：
python3 d435_chessboard_calibration.py [--chessboard-cols 9] [--chessboard-rows 6] [--square-size 24.0] [--num-images 20]

操作说明：
1. 准备一个棋盘格（默认9x6格，每格24mm）
2. 运行程序后，将棋盘格放在相机视野内
3. 按 's' 键采集图像（需要采集20张不同角度的图像）
4. 按 'q' 键退出并开始标定
5. 标定结果会保存到 config/d435_chessboard_calib.npz
"""

import cv2
import numpy as np
import argparse
import os
import sys

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("[ERROR] pyrealsense2未安装，请运行: pip install pyrealsense2")
    sys.exit(1)


class D435ChessboardCalibrator:
    def __init__(self, 
                 chessboard_size=(9, 6),
                 square_size=24.0,
                 width=640,
                 height=480,
                 fps=30,
                 serial_number=None):
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.width = width
        self.height = height
        self.fps = fps
        self.serial_number = serial_number
        
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        self.objpoints = []
        self.imgpoints = []
        
        self.camera_matrix = None
        self.dist_coeffs = None
        
        self.pipeline = None
        self.profile = None
        self.align = None
        
    def start_camera(self):
        print("[INFO] 启动D435相机...")
        
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        if self.serial_number:
            config.enable_device(self.serial_number)
            print(f"[INFO] 指定设备序列号: {self.serial_number}")
        
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        
        self.profile = self.pipeline.start(config)
        
        device = self.profile.get_device()
        device_name = device.get_info(rs.camera_info.name)
        device_serial = device.get_info(rs.camera_info.serial_number)
        
        self.align = rs.align(rs.stream.color)
        
        color_stream = self.profile.get_stream(rs.stream.color)
        intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        
        print(f"[INFO] D435相机已启动")
        print(f"[INFO]   设备: {device_name}")
        print(f"[INFO]   序列号: {device_serial}")
        print(f"[INFO]   分辨率: {self.width}x{self.height}")
        print(f"[INFO]   D435内置内参:")
        print(f"[INFO]     fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")
        print(f"[INFO]     cx={intrinsics.ppx:.2f}, cy={intrinsics.ppy:.2f}")
        
        return True
    
    def stop_camera(self):
        if self.pipeline:
            self.pipeline.stop()
            print("[INFO] D435相机已停止")
    
    def get_frame(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        if not color_frame:
            return None
        
        color_image = np.asanyarray(color_frame.get_data())
        return color_image
    
    def detect_chessboard(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, 
                                                  cv2.CALIB_CB_ADAPTIVE_THRESH + 
                                                  cv2.CALIB_CB_NORMALIZE_IMAGE)
        
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return True, corners, corners_refined
        
        return False, None, None
    
    def add_image(self, image):
        ret, corners, corners_refined = self.detect_chessboard(image)
        
        if ret:
            self.objpoints.append(self.objp)
            self.imgpoints.append(corners_refined)
            print(f"[INFO] 成功添加标定图像，当前共有 {len(self.objpoints)} 张有效图像")
            return True
        else:
            print("[WARNING] 未能检测到棋盘格角点")
            return False
    
    def calibrate(self, image_size):
        if len(self.objpoints) < 10:
            print(f"[ERROR] 标定图像数量不足，需要至少10张，当前只有 {len(self.objpoints)} 张")
            return False
        
        print(f"\n[INFO] 开始标定，使用 {len(self.objpoints)} 张图像...")
        
        try:
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                self.objpoints, self.imgpoints, image_size, None, None
            )
            
            self.camera_matrix = camera_matrix
            self.dist_coeffs = dist_coeffs
            
            mean_error = 0
            for i in range(len(self.objpoints)):
                imgpoints2, _ = cv2.projectPoints(
                    self.objpoints[i], rvecs[i], tvecs[i], 
                    camera_matrix, dist_coeffs
                )
                error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                mean_error += error
            mean_error /= len(self.objpoints)
            
            print(f"\n[SUCCESS] 标定成功!")
            print(f"[INFO] 重投影误差: {mean_error:.6f} 像素")
            print(f"\n[INFO] 相机内参矩阵:")
            print(camera_matrix)
            print(f"\n[INFO] 畸变系数:")
            print(dist_coeffs)
            
            return True
            
        except Exception as e:
            print(f"[ERROR] 标定失败: {e}")
            return False
    
    def save_params(self, filepath):
        if self.camera_matrix is not None and self.dist_coeffs is not None:
            np.savez(filepath, 
                     camera_matrix=self.camera_matrix, 
                     dist_coeffs=self.dist_coeffs,
                     chessboard_size=self.chessboard_size,
                     square_size=self.square_size)
            print(f"[INFO] 相机参数已保存到: {filepath}")
            return True
        return False
    
    def reset(self):
        self.objpoints = []
        self.imgpoints = []
        self.camera_matrix = None
        self.dist_coeffs = None
        print("[INFO] 标定数据已重置")


def run_interactive_calibration(calibrator, num_images=20, output_path=None):
    calibrator.start_camera()
    
    print("\n" + "=" * 60)
    print("D435相机棋盘格标定程序")
    print("=" * 60)
    print(f"棋盘格尺寸: {calibrator.chessboard_size[0]} x {calibrator.chessboard_size[1]} 格")
    print(f"每格大小: {calibrator.square_size} mm")
    print(f"需要采集: {num_images} 张有效图像")
    print("")
    print("操作说明:")
    print("  1. 将棋盘格放置在相机视野内")
    print("  2. 按 's' 键采集图像")
    print("  3. 按 'r' 键重置已采集的图像")
    print("  4. 按 'q' 键退出并开始标定")
    print("")
    print("采集建议:")
    print("  - 从不同角度拍摄：正面、侧面、倾斜等")
    print("  - 从不同距离拍摄：近景、中景、远景")
    print("  - 棋盘格应充满画面的 1/3 到 2/3")
    print("  - 确保棋盘格完全可见，无遮挡")
    print("=" * 60)
    
    collected = 0
    
    window_name = "D435 Chessboard Calibration"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)
    
    while True:
        frame = calibrator.get_frame()
        if frame is None:
            continue
        
        display = frame.copy()
        ret_detect, corners, corners_refined = calibrator.detect_chessboard(frame)
        
        if ret_detect:
            cv2.drawChessboardCorners(display, calibrator.chessboard_size, corners_refined, ret_detect)
            status_text = f"DETECTED - Press 's' to save ({collected}/{num_images})"
            color = (0, 255, 0)
        else:
            status_text = f"NO CHESSBOARD - Show the chessboard ({collected}/{num_images})"
            color = (0, 0, 255)
        
        cv2.putText(display, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, "Press 's': save | 'r': reset | 'q': quit & calibrate", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow(window_name, display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') and ret_detect:
            if calibrator.add_image(frame):
                collected += 1
                if collected >= num_images:
                    print(f"\n[INFO] 已采集足够的图像 ({collected}张)，按 'q' 开始标定")
        
        elif key == ord('r'):
            calibrator.reset()
            collected = 0
            print("[INFO] 已重置，重新开始采集")
        
        elif key == ord('q') or key == 27:
            break
    
    calibrator.stop_camera()
    cv2.destroyAllWindows()
    
    print(f"\n[INFO] 采集完成，共 {collected} 张图像")
    
    if collected >= 10:
        image_size = (frame.shape[1], frame.shape[0])
        success = calibrator.calibrate(image_size)
        
        if success:
            if output_path:
                calibrator.save_params(output_path)
            return calibrator.camera_matrix, calibrator.dist_coeffs
    else:
        print(f"[ERROR] 图像数量不足，需要至少10张，当前只有 {collected} 张")
    
    return None, None


def main():
    parser = argparse.ArgumentParser(description="D435相机棋盘格标定程序")
    parser.add_argument("--chessboard-cols", type=int, default=9, 
                       help="棋盘格内角点列数 (默认: 9)")
    parser.add_argument("--chessboard-rows", type=int, default=6, 
                       help="棋盘格内角点行数 (默认: 6)")
    parser.add_argument("--square-size", type=float, default=24.0, 
                       help="棋盘格每格大小，单位mm (默认: 24.0)")
    parser.add_argument("--num-images", type=int, default=20, 
                       help="需要采集的图像数量 (默认: 20)")
    parser.add_argument("--width", type=int, default=640, 
                       help="图像宽度 (默认: 640)")
    parser.add_argument("--height", type=int, default=480, 
                       help="图像高度 (默认: 480)")
    parser.add_argument("--output", type=str, default="config/d435_chessboard_calib.npz",
                       help="输出文件路径 (默认: config/d435_chessboard_calib.npz)")
    parser.add_argument("--serial", type=str, default=None,
                       help="相机序列号 (可选)")
    
    args = parser.parse_args()
    
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    chessboard_size = (args.chessboard_cols, args.chessboard_rows)
    
    print("=" * 60)
    print("D435相机棋盘格标定程序")
    print("=" * 60)
    print(f"棋盘格尺寸: {chessboard_size[0]} x {chessboard_size[1]} 格 (内角点)")
    print(f"每格大小: {args.square_size} mm")
    print(f"图像数量: {args.num_images}")
    print(f"输出文件: {args.output}")
    print("=" * 60)
    
    calibrator = D435ChessboardCalibrator(
        chessboard_size=chessboard_size,
        square_size=args.square_size,
        width=args.width,
        height=args.height,
        serial_number=args.serial
    )
    
    camera_matrix, dist_coeffs = run_interactive_calibration(
        calibrator, 
        num_images=args.num_images,
        output_path=args.output
    )
    
    if camera_matrix is not None and dist_coeffs is not None:
        print("\n" + "=" * 60)
        print("标定完成!")
        print("=" * 60)
        print(f"结果已保存到: {args.output}")
        print("")
        print("使用方法:")
        print("  import numpy as np")
        print(f"  data = np.load('{args.output}')")
        print("  camera_matrix = data['camera_matrix']")
        print("  dist_coeffs = data['dist_coeffs']")
    else:
        print("\n[ERROR] 标定失败!")


if __name__ == "__main__":
    main()
