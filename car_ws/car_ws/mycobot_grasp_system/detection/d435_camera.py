import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass
import time

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    rs = None

from utils.logger import GraspLogger


@dataclass
class D435CameraInfo:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    width: int
    height: int
    fps: int
    depth_scale: float


class D435Camera:
    def __init__(self,
                 logger: Optional[GraspLogger] = None,
                 width: int = 640,
                 height: int = 480,
                 fps: int = 30,
                 enable_depth: bool = True,
                 enable_color: bool = True,
                 serial_number: Optional[str] = None):
        
        self.logger = logger or GraspLogger()
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_depth = enable_depth
        self.enable_color = enable_color
        self.serial_number = serial_number
        
        if not REALSENSE_AVAILABLE:
            raise ImportError(
                "pyrealsense2库未安装，请运行: pip install pyrealsense2"
            )
        
        self.pipeline: Optional[rs.pipeline] = None
        self.profile: Optional[rs.pipeline_profile] = None
        self.align: Optional[rs.align] = None
        self.camera_info: Optional[D435CameraInfo] = None
        
        self._initialize()
    
    def _initialize(self):
        try:
            self.pipeline = rs.pipeline()
            config = rs.config()
            
            if self.serial_number:
                config.enable_device(self.serial_number)
                self.logger.info(f"指定设备序列号: {self.serial_number}")
            
            if self.enable_color:
                config.enable_stream(
                    rs.stream.color,
                    self.width,
                    self.height,
                    rs.format.bgr8,
                    self.fps
                )
            
            if self.enable_depth:
                config.enable_stream(
                    rs.stream.depth,
                    self.width,
                    self.height,
                    rs.format.z16,
                    self.fps
                )
            
            self.profile = self.pipeline.start(config)
            
            device = self.profile.get_device()
            device_serial = device.get_info(rs.camera_info.serial_number)
            device_name = device.get_info(rs.camera_info.name)
            
            if self.enable_depth and self.enable_color:
                self.align = rs.align(rs.stream.color)
            
            self._get_camera_info()
            
            self.logger.info(f"D435相机初始化成功")
            self.logger.info(f"  设备名称: {device_name}")
            self.logger.info(f"  设备序列号: {device_serial}")
            self.logger.info(f"  分辨率: {self.width}x{self.height}")
            self.logger.info(f"  帧率: {self.fps} FPS")
            self.logger.info(f"  深度比例: {self.camera_info.depth_scale}")
            
        except Exception as e:
            self.logger.error(f"D435相机初始化失败: {e}")
            raise
    
    def _get_camera_info(self):
        color_stream = self.profile.get_stream(rs.stream.color)
        intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        
        camera_matrix = np.array([
            [intrinsics.fx, 0, intrinsics.ppx],
            [0, intrinsics.fy, intrinsics.ppy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        dist_coeffs = np.array(intrinsics.coeffs, dtype=np.float64)
        
        depth_sensor = self.profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()
        
        self.camera_info = D435CameraInfo(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            width=intrinsics.width,
            height=intrinsics.height,
            fps=self.fps,
            depth_scale=depth_scale
        )
        
        self.logger.info("相机内参已获取:")
        self.logger.info(f"  fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")
        self.logger.info(f"  ppx={intrinsics.ppx:.2f}, ppy={intrinsics.ppy:.2f}")
    
    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.pipeline is None:
            return None, None
        
        try:
            frames = self.pipeline.wait_for_frames()
            
            if self.align:
                frames = self.align.process(frames)
            
            color_frame = None
            depth_frame = None
            
            if self.enable_color:
                color_frame = frames.get_color_frame()
            
            if self.enable_depth:
                depth_frame = frames.get_depth_frame()
            
            color_image = None
            depth_image = None
            
            if color_frame:
                color_image = np.asanyarray(color_frame.get_data())
            
            if depth_frame:
                depth_image = np.asanyarray(depth_frame.get_data())
            
            return color_image, depth_image
            
        except Exception as e:
            self.logger.error(f"获取帧失败: {e}")
            return None, None
    
    def get_color_frame(self) -> Optional[np.ndarray]:
        color_image, _ = self.get_frames()
        return color_image
    
    def get_depth_frame(self) -> Optional[np.ndarray]:
        _, depth_image = self.get_frames()
        return depth_image
    
    def get_depth_at_point(self, depth_image: np.ndarray, x: int, y: int) -> float:
        if depth_image is None:
            return 0.0
        
        if 0 <= x < depth_image.shape[1] and 0 <= y < depth_image.shape[0]:
            depth_value = depth_image[y, x]
            depth_meters = depth_value * self.camera_info.depth_scale
            return depth_meters
        return 0.0
    
    def get_distance_to_point(self, x: int, y: int) -> float:
        _, depth_image = self.get_frames()
        if depth_image is not None:
            return self.get_depth_at_point(depth_image, x, y)
        return 0.0
    
    def pixel_to_3d(self, x: int, y: int, depth_image: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if depth_image is None:
            _, depth_image = self.get_frames()
        
        if depth_image is None:
            return None
        
        depth = self.get_depth_at_point(depth_image, x, y)
        
        if depth <= 0:
            return None
        
        fx = self.camera_info.camera_matrix[0, 0]
        fy = self.camera_info.camera_matrix[1, 1]
        cx = self.camera_info.camera_matrix[0, 2]
        cy = self.camera_info.camera_matrix[1, 2]
        
        z = depth
        x_3d = (x - cx) * z / fx
        y_3d = (y - cy) * z / fy
        
        return np.array([x_3d, y_3d, z])
    
    def get_camera_matrix(self) -> Optional[np.ndarray]:
        return self.camera_info.camera_matrix if self.camera_info else None
    
    def get_dist_coeffs(self) -> Optional[np.ndarray]:
        return self.camera_info.dist_coeffs if self.camera_info else None
    
    def get_depth_scale(self) -> float:
        return self.camera_info.depth_scale if self.camera_info else 0.001
    
    def save_camera_params(self, filepath: str):
        if self.camera_info is None:
            self.logger.error("相机信息未初始化")
            return
        
        np.savez(
            filepath,
            camera_matrix=self.camera_info.camera_matrix,
            dist_coeffs=self.camera_info.dist_coeffs,
            width=self.camera_info.width,
            height=self.camera_info.height,
            depth_scale=self.camera_info.depth_scale
        )
        self.logger.info(f"相机参数已保存到: {filepath}")
    
    def visualize_depth(self, depth_image: np.ndarray) -> np.ndarray:
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )
        return depth_colormap
    
    def stop(self):
        if self.pipeline:
            self.pipeline.stop()
            self.logger.info("D435相机已停止")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


def test_d435_camera():
    print("测试D435相机...")
    
    try:
        camera = D435Camera(width=640, height=480, fps=30)
        
        print(f"\n相机内参矩阵:")
        print(camera.get_camera_matrix())
        print(f"\n畸变系数:")
        print(camera.get_dist_coeffs())
        
        print("\n按 'q' 键退出...")
        
        while True:
            color_image, depth_image = camera.get_frames()
            
            if color_image is not None and depth_image is not None:
                depth_colormap = camera.visualize_depth(depth_image)
                
                images = np.hstack((color_image, depth_colormap))
                
                cv2.namedWindow('D435 Camera', cv2.WINDOW_AUTOSIZE)
                cv2.imshow('D435 Camera', images)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        camera.stop()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"测试失败: {e}")


if __name__ == "__main__":
    test_d435_camera()
