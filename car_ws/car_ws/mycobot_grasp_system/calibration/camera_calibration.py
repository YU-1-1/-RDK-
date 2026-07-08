import cv2
import numpy as np
import os
from typing import Tuple, List, Optional
from utils.logger import GraspLogger, TaskResult, TaskStatus


class CameraCalibrator:
    def __init__(self, 
                 logger: Optional[GraspLogger] = None,
                 chessboard_size: Tuple[int, int] = (9, 6),
                 square_size: float = 24.0):
        self.logger = logger or GraspLogger()
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        self.objpoints: List[np.ndarray] = []
        self.imgpoints: List[np.ndarray] = []
        
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
    
    def detect_chessboard(self, image: np.ndarray) -> Tuple[bool, np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return True, corners, corners_refined
        
        return False, None, None
    
    def add_image(self, image: np.ndarray) -> bool:
        ret, corners, corners_refined = self.detect_chessboard(image)
        
        if ret:
            self.objpoints.append(self.objp)
            self.imgpoints.append(corners_refined)
            self.logger.info(f"成功添加标定图像，当前共有 {len(self.objpoints)} 张有效图像")
            return True
        else:
            self.logger.warning("未能检测到棋盘格角点")
            return False
    
    def add_images_from_folder(self, folder_path: str) -> int:
        if not os.path.exists(folder_path):
            self.logger.error(f"文件夹不存在: {folder_path}")
            return 0
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(folder_path) if f.lower().endswith(ext)])
        
        success_count = 0
        for img_file in image_files:
            img_path = os.path.join(folder_path, img_file)
            image = cv2.imread(img_path)
            if image is not None:
                if self.add_image(image):
                    success_count += 1
        
        self.logger.info(f"从文件夹加载完成，成功添加 {success_count}/{len(image_files)} 张图像")
        return success_count
    
    def calibrate(self, image_size: Tuple[int, int]) -> TaskResult:
        if len(self.objpoints) < 10:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"标定图像数量不足，需要至少10张，当前只有 {len(self.objpoints)} 张",
                error_code=1001
            )
        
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
            
            self.logger.log_calibration_result("相机内参标定", True)
            self.logger.info(f"重投影误差: {mean_error:.6f} 像素")
            self.logger.info(f"相机内参矩阵:\n{camera_matrix}")
            self.logger.info(f"畸变系数:\n{dist_coeffs}")
            
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"相机标定成功，重投影误差: {mean_error:.6f} 像素",
                data={
                    "camera_matrix": camera_matrix.tolist(),
                    "dist_coeffs": dist_coeffs.tolist(),
                    "reprojection_error": mean_error
                }
            )
        except Exception as e:
            self.logger.log_calibration_result("相机内参标定", False, str(e))
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"标定失败: {str(e)}",
                error_code=1002
            )
    
    def get_camera_params(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self.camera_matrix, self.dist_coeffs
    
    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)
    
    def save_params(self, filepath: str):
        if self.camera_matrix is not None and self.dist_coeffs is not None:
            np.savez(filepath, 
                     camera_matrix=self.camera_matrix, 
                     dist_coeffs=self.dist_coeffs)
            self.logger.info(f"相机参数已保存到: {filepath}")
    
    def load_params(self, filepath: str) -> bool:
        try:
            data = np.load(filepath)
            self.camera_matrix = data["camera_matrix"]
            self.dist_coeffs = data["dist_coeffs"]
            self.logger.info(f"相机参数已从 {filepath} 加载")
            return True
        except Exception as e:
            self.logger.error(f"加载相机参数失败: {e}")
            return False
    
    def reset(self):
        self.objpoints = []
        self.imgpoints = []
        self.camera_matrix = None
        self.dist_coeffs = None
        self.logger.info("标定数据已重置")


def run_interactive_calibration(calibrator: CameraCalibrator, 
                                 camera_id: int = 0,
                                 num_images: int = 20) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    import os
    os.environ['QT_QPA_PLATFORM'] = 'xcb'
    
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        calibrator.logger.error("无法打开相机")
        return None, None
    
    ret, frame = cap.read()
    if not ret:
        calibrator.logger.error("无法读取相机画面")
        cap.release()
        return None, None
    
    image_size = (frame.shape[1], frame.shape[0])
    cap.release()
    
    calibrator.logger.info("=" * 50)
    calibrator.logger.info("相机内参标定程序")
    calibrator.logger.info("=" * 50)
    calibrator.logger.info(f"棋盘格尺寸: {calibrator.chessboard_size[0]} x {calibrator.chessboard_size[1]} 格")
    calibrator.logger.info(f"每格大小: {calibrator.square_size} mm")
    calibrator.logger.info(f"需要采集: {num_images} 张有效图像")
    calibrator.logger.info("")
    calibrator.logger.info("操作说明:")
    calibrator.logger.info("  1. 将棋盘格放置在相机视野内")
    calibrator.logger.info("  2. 点击图像窗口，然后按 's' 键采集图像")
    calibrator.logger.info("  3. 按 'q' 键退出并开始标定")
    calibrator.logger.info("  4. 请从不同角度、不同距离采集图像")
    calibrator.logger.info("=" * 50)
    
    cap = cv2.VideoCapture(camera_id)
    collected = 0
    last_key = -1
    
    cv2.namedWindow("Camera Calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera Calibration", 800, 600)
    cv2.moveWindow("Camera Calibration", 100, 100)
    
    calibrator.logger.info("等待相机启动...")
    for _ in range(10):
        ret, frame = cap.read()
        if ret:
            break
        import time
        time.sleep(0.1)
    
    if not ret:
        calibrator.logger.error("相机无法读取画面")
        cap.release()
        return None, None
    
    calibrator.logger.info("相机已就绪，请确保图像窗口在前台")
    
    while collected < num_images:
        ret, frame = cap.read()
        if not ret:
            calibrator.logger.error("读取画面失败")
            break
        
        display = frame.copy()
        ret_detect, corners, corners_refined = calibrator.detect_chessboard(frame)
        
        if ret_detect:
            cv2.drawChessboardCorners(display, calibrator.chessboard_size, corners_refined, ret_detect)
            status_text = f"DETECTED - Press 's' to save ({collected}/{num_images})"
            color = (0, 255, 0)
        else:
            status_text = f"NO CHESSBOARD ({collected}/{num_images})"
            color = (0, 0, 255)
        
        cv2.putText(display, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(display, "Press 'q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("Camera Calibration", display)
        
        key = cv2.waitKey(50) & 0xFF
        
        if key != 255 and key != last_key:
            calibrator.logger.info(f"按键按下: {key} ({chr(key) if 32 <= key < 127 else '?'})")
            last_key = key
            
            if key == ord('s') and ret_detect:
                if calibrator.add_image(frame):
                    collected += 1
                    calibrator.logger.info(f"已采集 {collected}/{num_images} 张图像")
            elif key == ord('q'):
                calibrator.logger.info("用户按下q键，退出采集")
                break
        elif key == 255:
            last_key = -1
    
    cap.release()
    cv2.destroyAllWindows()
    
    calibrator.logger.info(f"采集完成，共 {collected} 张图像")
    
    if collected >= 10:
        result = calibrator.calibrate(image_size)
        if result.status == TaskStatus.SUCCESS:
            return calibrator.camera_matrix, calibrator.dist_coeffs
    else:
        calibrator.logger.error(f"图像数量不足，需要至少10张，当前只有 {collected} 张")
    
    return None, None
