import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
from utils.logger import GraspLogger, TaskResult, TaskStatus
from utils.coordinate_transform import CoordinateTransformer


class HandEyeCalibrator:
    def __init__(self, 
                 logger: Optional[GraspLogger] = None,
                 camera_matrix: Optional[np.ndarray] = None,
                 dist_coeffs: Optional[np.ndarray] = None,
                 chessboard_size: Tuple[int, int] = (9, 6),
                 square_size: float = 24.0):
        self.logger = logger or GraspLogger()
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.transformer = CoordinateTransformer()
        
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        self.R_gripper2base_list: List[np.ndarray] = []
        self.t_gripper2base_list: List[np.ndarray] = []
        self.R_target2cam_list: List[np.ndarray] = []
        self.t_target2cam_list: List[np.ndarray] = []
        
        self.R_cam2gripper: Optional[np.ndarray] = None
        self.t_cam2gripper: Optional[np.ndarray] = None
    
    def set_camera_params(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
    
    def detect_chessboard_pose(self, image: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self.camera_matrix is None or self.dist_coeffs is None:
            self.logger.error("相机参数未设置")
            return False, None, None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            ret_pnp, rvec, tvec = cv2.solvePnP(
                self.objp, corners_refined, 
                self.camera_matrix, self.dist_coeffs
            )
            
            if ret_pnp:
                R, _ = cv2.Rodrigues(rvec)
                return True, R, tvec
        
        return False, None, None
    
    def add_sample(self, 
                   image: np.ndarray, 
                   gripper_position: List[float],
                   gripper_rotation: List[float]) -> bool:
        ret, R_target2cam, t_target2cam = self.detect_chessboard_pose(image)
        
        if not ret:
            self.logger.warning("未能检测到棋盘格或计算位姿")
            return False
        
        if len(gripper_position) < 3 or len(gripper_rotation) < 3:
            self.logger.warning("机械臂位姿数据不完整")
            return False
        
        R_gripper2base = self.transformer.euler_to_rotation_matrix(
            gripper_rotation[0], gripper_rotation[1], gripper_rotation[2]
        )
        t_gripper2base = np.array(gripper_position[:3], dtype=np.float64)
        
        self.R_gripper2base_list.append(R_gripper2base)
        self.t_gripper2base_list.append(t_gripper2base)
        self.R_target2cam_list.append(R_target2cam)
        self.t_target2cam_list.append(t_target2cam)
        
        self.logger.info(f"成功添加手眼标定样本，当前共有 {len(self.R_gripper2base_list)} 个样本")
        return True
    
    def calibrate(self, method: int = cv2.CALIB_HAND_EYE_TSAI) -> TaskResult:
        if len(self.R_gripper2base_list) < 10:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"标定样本数量不足，需要至少10个，当前只有 {len(self.R_gripper2base_list)} 个",
                error_code=2001
            )
        
        try:
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                self.R_gripper2base_list,
                self.t_gripper2base_list,
                self.R_target2cam_list,
                self.t_target2cam_list,
                method=method
            )
            
            self.R_cam2gripper = R_cam2gripper
            self.t_cam2gripper = t_cam2gripper
            
            self.logger.log_calibration_result("手眼标定", True)
            self.logger.info(f"旋转矩阵 (相机到末端):\n{R_cam2gripper}")
            self.logger.info(f"平移向量 (相机到末端):\n{t_cam2gripper}")
            
            mean_error = self._evaluate_calibration()
            self.logger.info(f"手眼标定平均误差: {mean_error:.6f}")
            
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"手眼标定成功，平均误差: {mean_error:.6f}",
                data={
                    "rotation_matrix": R_cam2gripper.tolist(),
                    "translation_vector": t_cam2gripper.tolist(),
                    "mean_error": mean_error
                }
            )
        except Exception as e:
            self.logger.log_calibration_result("手眼标定", False, str(e))
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"手眼标定失败: {str(e)}",
                error_code=2002
            )
    
    def _evaluate_calibration(self) -> float:
        if self.R_cam2gripper is None or self.t_cam2gripper is None:
            return float('inf')
        
        errors = []
        for i in range(len(self.R_gripper2base_list)):
            R_gripper2base = self.R_gripper2base_list[i]
            t_gripper2base = self.t_gripper2base_list[i]
            R_target2cam = self.R_target2cam_list[i]
            t_target2cam = self.t_target2cam_list[i]
            
            T_gripper2base = self.transformer.create_transformation_matrix(R_gripper2base, t_gripper2base)
            T_target2cam = self.transformer.create_transformation_matrix(R_target2cam, t_target2cam)
            T_cam2gripper = self.transformer.create_transformation_matrix(
                self.R_cam2gripper, self.t_cam2gripper
            )
            
            T_target2base_est = T_gripper2base @ T_cam2gripper @ T_target2cam
            
            if i > 0:
                T_target2base_prev = self.transformer.create_transformation_matrix(
                    self.R_gripper2base_list[i-1], self.t_gripper2base_list[i-1]
                ) @ T_cam2gripper @ self.transformer.create_transformation_matrix(
                    self.R_target2cam_list[i-1], self.t_target2cam_list[i-1]
                )
                
                error = np.linalg.norm(T_target2base_est[:3, 3] - T_target2base_prev[:3, 3])
                errors.append(error)
        
        return np.mean(errors) if errors else 0.0
    
    def get_hand_eye_params(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self.R_cam2gripper, self.t_cam2gripper
    
    def get_hand_eye_matrix(self) -> Optional[np.ndarray]:
        if self.R_cam2gripper is not None and self.t_cam2gripper is not None:
            return self.transformer.create_transformation_matrix(
                self.R_cam2gripper, self.t_cam2gripper
            )
        return None
    
    def save_params(self, filepath: str):
        if self.R_cam2gripper is not None and self.t_cam2gripper is not None:
            np.savez(filepath,
                     rotation_matrix=self.R_cam2gripper,
                     translation_vector=self.t_cam2gripper)
            self.logger.info(f"手眼参数已保存到: {filepath}")
    
    def load_params(self, filepath: str) -> bool:
        try:
            data = np.load(filepath)
            self.R_cam2gripper = data["rotation_matrix"]
            self.t_cam2gripper = data["translation_vector"]
            self.logger.info(f"手眼参数已从 {filepath} 加载")
            return True
        except Exception as e:
            self.logger.error(f"加载手眼参数失败: {e}")
            return False
    
    def reset(self):
        self.R_gripper2base_list = []
        self.t_gripper2base_list = []
        self.R_target2cam_list = []
        self.t_target2cam_list = []
        self.R_cam2gripper = None
        self.t_cam2gripper = None
        self.logger.info("手眼标定数据已重置")


def run_interactive_hand_eye_calibration(
        calibrator: HandEyeCalibrator,
        robot_arm,
        camera_id: int = 0,
        num_samples: int = 15
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    import os
    os.environ['QT_QPA_PLATFORM'] = 'xcb'
    
    if calibrator.camera_matrix is None or calibrator.dist_coeffs is None:
        calibrator.logger.error("请先完成相机内参标定")
        return None, None
    
    calibrator.logger.info("=" * 50)
    calibrator.logger.info("手眼标定程序")
    calibrator.logger.info("=" * 50)
    calibrator.logger.info(f"棋盘格尺寸: {calibrator.chessboard_size[0]} x {calibrator.chessboard_size[1]} 格")
    calibrator.logger.info(f"每格大小: {calibrator.square_size} mm")
    calibrator.logger.info(f"需要采集: {num_samples} 个样本")
    calibrator.logger.info("")
    calibrator.logger.info("操作说明:")
    calibrator.logger.info("  1. 将棋盘格固定在相机视野内")
    calibrator.logger.info("  2. 移动机械臂到不同位置和姿态")
    calibrator.logger.info("  3. 点击图像窗口，然后按 's' 键采集当前样本")
    calibrator.logger.info("  4. 按 'q' 键退出并开始标定")
    calibrator.logger.info("  5. 请确保机械臂移动范围足够大")
    calibrator.logger.info("=" * 50)
    
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        calibrator.logger.error("无法打开相机")
        return None, None
    
    collected = 0
    last_key = -1
    
    cv2.namedWindow("Hand-Eye Calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand-Eye Calibration", 800, 600)
    cv2.moveWindow("Hand-Eye Calibration", 100, 100)
    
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
    
    while collected < num_samples:
        ret, frame = cap.read()
        if not ret:
            calibrator.logger.error("读取画面失败")
            break
        
        display = frame.copy()
        ret_detect, R, t = calibrator.detect_chessboard_pose(frame)
        
        if ret_detect:
            status_text = f"DETECTED - Press 's' to save ({collected}/{num_samples})"
            color = (0, 255, 0)
        else:
            status_text = f"NO CHESSBOARD ({collected}/{num_samples})"
            color = (0, 0, 255)
        
        cv2.putText(display, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(display, "Press 'q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("Hand-Eye Calibration", display)
        
        key = cv2.waitKey(50) & 0xFF
        
        if key != 255 and key != last_key:
            calibrator.logger.info(f"按键按下: {key} ({chr(key) if 32 <= key < 127 else '?'})")
            last_key = key
            
            if key == ord('s') and ret_detect:
                coords = robot_arm.get_coords()
                calibrator.logger.info(f"获取到机械臂坐标: {coords}, 类型: {type(coords)}")
                
                if coords is None:
                    calibrator.logger.error("获取机械臂坐标失败，请检查连接")
                    continue
                
                if not isinstance(coords, (list, tuple)):
                    calibrator.logger.error(f"机械臂坐标格式错误，期望列表，得到: {type(coords)}")
                    continue
                
                if len(coords) < 6:
                    calibrator.logger.error(f"机械臂坐标数据不完整，期望6个值，得到: {len(coords)}")
                    continue
                
                position = list(coords[:3])
                rotation = list(coords[3:6])
                
                if calibrator.add_sample(frame, position, rotation):
                    collected += 1
                    calibrator.logger.info(f"已采集 {collected}/{num_samples} 个样本")
                    calibrator.logger.info(f"机械臂位姿: 位置={position}, 姿态={rotation}")
            elif key == ord('q'):
                calibrator.logger.info("用户按下q键，退出采集")
                break
        elif key == 255:
            last_key = -1
    
    cap.release()
    cv2.destroyAllWindows()
    
    calibrator.logger.info(f"采集完成，共 {collected} 个样本")
    
    if collected >= 10:
        result = calibrator.calibrate()
        if result.status == TaskStatus.SUCCESS:
            return calibrator.R_cam2gripper, calibrator.t_cam2gripper
    else:
        calibrator.logger.error(f"样本数量不足，需要至少10个，当前只有 {collected} 个")
    
    return None, None
