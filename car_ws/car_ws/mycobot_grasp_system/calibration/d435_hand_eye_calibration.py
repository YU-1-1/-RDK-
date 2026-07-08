import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
import time

from utils.logger import GraspLogger, TaskResult, TaskStatus
from utils.coordinate_transform import CoordinateTransformer
from detection.d435_camera import D435Camera


@dataclass
class CalibrationQuality:
    rotation_error: float
    translation_error: float
    reprojection_error: float
    consistency_score: float
    recommendation: str


class D435HandEyeCalibrator:
    CALIBRATION_METHODS = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS
    }
    
    def __init__(self,
                 logger: Optional[GraspLogger] = None,
                 camera: Optional[D435Camera] = None,
                 chessboard_size: Tuple[int, int] = (9, 6),
                 square_size: float = 24.0,
                 use_charuco: bool = False):
        
        self.logger = logger or GraspLogger()
        self.camera = camera
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.use_charuco = use_charuco
        self.transformer = CoordinateTransformer()
        
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        if use_charuco:
            self._init_charuco_board()
        
        self.R_gripper2base_list: List[np.ndarray] = []
        self.t_gripper2base_list: List[np.ndarray] = []
        self.R_target2cam_list: List[np.ndarray] = []
        self.t_target2cam_list: List[np.ndarray] = []
        
        self.R_cam2gripper: Optional[np.ndarray] = None
        self.t_cam2gripper: Optional[np.ndarray] = None
        self.calibration_quality: Optional[CalibrationQuality] = None
    
    def _init_charuco_board(self):
        squares_x = self.chessboard_size[0]
        squares_y = self.chessboard_size[1]
        
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        
        self.charuco_board = cv2.aruco.CharucoBoard(
            size=(squares_x, squares_y),
            squareLength=self.square_size,
            markerLength=self.square_size * 0.5,
            dictionary=aruco_dict
        )
        
        self.charuco_detector = cv2.aruco.CharucoDetector(self.charuco_board)
    
    def set_camera(self, camera: D435Camera):
        self.camera = camera
    
    def detect_target_pose(self, image: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self.camera is None:
            self.logger.error("相机未设置")
            return False, None, None
        
        camera_matrix = self.camera.get_camera_matrix()
        dist_coeffs = self.camera.get_dist_coeffs()
        
        if camera_matrix is None or dist_coeffs is None:
            self.logger.error("相机内参未获取")
            return False, None, None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if self.use_charuco:
            return self._detect_charuco_pose(gray, camera_matrix, dist_coeffs)
        else:
            return self._detect_chessboard_pose(gray, camera_matrix, dist_coeffs)
    
    def _detect_chessboard_pose(self, gray: np.ndarray, 
                                 camera_matrix: np.ndarray,
                                 dist_coeffs: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            ret_pnp, rvec, tvec = cv2.solvePnP(
                self.objp, corners_refined,
                camera_matrix, dist_coeffs
            )
            
            if ret_pnp:
                R, _ = cv2.Rodrigues(rvec)
                return True, R, tvec
        
        return False, None, None
    
    def _detect_charuco_pose(self, gray: np.ndarray,
                              camera_matrix: np.ndarray,
                              dist_coeffs: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        charuco_corners, charuco_ids, marker_corners, marker_ids = self.charuco_detector.detectBoard(gray)
        
        if charuco_corners is not None and len(charuco_corners) >= 4:
            ret_pnp, rvec, tvec = cv2.solvePnP(
                self.charuco_board.getChessboardCorners(),
                charuco_corners,
                camera_matrix,
                dist_coeffs
            )
            
            if ret_pnp:
                R, _ = cv2.Rodrigues(rvec)
                return True, R, tvec
        
        return False, None, None
    
    def add_sample(self,
                   image: np.ndarray,
                   gripper_position: List[float],
                   gripper_rotation: List[float]) -> bool:
        ret, R_target2cam, t_target2cam = self.detect_target_pose(image)
        
        if not ret:
            self.logger.warning("未能检测到标定板或计算位姿")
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
    
    def calibrate(self, method: str = "TSAI") -> TaskResult:
        if len(self.R_gripper2base_list) < 10:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"标定样本数量不足，需要至少10个，当前只有 {len(self.R_gripper2base_list)} 个",
                error_code=2001
            )
        
        if method not in self.CALIBRATION_METHODS:
            self.logger.warning(f"未知标定方法: {method}，使用默认方法TSAI")
            method = "TSAI"
        
        try:
            method_flag = self.CALIBRATION_METHODS[method]
            
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                self.R_gripper2base_list,
                self.t_gripper2base_list,
                self.R_target2cam_list,
                self.t_target2cam_list,
                method=method_flag
            )
            
            self.R_cam2gripper = R_cam2gripper
            self.t_cam2gripper = t_cam2gripper.flatten()
            
            self.calibration_quality = self._evaluate_calibration()
            
            print("\n" + "=" * 70)
            print(f"手眼标定成功 (方法: {method})")
            print("=" * 70)
            
            print("\n【旋转矩阵 R_cam2gripper】:")
            print("rotation_matrix = np.array([")
            for i, row in enumerate(R_cam2gripper):
                if i < len(R_cam2gripper) - 1:
                    print(f"    [{row[0]:.10e}, {row[1]:.10e}, {row[2]:.10e}],")
                else:
                    print(f"    [{row[0]:.10e}, {row[1]:.10e}, {row[2]:.10e}]")
            print("])")
            
            print("\n【平移向量 t_cam2gripper (mm)】:")
            t_flat = t_cam2gripper.flatten()
            print("translation_vector = np.array([")
            for i, val in enumerate(t_flat):
                if i < len(t_flat) - 1:
                    print(f"    {val:.10e},")
                else:
                    print(f"    {val:.10e}")
            print("])")
            
            print("\n【标定质量评估】:")
            print(f"  旋转误差: {self.calibration_quality.rotation_error:.6f} rad")
            print(f"  平移误差: {self.calibration_quality.translation_error:.6f} mm")
            print(f"  重投影误差: {self.calibration_quality.reprojection_error:.6f} mm")
            print(f"  一致性得分: {self.calibration_quality.consistency_score:.6f}")
            print(f"  建议: {self.calibration_quality.recommendation}")
            print("=" * 70)
            
            self.logger.info(f"手眼标定成功 (方法: {method})")
            self.logger.info(f"旋转矩阵:\n{R_cam2gripper}")
            self.logger.info(f"平移向量:\n{t_cam2gripper}")
            self.logger.info(f"标定质量评估:")
            self.logger.info(f"  旋转误差: {self.calibration_quality.rotation_error:.6f}")
            self.logger.info(f"  平移误差: {self.calibration_quality.translation_error:.6f}")
            self.logger.info(f"  重投影误差: {self.calibration_quality.reprojection_error:.6f}")
            self.logger.info(f"  一致性得分: {self.calibration_quality.consistency_score:.6f}")
            self.logger.info(f"  建议: {self.calibration_quality.recommendation}")
            
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"手眼标定成功，方法: {method}",
                data={
                    "rotation_matrix": R_cam2gripper.tolist(),
                    "translation_vector": t_cam2gripper.tolist(),
                    "quality": {
                        "rotation_error": self.calibration_quality.rotation_error,
                        "translation_error": self.calibration_quality.translation_error,
                        "reprojection_error": self.calibration_quality.reprojection_error,
                        "consistency_score": self.calibration_quality.consistency_score,
                        "recommendation": self.calibration_quality.recommendation
                    }
                }
            )
        except Exception as e:
            self.logger.error(f"手眼标定失败: {str(e)}")
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"手眼标定失败: {str(e)}",
                error_code=2002
            )
    
    def calibrate_all_methods(self) -> Dict[str, TaskResult]:
        results = {}
        
        for method_name in self.CALIBRATION_METHODS.keys():
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"使用方法: {method_name}")
            self.logger.info(f"{'='*60}")
            
            result = self.calibrate(method_name)
            results[method_name] = result
            
            if result.status == TaskStatus.SUCCESS:
                self.logger.info(f"{method_name} 标定成功")
            else:
                self.logger.error(f"{method_name} 标定失败: {result.message}")
        
        best_method = self._find_best_method(results)
        self.logger.info(f"\n推荐最佳方法: {best_method}")
        
        return results
    
    def _find_best_method(self, results: Dict[str, TaskResult]) -> str:
        best_method = "TSAI"
        best_score = float('inf')
        
        for method, result in results.items():
            if result.status == TaskStatus.SUCCESS and result.data:
                quality = result.data.get("quality", {})
                score = quality.get("reprojection_error", float('inf'))
                
                if score < best_score:
                    best_score = score
                    best_method = method
        
        return best_method
    
    def _evaluate_calibration(self) -> CalibrationQuality:
        if self.R_cam2gripper is None or self.t_cam2gripper is None:
            return CalibrationQuality(
                rotation_error=float('inf'),
                translation_error=float('inf'),
                reprojection_error=float('inf'),
                consistency_score=0.0,
                recommendation="标定失败"
            )
        
        rotation_errors = []
        translation_errors = []
        reprojection_errors = []
        
        T_cam2gripper = self.transformer.create_transformation_matrix(
            self.R_cam2gripper, self.t_cam2gripper
        )
        
        for i in range(len(self.R_gripper2base_list)):
            T_gripper2base = self.transformer.create_transformation_matrix(
                self.R_gripper2base_list[i], self.t_gripper2base_list[i]
            )
            T_target2cam = self.transformer.create_transformation_matrix(
                self.R_target2cam_list[i], self.t_target2cam_list[i]
            )
            
            T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
            
            if i > 0:
                T_gripper2base_prev = self.transformer.create_transformation_matrix(
                    self.R_gripper2base_list[i-1], self.t_gripper2base_list[i-1]
                )
                T_target2cam_prev = self.transformer.create_transformation_matrix(
                    self.R_target2cam_list[i-1], self.t_target2cam_list[i-1]
                )
                T_target2base_prev = T_gripper2base_prev @ T_cam2gripper @ T_target2cam_prev
                
                R_diff = T_target2base[:3, :3] @ T_target2base_prev[:3, :3].T
                rotation_error = np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1))
                rotation_errors.append(rotation_error)
                
                t_diff = T_target2base[:3, 3] - T_target2base_prev[:3, 3]
                translation_errors.append(np.linalg.norm(t_diff))
        
        mean_rotation_error = np.mean(rotation_errors) if rotation_errors else 0.0
        mean_translation_error = np.mean(translation_errors) if translation_errors else 0.0
        mean_reprojection_error = mean_translation_error
        
        consistency_score = 1.0 / (1.0 + mean_reprojection_error)
        
        if mean_reprojection_error < 5.0:
            recommendation = "优秀 - 标定质量很好，可以直接使用"
        elif mean_reprojection_error < 10.0:
            recommendation = "良好 - 标定质量可接受，建议验证"
        elif mean_reprojection_error < 20.0:
            recommendation = "一般 - 建议增加样本数量或优化标定板位置"
        else:
            recommendation = "较差 - 建议重新标定，注意机械臂移动范围和标定板姿态"
        
        return CalibrationQuality(
            rotation_error=mean_rotation_error,
            translation_error=mean_translation_error,
            reprojection_error=mean_reprojection_error,
            consistency_score=consistency_score,
            recommendation=recommendation
        )
    
    def get_hand_eye_params(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self.R_cam2gripper, self.t_cam2gripper
    
    def get_hand_eye_matrix(self) -> Optional[np.ndarray]:
        if self.R_cam2gripper is not None and self.t_cam2gripper is not None:
            return self.transformer.create_transformation_matrix(
                self.R_cam2gripper, self.t_cam2gripper
            )
        return None
    
    def reset(self):
        self.R_gripper2base_list = []
        self.t_gripper2base_list = []
        self.R_target2cam_list = []
        self.t_target2cam_list = []
        self.R_cam2gripper = None
        self.t_cam2gripper = None
        self.calibration_quality = None
        self.logger.info("手眼标定数据已重置")


def run_interactive_d435_calibration(
        calibrator: D435HandEyeCalibrator,
        robot_arm,
        num_samples: int = 15
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    import os
    os.environ['QT_QPA_PLATFORM'] = 'xcb'
    
    if calibrator.camera is None:
        calibrator.logger.error("相机未设置")
        return None, None
    
    calibrator.logger.info("=" * 70)
    calibrator.logger.info("D435手眼标定程序 - 优化版")
    calibrator.logger.info("=" * 70)
    calibrator.logger.info("")
    calibrator.logger.info("标定板信息:")
    calibrator.logger.info(f"  类型: {'Charuco板' if calibrator.use_charuco else '棋盘格'}")
    calibrator.logger.info(f"  尺寸: {calibrator.chessboard_size[0]} x {calibrator.chessboard_size[1]} 格")
    calibrator.logger.info(f"  每格大小: {calibrator.square_size} mm")
    calibrator.logger.info("")
    calibrator.logger.info("需要采集样本数: {}".format(num_samples))
    calibrator.logger.info("")
    calibrator.logger.info("操作说明:")
    calibrator.logger.info("  1. 将标定板固定在相机视野内（建议使用支架固定）")
    calibrator.logger.info("  2. 移动机械臂到不同位置和姿态")
    calibrator.logger.info("  3. 按 's' 键采集当前样本")
    calibrator.logger.info("  4. 按 'q' 键退出并开始标定")
    calibrator.logger.info("")
    calibrator.logger.info("标定建议:")
    calibrator.logger.info("  - 机械臂移动范围要尽可能大")
    calibrator.logger.info("  - 末端姿态变化要丰富（旋转不同角度）")
    calibrator.logger.info("  - 确保每个位置都能清晰看到标定板")
    calibrator.logger.info("  - 避免机械臂姿态过于相似")
    calibrator.logger.info("  - 建议采集15-20个样本")
    calibrator.logger.info("  - 标定板应充满画面的 1/3 到 2/3")
    calibrator.logger.info("=" * 70)
    
    cv2.namedWindow("D435 Hand-Eye Calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("D435 Hand-Eye Calibration", 1200, 600)
    
    collected = 0
    
    calibrator.logger.info("\n等待相机启动...")
    time.sleep(2)
    
    calibrator.logger.info("相机已就绪，开始采集样本...")
    
    while collected < num_samples:
        color_image, depth_image = calibrator.camera.get_frames()
        
        if color_image is None:
            calibrator.logger.warning("无法获取图像")
            time.sleep(0.1)
            continue
        
        display = color_image.copy()
        ret_detect, R, t = calibrator.detect_target_pose(color_image)
        
        if ret_detect:
            status_text = f"DETECTED - Press 's' to save ({collected}/{num_samples})"
            color = (0, 255, 0)
            
            cv2.putText(display, f"Position: [{t[0][0]:.1f}, {t[1][0]:.1f}, {t[2][0]:.1f}] mm",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            status_text = f"NO TARGET DETECTED ({collected}/{num_samples})"
            color = (0, 0, 255)
        
        cv2.putText(display, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, "Press 'q' to quit", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("D435 Hand-Eye Calibration", display)
        
        key = cv2.waitKey(50) & 0xFF
        
        if key == ord('s') and ret_detect:
            coords = robot_arm.get_coords()
            
            if coords is None:
                calibrator.logger.error("获取机械臂坐标失败，请检查连接")
                continue
            
            if len(coords) < 6:
                calibrator.logger.error(f"机械臂坐标数据不完整，期望6个值，得到: {len(coords)}")
                continue
            
            position = list(coords[:3])
            rotation = list(coords[3:6])
            
            if calibrator.add_sample(color_image, position, rotation):
                collected += 1
                calibrator.logger.info(f"已采集 {collected}/{num_samples} 个样本")
                calibrator.logger.info(f"机械臂位姿: 位置={position}, 姿态={rotation}")
        
        elif key == ord('q'):
            calibrator.logger.info("用户按下q键，退出采集")
            break
    
    cv2.destroyAllWindows()
    
    calibrator.logger.info(f"\n采集完成，共 {collected} 个样本")
    
    if collected >= 10:
        calibrator.logger.info("\n开始尝试所有标定方法...")
        results = calibrator.calibrate_all_methods()
        
        best_method = calibrator._find_best_method(results)
        calibrator.logger.info(f"\n使用最佳方法 {best_method} 进行最终标定...")
        
        result = calibrator.calibrate(best_method)
        if result.status == TaskStatus.SUCCESS:
            return calibrator.R_cam2gripper, calibrator.t_cam2gripper
    else:
        calibrator.logger.error(f"样本数量不足，需要至少10个，当前只有 {collected} 个")
    
    return None, None


def print_calibration_tips():
    print("\n" + "=" * 70)
    print("手眼标定最佳实践指南")
    print("=" * 70)
    print("\n1. 标定板选择:")
    print("   - 推荐使用Charuco板（比棋盘格更精准）")
    print("   - 标定板要平整、刚性（建议使用亚克力板或铝板）")
    print("   - 标定板尺寸要合适（建议占视野的1/3到2/3）")
    
    print("\n2. 标定板放置:")
    print("   - 固定在相机视野内的稳定位置")
    print("   - 避免反光和阴影")
    print("   - 确保整个标定过程标定板不移动")
    
    print("\n3. 机械臂移动策略:")
    print("   - 移动范围要尽可能大（覆盖工作空间的各个区域）")
    print("   - 姿态变化要丰富（旋转不同角度）")
    print("   - 避免采样点过于集中或相似")
    print("   - 建议采集15-25个样本")
    
    print("\n4. 标定质量评估:")
    print("   - 重投影误差 < 5mm: 优秀")
    print("   - 重投影误差 < 10mm: 良好")
    print("   - 重投影误差 < 20mm: 一般")
    print("   - 重投影误差 > 20mm: 需要重新标定")
    
    print("\n5. 常见问题:")
    print("   - 误差过大: 检查标定板是否移动、机械臂精度、相机标定")
    print("   - 检测失败: 检查光照、标定板可见性、相机对焦")
    print("   - 方向错误: 检查坐标系定义、手眼标定类型（眼在手上/眼在手外）")
    
    print("\n6. D435相机优势:")
    print("   - 内参自动获取，无需标定")
    print("   - 深度信息可用于验证标定结果")
    print("   - 高帧率、低延迟")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    print_calibration_tips()
