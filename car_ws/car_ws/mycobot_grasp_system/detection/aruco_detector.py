import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass
from utils.logger import GraspLogger, TaskResult, TaskStatus


@dataclass
class ArucoMarker:
    id: int
    corners: np.ndarray
    center: np.ndarray
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "center": self.center.tolist(),
            "rvec": self.rvec.tolist() if self.rvec is not None else None,
            "tvec": self.tvec.tolist() if self.tvec is not None else None
        }


class ArucoDetector:
    ARUCO_DICTS = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
        "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
        "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
        "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
        "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
        "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
        "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
        "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
        "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
        "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
        "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
    }
    
    def __init__(self, 
                 logger: Optional[GraspLogger] = None,
                 dictionary_name: str = "DICT_6X6_250",
                 camera_matrix: Optional[np.ndarray] = None,
                 dist_coeffs: Optional[np.ndarray] = None):
        self.logger = logger or GraspLogger()
        
        if dictionary_name not in self.ARUCO_DICTS:
            raise ValueError(f"未知的ArUco字典: {dictionary_name}")
        
        self.dictionary_name = dictionary_name
        self.dictionary = cv2.aruco.getPredefinedDictionary(self.ARUCO_DICTS[dictionary_name])
        self.parameters = cv2.aruco.DetectorParameters()
        
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
    
    def set_camera_params(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
    
    def detect(self, image: np.ndarray, draw: bool = True) -> List[ArucoMarker]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        corners, ids, rejected = self.detector.detectMarkers(gray)
        
        markers = []
        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                marker_corners = corners[i].reshape(-1, 2)
                
                center = np.mean(marker_corners, axis=0)
                
                marker = ArucoMarker(
                    id=int(marker_id),
                    corners=marker_corners,
                    center=center
                )
                markers.append(marker)
        
        if draw and markers:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
        
        return markers
    
    def estimate_pose(self, 
                      marker: ArucoMarker, 
                      marker_size: float) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self.camera_matrix is None or self.dist_coeffs is None:
            self.logger.error("相机参数未设置，无法估计位姿")
            return False, None, None
        
        half_size = marker_size / 2.0
        obj_points = np.array([
            [-half_size, half_size, 0],
            [half_size, half_size, 0],
            [half_size, -half_size, 0],
            [-half_size, -half_size, 0]
        ], dtype=np.float32)
        
        img_points = marker.corners.astype(np.float32)
        
        success, rvec, tvec = cv2.solvePnP(
            obj_points, img_points,
            self.camera_matrix, self.dist_coeffs
        )
        
        if success:
            marker.rvec = rvec.flatten()
            marker.tvec = tvec.flatten()
            return True, rvec.flatten(), tvec.flatten()
        
        return False, None, None
    
    def detect_and_estimate_pose(self, 
                                  image: np.ndarray, 
                                  marker_sizes: Dict[int, float],
                                  draw: bool = True) -> List[ArucoMarker]:
        markers = self.detect(image, draw)
        
        for marker in markers:
            if marker.id in marker_sizes:
                self.estimate_pose(marker, marker_sizes[marker.id])
        
        return markers
    
    def get_marker_position_3d(self, marker: ArucoMarker) -> Optional[np.ndarray]:
        if marker.tvec is not None:
            return marker.tvec
        return None
    
    def get_marker_rotation_3d(self, marker: ArucoMarker) -> Optional[np.ndarray]:
        if marker.rvec is not None:
            return marker.rvec
        return None
    
    def draw_axis(self, 
                  image: np.ndarray, 
                  marker: ArucoMarker, 
                  marker_size: float,
                  axis_length: float = 0.05) -> np.ndarray:
        if marker.rvec is None or marker.tvec is None:
            return image
        
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image
        
        cv2.drawFrameAxes(
            image, self.camera_matrix, self.dist_coeffs,
            marker.rvec.reshape(3, 1), marker.tvec.reshape(3, 1),
            axis_length
        )
        
        return image
    
    def draw_marker_info(self, 
                         image: np.ndarray, 
                         marker: ArucoMarker) -> np.ndarray:
        center = tuple(marker.center.astype(int))
        
        cv2.circle(image, center, 5, (0, 255, 0), -1)
        
        text = f"ID: {marker.id}"
        cv2.putText(image, text, (center[0] - 30, center[1] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if marker.tvec is not None:
            pos_text = f"({marker.tvec[0]*1000:.1f}, {marker.tvec[1]*1000:.1f}, {marker.tvec[2]*1000:.1f})mm"
            cv2.putText(image, pos_text, (center[0] - 50, center[1] + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        return image
    
    @staticmethod
    def generate_marker(dictionary_name: str, 
                        marker_id: int, 
                        marker_size: int = 200,
                        border_bits: int = 1) -> Optional[np.ndarray]:
        if dictionary_name not in ArucoDetector.ARUCO_DICTS:
            return None
        
        dictionary = cv2.aruco.getPredefinedDictionary(
            ArucoDetector.ARUCO_DICTS[dictionary_name]
        )
        
        marker_img = cv2.aruco.generateImageMarker(
            dictionary, marker_id, marker_size, borderBits=border_bits
        )
        
        return marker_img
    
    @staticmethod
    def save_marker(dictionary_name: str,
                    marker_id: int,
                    filepath: str,
                    marker_size: int = 200,
                    border_bits: int = 1) -> bool:
        marker_img = ArucoDetector.generate_marker(
            dictionary_name, marker_id, marker_size, border_bits
        )
        
        if marker_img is not None:
            cv2.imwrite(filepath, marker_img)
            return True
        return False


def run_interactive_detection(detector: ArucoDetector,
                               camera_id: int = 0,
                               marker_sizes: Optional[Dict[int, float]] = None) -> Optional[ArucoMarker]:
    import os
    os.environ['QT_QPA_PLATFORM'] = 'xcb'
    
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        detector.logger.error("无法打开相机")
        return None
    
    detector.logger.info("ArUco检测程序启动")
    detector.logger.info("按 'q' 键退出")
    
    detected_marker = None
    
    cv2.namedWindow("ArUco Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ArUco Detection", 800, 600)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        display = frame.copy()
        
        if marker_sizes:
            markers = detector.detect_and_estimate_pose(display, marker_sizes, draw=True)
        else:
            markers = detector.detect(display, draw=True)
        
        for marker in markers:
            display = detector.draw_marker_info(display, marker)
            if marker.tvec is not None:
                display = detector.draw_axis(display, marker, marker_sizes.get(marker.id, 0.05) if marker_sizes else 0.05)
        
        if markers:
            cv2.putText(display, f"Detected {len(markers)} markers", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(display, "No markers", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("ArUco Detection", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            if markers:
                detected_marker = markers[0]
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    return detected_marker
