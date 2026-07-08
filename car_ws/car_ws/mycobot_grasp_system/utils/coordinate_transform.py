import numpy as np
from typing import Tuple, Optional
from scipy.spatial.transform import Rotation


class CoordinateTransformer:
    def __init__(self, hand_eye_matrix: Optional[np.ndarray] = None):
        self.hand_eye_matrix = hand_eye_matrix
    
    def set_hand_eye_matrix(self, matrix: np.ndarray):
        self.hand_eye_matrix = matrix
    
    @staticmethod
    def rotation_vector_to_matrix(rvec: np.ndarray) -> np.ndarray:
        return Rotation.from_rotvec(rvec).as_matrix()
    
    @staticmethod
    def matrix_to_rotation_vector(R: np.ndarray) -> np.ndarray:
        return Rotation.from_matrix(R).as_rotvec()
    
    @staticmethod
    def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6
        
        if not singular:
            rx = np.arctan2(R[2, 1], R[2, 2])
            ry = np.arctan2(-R[2, 0], sy)
            rz = np.arctan2(R[1, 0], R[0, 0])
        else:
            rx = np.arctan2(-R[1, 2], R[1, 1])
            ry = np.arctan2(-R[2, 0], sy)
            rz = 0
        
        return np.degrees(rx), np.degrees(ry), np.degrees(rz)
    
    @staticmethod
    def euler_to_rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
        rx, ry, rz = np.radians(rx), np.radians(ry), np.radians(rz)
        return Rotation.from_euler('xyz', [rx, ry, rz]).as_matrix()
    
    @staticmethod
    def create_transformation_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array(t).flatten()
        return T
    
    @staticmethod
    def invert_transformation(T: np.ndarray) -> np.ndarray:
        T_inv = np.eye(4)
        T_inv[:3, :3] = T[:3, :3].T
        T_inv[:3, 3] = -T[:3, :3].T @ T[:3, 3]
        return T_inv
    
    def transform_point(self, point: np.ndarray, T: np.ndarray) -> np.ndarray:
        if point.shape == (3,):
            point_homo = np.append(point, 1.0)
        else:
            point_homo = point
        
        transformed = T @ point_homo
        return transformed[:3]
    
    def camera_to_base(self, point_camera: np.ndarray, 
                       camera_to_end_effector: np.ndarray,
                       end_effector_to_base: np.ndarray) -> np.ndarray:
        if self.hand_eye_matrix is None:
            raise ValueError("手眼矩阵未设置")
        
        T_cam_to_ee = self.hand_eye_matrix
        T_ee_to_base = end_effector_to_base
        
        T_cam_to_base = T_ee_to_base @ T_cam_to_ee
        
        return self.transform_point(point_camera, T_cam_to_base)
    
    def transform_aruco_to_grasp_position(self, 
                                          aruco_center: np.ndarray,
                                          aruco_rvec: np.ndarray,
                                          offset_x: float = 0.0,
                                          offset_y: float = 0.0,
                                          offset_z: float = 0.0,
                                          approach_height: float = 50.0) -> Tuple[np.ndarray, np.ndarray]:
        R_aruco = self.rotation_vector_to_matrix(aruco_rvec)
        
        offset_in_aruco = np.array([offset_x, offset_y, offset_z])
        
        grasp_position = aruco_center + R_aruco @ offset_in_aruco
        
        approach_position = grasp_position.copy()
        approach_position[2] += approach_height
        
        grasp_rvec = aruco_rvec.copy()
        
        return grasp_position, approach_position, grasp_rvec
    
    def calculate_grasp_coords(self,
                               aruco_position: np.ndarray,
                               aruco_rotation: np.ndarray,
                               item_offset: Tuple[float, float, float],
                               item_rotation_offset: float = 0.0,
                               approach_height: float = 50.0) -> dict:
        grasp_pos, approach_pos, grasp_rvec = self.transform_aruco_to_grasp_position(
            aruco_center=aruco_position,
            aruco_rvec=aruco_rotation,
            offset_x=item_offset[0],
            offset_y=item_offset[1],
            offset_z=item_offset[2],
            approach_height=approach_height
        )
        
        rx, ry, rz = self.rotation_matrix_to_euler(
            self.rotation_vector_to_matrix(grasp_rvec)
        )
        
        rz += item_rotation_offset
        
        return {
            "grasp_position": grasp_pos,
            "approach_position": approach_pos,
            "grasp_rotation": {"rx": rx, "ry": ry, "rz": rz}
        }
