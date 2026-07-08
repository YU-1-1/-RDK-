import yaml
import os
import numpy as np
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field


@dataclass
class ItemConfig:
    name: str
    aruco_id: int
    aruco_size: float
    offset_x: float = 0.0
    offset_y: float = 0.0
    offset_z: float = 0.0
    gripper_width: int = 50
    gripper_rotation: float = 0.0
    approach_height: float = 50.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "aruco_id": self.aruco_id,
            "aruco_size": self.aruco_size,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "offset_z": self.offset_z,
            "gripper_width": self.gripper_width,
            "gripper_rotation": self.gripper_rotation,
            "approach_height": self.approach_height
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ItemConfig":
        return cls(
            name=data.get("name", "unknown"),
            aruco_id=data.get("aruco_id", 0),
            aruco_size=data.get("aruco_size", 0.05),
            offset_x=data.get("offset_x", 0.0),
            offset_y=data.get("offset_y", 0.0),
            offset_z=data.get("offset_z", 0.0),
            gripper_width=data.get("gripper_width", 50),
            gripper_rotation=data.get("gripper_rotation", 0.0),
            approach_height=data.get("approach_height", 50.0)
        )


@dataclass
class CameraParams:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CameraParams":
        return cls(
            camera_matrix=np.array(data["camera_matrix"]),
            dist_coeffs=np.array(data["dist_coeffs"])
        )
    
    def save(self, filepath: str):
        np.savez(filepath, 
                 camera_matrix=self.camera_matrix, 
                 dist_coeffs=self.dist_coeffs)
    
    @classmethod
    def load(cls, filepath: str) -> "CameraParams":
        data = np.load(filepath)
        return cls(
            camera_matrix=data["camera_matrix"],
            dist_coeffs=data["dist_coeffs"]
        )


@dataclass
class HandEyeParams:
    rotation_matrix: np.ndarray
    translation_vector: np.ndarray
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rotation_matrix": self.rotation_matrix.tolist(),
            "translation_vector": self.translation_vector.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HandEyeParams":
        return cls(
            rotation_matrix=np.array(data["rotation_matrix"]),
            translation_vector=np.array(data["translation_vector"])
        )
    
    def save(self, filepath: str):
        np.savez(filepath,
                 rotation_matrix=self.rotation_matrix,
                 translation_vector=self.translation_vector)
    
    @classmethod
    def load(cls, filepath: str) -> "HandEyeParams":
        data = np.load(filepath)
        return cls(
            rotation_matrix=data["rotation_matrix"],
            translation_vector=data["translation_vector"]
        )
    
    def get_transformation_matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.rotation_matrix
        # 确保translation_vector是1维数组
        t = np.array(self.translation_vector).flatten()
        T[:3, 3] = t
        return T


class ConfigManager:
    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
        os.makedirs(config_dir, exist_ok=True)
        
        self.camera_params: Optional[CameraParams] = None
        self.hand_eye_params: Optional[HandEyeParams] = None
        self.items: Dict[int, ItemConfig] = {}
        
        self._load_configs()
    
    def _load_configs(self):
        camera_file = os.path.join(self.config_dir, "camera_params.npz")
        if os.path.exists(camera_file):
            try:
                self.camera_params = CameraParams.load(camera_file)
            except Exception as e:
                print(f"加载相机参数失败: {e}")
        
        hand_eye_file = os.path.join(self.config_dir, "hand_eye_params.npz")
        if os.path.exists(hand_eye_file):
            try:
                self.hand_eye_params = HandEyeParams.load(hand_eye_file)
            except Exception as e:
                print(f"加载手眼参数失败: {e}")
        
        items_file = os.path.join(self.config_dir, "items_config.yaml")
        if os.path.exists(items_file):
            try:
                with open(items_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    if data and "items" in data:
                        for item_data in data["items"]:
                            item = ItemConfig.from_dict(item_data)
                            self.items[item.aruco_id] = item
            except Exception as e:
                print(f"加载物品配置失败: {e}")
    
    def save_camera_params(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray):
        self.camera_params = CameraParams(camera_matrix, dist_coeffs)
        filepath = os.path.join(self.config_dir, "camera_params.npz")
        self.camera_params.save(filepath)
    
    def save_hand_eye_params(self, rotation_matrix: np.ndarray, translation_vector: np.ndarray):
        # 确保数组形状正确
        R = np.array(rotation_matrix)
        t = np.array(translation_vector).flatten()  # 确保是一维数组
        self.hand_eye_params = HandEyeParams(R, t)
        filepath = os.path.join(self.config_dir, "hand_eye_params.npz")
        self.hand_eye_params.save(filepath)
    
    def add_item(self, item: ItemConfig):
        self.items[item.aruco_id] = item
        self._save_items()
    
    def remove_item(self, aruco_id: int):
        if aruco_id in self.items:
            del self.items[aruco_id]
            self._save_items()
    
    def get_item(self, aruco_id: int) -> Optional[ItemConfig]:
        return self.items.get(aruco_id)
    
    def _save_items(self):
        items_file = os.path.join(self.config_dir, "items_config.yaml")
        data = {
            "items": [item.to_dict() for item in self.items.values()]
        }
        with open(items_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    
    def is_calibrated(self) -> bool:
        return self.camera_params is not None and self.hand_eye_params is not None
    
    def get_camera_matrix(self) -> Optional[np.ndarray]:
        return self.camera_params.camera_matrix if self.camera_params else None
    
    def get_dist_coeffs(self) -> Optional[np.ndarray]:
        return self.camera_params.dist_coeffs if self.camera_params else None
    
    def get_hand_eye_matrix(self) -> Optional[np.ndarray]:
        return self.hand_eye_params.get_transformation_matrix() if self.hand_eye_params else None
