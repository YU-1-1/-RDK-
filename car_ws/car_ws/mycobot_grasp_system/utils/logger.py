import logging
import os
from datetime import datetime
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Dict, Any, List


class TaskStatus(Enum):
    SUCCESS = "success"
    FAILED = "failed"
    IN_PROGRESS = "in_progress"
    PENDING = "pending"


@dataclass
class TaskResult:
    status: TaskStatus
    message: str
    data: Optional[Dict[str, Any]] = None
    error_code: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "status": self.status.value,
            "message": self.message,
        }
        if self.data:
            result["data"] = self.data
        if self.error_code is not None:
            result["error_code"] = self.error_code
        return result


class GraspLogger:
    def __init__(self, log_dir: str = "logs", log_level: int = logging.INFO):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.logger = logging.getLogger("GraspSystem")
        self.logger.setLevel(log_level)
        
        if not self.logger.handlers:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = os.path.join(log_dir, f"grasp_{timestamp}.log")
            
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(log_level)
            
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            
            formatter = logging.Formatter(
                "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)
            
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
        
        self.task_results: List[TaskResult] = []

    def info(self, message: str):
        self.logger.info(message)

    def warning(self, message: str):
        self.logger.warning(message)

    def error(self, message: str):
        self.logger.error(message)

    def debug(self, message: str):
        self.logger.debug(message)

    def log_task_start(self, task_name: str):
        self.info(f"========== 任务开始: {task_name} ==========")

    def log_task_end(self, task_name: str, result: TaskResult):
        self.task_results.append(result)
        status_str = "成功" if result.status == TaskStatus.SUCCESS else "失败"
        self.info(f"========== 任务结束: {task_name} - {status_str} ==========")
        self.info(f"结果: {result.message}")
        if result.data:
            self.info(f"数据: {result.data}")
        if result.error_code is not None:
            self.error(f"错误代码: {result.error_code}")

    def log_vision_result(self, marker_id: int, position: Dict[str, float], rotation: Optional[Dict[str, float]] = None):
        self.info(f"视觉识别结果 - ArUco ID: {marker_id}")
        self.info(f"  位置: x={position.get('x', 0):.2f}, y={position.get('y', 0):.2f}, z={position.get('z', 0):.2f}")
        if rotation:
            self.info(f"  姿态: rx={rotation.get('rx', 0):.2f}, ry={rotation.get('ry', 0):.2f}, rz={rotation.get('rz', 0):.2f}")

    def log_arm_action(self, action: str, coords: Dict[str, float], success: bool):
        status = "成功" if success else "失败"
        self.info(f"机械臂动作: {action} - {status}")
        self.info(f"  目标坐标: {coords}")

    def log_gripper_action(self, action: str, value: int, success: bool):
        status = "成功" if success else "失败"
        self.info(f"夹爪动作: {action} (值={value}) - {status}")

    def log_calibration_result(self, calib_type: str, success: bool, error: Optional[str] = None):
        status = "成功" if success else "失败"
        self.info(f"标定结果: {calib_type} - {status}")
        if error:
            self.error(f"  错误: {error}")

    def get_summary(self) -> Dict[str, Any]:
        total = len(self.task_results)
        success_count = sum(1 for r in self.task_results if r.status == TaskStatus.SUCCESS)
        failed_count = sum(1 for r in self.task_results if r.status == TaskStatus.FAILED)
        
        return {
            "total_tasks": total,
            "success_count": success_count,
            "failed_count": failed_count,
            "success_rate": success_count / total if total > 0 else 0,
            "results": [r.to_dict() for r in self.task_results]
        }
