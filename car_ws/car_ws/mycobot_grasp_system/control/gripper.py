import time
from typing import Optional
from utils.logger import GraspLogger, TaskResult, TaskStatus

try:
    from pymycobot import MyCobot
    MYCOBOT_AVAILABLE = True
except ImportError:
    MYCOBOT_AVAILABLE = False
    MyCobot = None


class GripperController:
    GRIPPER_OPEN = 100
    GRIPPER_CLOSE = 0
    
    def __init__(self,
                 mycobot_instance=None,
                 logger: Optional[GraspLogger] = None):
        self.logger = logger or GraspLogger()
        self.mycobot = mycobot_instance
        self.default_speed = 50
    
    def set_mycobot(self, mycobot_instance):
        self.mycobot = mycobot_instance
    
    def set_value(self, value: int, speed: int = None) -> TaskResult:
        if self.mycobot is None:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="夹爪控制器未关联机械臂实例",
                error_code=4001
            )
        
        value = max(0, min(100, value))
        speed = speed or self.default_speed
        
        try:
            self.mycobot.set_gripper_value(value, speed)
            self.logger.log_gripper_action("设置夹爪值", value, True)
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"夹爪值设置为 {value}，速度 {speed}"
            )
        except Exception as e:
            self.logger.log_gripper_action("设置夹爪值", value, False)
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"设置夹爪值失败: {str(e)}",
                error_code=4002
            )
    
    def open(self, speed: int = None) -> TaskResult:
        return self.set_value(self.GRIPPER_OPEN, speed)
    
    def close(self, speed: int = None) -> TaskResult:
        return self.set_value(self.GRIPPER_CLOSE, speed)
    
    def set_width(self, width_mm: float, speed: int = None) -> TaskResult:
        value = int(width_mm * 10)
        value = max(0, min(100, value))
        return self.set_value(value, speed)
    
    def get_value(self) -> Optional[int]:
        if self.mycobot is None:
            self.logger.error("夹爪控制器未关联机械臂实例")
            return None
        
        try:
            value = self.mycobot.get_gripper_value()
            return value
        except Exception as e:
            self.logger.error(f"获取夹爪值失败: {e}")
            return None
    
    def is_moving(self) -> bool:
        if self.mycobot is None:
            return False
        
        try:
            return self.mycobot.is_gripper_moving()
        except:
            return False
    
    def wait_for_stop(self, timeout: float = 5.0) -> TaskResult:
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if not self.is_moving():
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    message="夹爪已停止"
                )
            time.sleep(0.05)
        
        return TaskResult(
            status=TaskStatus.FAILED,
            message="等待夹爪停止超时",
            error_code=4003
        )
    
    def calibrate(self) -> TaskResult:
        if self.mycobot is None:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="夹爪控制器未关联机械臂实例",
                error_code=4001
            )
        
        try:
            self.mycobot.set_gripper_init()
            self.logger.info("夹爪已校准")
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message="夹爪校准完成"
            )
        except Exception as e:
            self.logger.error(f"夹爪校准失败: {e}")
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"夹爪校准失败: {str(e)}",
                error_code=4004
            )
    
    def grasp_object(self, 
                     gripper_width: int,
                     speed: int = None) -> TaskResult:
        if gripper_width < 0 or gripper_width > 100:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"夹爪宽度值无效: {gripper_width}，应在0-100之间",
                error_code=4005
            )
        
        result = self.set_value(gripper_width, speed)
        if result.status != TaskStatus.SUCCESS:
            return result
        
        wait_result = self.wait_for_stop()
        if wait_result.status != TaskStatus.SUCCESS:
            return wait_result
        
        current_value = self.get_value()
        if current_value is not None:
            if current_value > gripper_width + 5:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    message=f"抓取成功，夹爪闭合到 {current_value}",
                    data={"final_value": current_value, "grasped": True}
                )
            else:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    message=f"抓取完成，夹爪值为 {current_value}",
                    data={"final_value": current_value, "grasped": True}
                )
        
        return TaskResult(
            status=TaskStatus.SUCCESS,
            message="抓取动作完成"
        )
    
    def release_object(self, speed: int = None) -> TaskResult:
        result = self.open(speed)
        if result.status != TaskStatus.SUCCESS:
            return result
        
        wait_result = self.wait_for_stop()
        return wait_result
    
    def set_speed(self, speed: int):
        self.default_speed = speed
        self.logger.info(f"夹爪默认速度设置为: {speed}")
