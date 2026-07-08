import time
from typing import Optional, List, Tuple
from utils.logger import GraspLogger, TaskResult, TaskStatus

try:
    from pymycobot import MyCobot
    MYCOBOT_AVAILABLE = True
except ImportError:
    MYCOBOT_AVAILABLE = False
    MyCobot = None


class RobotArmController:
    def __init__(self, 
                 port: str = "/dev/ttyUSB0",
                 baudrate: int = 115200,
                 logger: Optional[GraspLogger] = None):
        self.logger = logger or GraspLogger()
        self.port = port
        self.baudrate = baudrate
        self.mycobot: Optional[MyCobot] = None
        self.connected = False
        self.default_speed = 30
    
    def connect(self) -> TaskResult:
        if not MYCOBOT_AVAILABLE:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="pymycobot库未安装，请运行: pip install pymycobot",
                error_code=3001
            )
        
        try:
            self.mycobot = MyCobot(self.port, self.baudrate)
            time.sleep(0.5)
            
            # 设置fresh mode为1，使机械臂能够实时响应坐标命令
            try:
                self.mycobot.set_fresh_mode(1)
                self.logger.info("已设置fresh_mode = 1")
            except Exception as e:
                self.logger.warning(f"设置fresh_mode失败: {e}")
            
            self.connected = True
            self.logger.info(f"机械臂连接成功: {self.port} @ {self.baudrate}")
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"机械臂连接成功: {self.port}"
            )
        except Exception as e:
            self.connected = False
            self.logger.error(f"机械臂连接失败: {e}")
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"机械臂连接失败: {str(e)}",
                error_code=3002
            )
    
    def disconnect(self):
        if self.mycobot:
            self.connected = False
            self.logger.info("机械臂已断开连接")
    
    def get_coords(self) -> Optional[List[float]]:
        if not self.connected or not self.mycobot:
            self.logger.error("机械臂未连接")
            return None
        
        try:
            coords = self.mycobot.get_coords()
            # pymycobot可能返回错误码（整数）而不是坐标列表
            if not isinstance(coords, (list, tuple)):
                self.logger.error(f"获取坐标失败，返回错误码: {coords}")
                return None
            if len(coords) < 6:
                self.logger.error(f"坐标数据不完整: {coords}")
                return None
            return list(coords)
        except Exception as e:
            self.logger.error(f"获取坐标失败: {e}")
            return None
    
    def get_angles(self) -> Optional[List[float]]:
        if not self.connected or not self.mycobot:
            self.logger.error("机械臂未连接")
            return None
        
        try:
            angles = self.mycobot.get_angles()
            return angles
        except Exception as e:
            self.logger.error(f"获取角度失败: {e}")
            return None
    
    def send_coords(self, 
                    coords: List[float], 
                    speed: int = None,
                    mode: int = 0) -> TaskResult:
        if not self.connected or not self.mycobot:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="机械臂未连接",
                error_code=3003
            )
        
        if len(coords) != 6:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"坐标数据不完整，需要6个值[x,y,z,rx,ry,rz]，收到{len(coords)}个",
                error_code=3004
            )
        
        speed = speed or self.default_speed
        
        try:
            self.mycobot.send_coords(coords, speed, mode)
            self.logger.log_arm_action("移动到坐标", {
                "x": coords[0], "y": coords[1], "z": coords[2],
                "rx": coords[3], "ry": coords[4], "rz": coords[5],
                "speed": speed, "mode": mode
            }, True)
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"发送坐标成功: {coords}"
            )
        except Exception as e:
            self.logger.log_arm_action("移动到坐标", {
                "x": coords[0], "y": coords[1], "z": coords[2],
                "rx": coords[3], "ry": coords[4], "rz": coords[5]
            }, False)
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"发送坐标失败: {str(e)}",
                error_code=3005
            )
    
    def send_angles(self, 
                    angles: List[float], 
                    speed: int = None) -> TaskResult:
        if not self.connected or not self.mycobot:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="机械臂未连接",
                error_code=3003
            )
        
        if len(angles) != 6:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"角度数据不完整，需要6个值，收到{len(angles)}个",
                error_code=3006
            )
        
        speed = speed or self.default_speed
        
        try:
            self.mycobot.send_angles(angles, speed)
            self.logger.info(f"发送角度成功: {angles}, 速度: {speed}")
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message=f"发送角度成功: {angles}"
            )
        except Exception as e:
            self.logger.error(f"发送角度失败: {e}")
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"发送角度失败: {str(e)}",
                error_code=3007
            )
    
    def move_to_position(self, 
                         x: float, y: float, z: float,
                         rx: float, ry: float, rz: float,
                         speed: int = None) -> TaskResult:
        return self.send_coords([x, y, z, rx, ry, rz], speed)
    
    def move_relative(self, 
                      dx: float = 0, dy: float = 0, dz: float = 0,
                      drx: float = 0, dry: float = 0, drz: float = 0,
                      speed: int = None) -> TaskResult:
        current_coords = self.get_coords()
        if current_coords is None:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="无法获取当前坐标",
                error_code=3008
            )
        
        new_coords = [
            current_coords[0] + dx,
            current_coords[1] + dy,
            current_coords[2] + dz,
            current_coords[3] + drx,
            current_coords[4] + dry,
            current_coords[5] + drz
        ]
        
        return self.send_coords(new_coords, speed)
    
    def wait_for_arrival(self, 
                         target_coords: List[float],
                         tolerance: float = 2.0,
                         timeout: float = 30.0) -> TaskResult:
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            current_coords = self.get_coords()
            if current_coords is None:
                time.sleep(0.1)
                continue
            
            position_error = sum([
                abs(current_coords[i] - target_coords[i]) ** 2
                for i in range(3)
            ]) ** 0.5
            
            rotation_error = sum([
                abs(current_coords[i] - target_coords[i]) ** 2
                for i in range(3, 6)
            ]) ** 0.5
            
            if position_error < tolerance and rotation_error < tolerance:
                self.logger.info(f"机械臂已到达目标位置，位置误差: {position_error:.2f}, 姿态误差: {rotation_error:.2f}")
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    message="机械臂已到达目标位置",
                    data={
                        "position_error": position_error,
                        "rotation_error": rotation_error
                    }
                )
            
            time.sleep(0.1)
        
        return TaskResult(
            status=TaskStatus.FAILED,
            message=f"等待到达超时，目标: {target_coords}",
            error_code=3009
        )
    
    def move_to_coords_and_wait(self,
                                 coords: List[float],
                                 speed: int = None,
                                 tolerance: float = 2.0,
                                 timeout: float = 30.0) -> TaskResult:
        result = self.send_coords(coords, speed)
        if result.status != TaskStatus.SUCCESS:
            return result
        
        return self.wait_for_arrival(coords, tolerance, timeout)
    
    def go_home(self, speed: int = None) -> TaskResult:
        home_angles = [0, 0, 0, 0, 0, 0]
        return self.send_angles(home_angles, speed)
    
    def stop(self):
        if self.connected and self.mycobot:
            try:
                self.mycobot.stop()
                self.logger.info("机械臂已停止")
            except Exception as e:
                self.logger.error(f"停止机械臂失败: {e}")
    
    def set_speed(self, speed: int):
        self.default_speed = speed
        self.logger.info(f"默认速度设置为: {speed}")
    
    def is_moving(self) -> bool:
        if not self.connected or not self.mycobot:
            return False
        
        try:
            return self.mycobot.is_moving()
        except:
            return False
    
    def power_on(self) -> TaskResult:
        if not self.connected or not self.mycobot:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="机械臂未连接",
                error_code=3003
            )
        
        try:
            self.mycobot.power_on()
            self.logger.info("机械臂已上电")
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message="机械臂已上电"
            )
        except Exception as e:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"上电失败: {str(e)}",
                error_code=3010
            )
    
    def power_off(self) -> TaskResult:
        if not self.connected or not self.mycobot:
            return TaskResult(
                status=TaskStatus.FAILED,
                message="机械臂未连接",
                error_code=3003
            )
        
        try:
            self.mycobot.power_off()
            self.logger.info("机械臂已断电")
            return TaskResult(
                status=TaskStatus.SUCCESS,
                message="机械臂已断电"
            )
        except Exception as e:
            return TaskResult(
                status=TaskStatus.FAILED,
                message=f"断电失败: {str(e)}",
                error_code=3011
            )
