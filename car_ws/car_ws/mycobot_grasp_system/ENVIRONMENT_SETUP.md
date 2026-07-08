# mycobot_grasp_system 环境配置说明

## 环境信息

- **Python版本**: 3.10.12
- **OpenCV版本**: 4.13.0
- **NumPy版本**: 2.2.6
- **pyrealsense2**: 已安装（版本2.57.7）
- **RealSense SDK**: 2.51.1

## D435相机配置

### 当前配置的相机

1. **机械臂抓取相机**
   - 序列号: `152222070872`
   - 用途: 色块检测和抓取
   - 程序: `color_block_follower_d435_eye_in_hand.py`

2. **导航相机**
   - 序列号: `136522070687`
   - 用途: 导航和SLAM
   - Launch文件: `cameras_only.launch.py`

### 多相机支持

系统支持同时连接多个D435相机，通过序列号区分：

- **D435Camera类**已添加`serial_number`参数支持
- **主程序**已添加`--serial`参数支持
- 默认使用机械臂抓取相机序列号: `152222070872`

## 使用方法

### 1. 运行环境测试

```bash
cd /home/fjj/car_ws/mycobot_grasp_system

# 完整环境测试
python3 test_full_environment.py

# 检测连接的RealSense设备
python3 detect_realsense_devices.py

# 测试指定序列号的相机
python3 test_camera_serial.py
```

### 2. 运行抓取程序

```bash
cd /home/fjj/car_ws/mycobot_grasp_system

# 使用默认序列号（152222070872）
python3 color_block_follower_d435_eye_in_hand.py

# 指定相机序列号
python3 color_block_follower_d435_eye_in_hand.py --serial 152222070872

# 指定其他参数
python3 color_block_follower_d435_eye_in_hand.py \
    --color black \
    --size 40.0 \
    --port /dev/ttyACM2 \
    --serial 152222070872
```

### 3. 同时运行两个相机

当两个D435同时连接时：

```bash
# 终端1: 运行导航程序（使用序列号136522070687）
ros2 launch my_nav2_slam_sim cameras_only.launch.py

# 终端2: 运行抓取程序（使用序列号152222070872）
cd /home/fjj/car_ws/mycobot_grasp_system
python3 color_block_follower_d435_eye_in_hand.py --serial 152222070872
```

## 参数说明

### color_block_follower_d435_eye_in_hand.py 参数

- `--camera`: 相机ID（默认: 0）
- `--color`: 目标颜色，可选black/red/blue/green/yellow（默认: black）
- `--size`: 色块边长，单位毫米（默认: 40.0）
- `--port`: 机械臂串口（默认: /dev/ttyACM2）
- `--serial`: D435相机序列号（默认: 152222070872）

## 已安装的依赖包

```
numpy==2.2.6
opencv-python==4.9.0.80
opencv-contrib-python==4.13.0.92
pymycobot==4.0.4
pyyaml==5.4.1
scipy==1.15.3
ultralytics==8.4.33
pyrealsense2==2.57.7.10387
```

## 配置文件

- `config/hand_eye_params.npz`: 手眼标定参数
- `config/d435_camera_params.npz`: D435相机参数
- `config/items_config.yaml`: 物品配置

## 注意事项

1. **相机序列号**: 每个D435都有唯一的序列号，确保配置正确
2. **USB连接**: D435需要USB 3.0接口以获得最佳性能
3. **权限问题**: 如遇权限问题，可能需要配置udev规则
4. **机械臂连接**: 完整运行需要连接机械臂到指定串口
5. **环境隔离**: 已安装的包不会影响系统其他Python环境

## 故障排查

### 1. 检测不到相机

```bash
# 检查USB连接
lsusb | grep Intel

# 检查设备权限
ls -la /dev/video*

# 运行检测脚本
python3 detect_realsense_devices.py
```

### 2. 相机初始化失败

```bash
# 检查RealSense SDK
rs-enumerate-devices --short

# 检查pyrealsense2
python3 -c "import pyrealsense2 as rs; print('OK')"
```

### 3. 序列号不匹配

```bash
# 查看当前连接的设备序列号
python3 detect_realsense_devices.py

# 使用正确的序列号运行程序
python3 color_block_follower_d435_eye_in_hand.py --serial <正确的序列号>
```

## 开发说明

### D435Camera类修改

已添加`serial_number`参数支持：

```python
camera = D435Camera(
    logger=logger,
    width=640,
    height=480,
    fps=30,
    serial_number="152222070872"  # 指定设备序列号
)
```

### 添加新的D435相机

1. 连接新的D435相机
2. 运行`detect_realsense_devices.py`获取序列号
3. 在程序中使用`--serial`参数指定序列号
4. 或在代码中设置`serial_number`参数

## 测试脚本说明

- `test_environment.py`: 基础环境测试
- `test_simulation.py`: 模拟运行测试（无需硬件）
- `test_camera_serial.py`: 测试指定序列号的相机
- `test_full_environment.py`: 完整环境测试
- `detect_realsense_devices.py`: 检测连接的RealSense设备
