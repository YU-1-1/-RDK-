# AI Decision ROS 2 系统测试方案

## 测试目标

验证"通过视觉调用VLM，并通过LLM让车行动"这一基础行为可以跑通。

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Web 界面 (端口 5274)                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐              │
│  │  视频显示    │  │  指令输入    │  │  调试面板    │              │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘              │
└─────────┼────────────────┼────────────────┼─────────────────────┘
          │                │                │
          ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ai_decision_web (Python)                     │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  ROS Bridge Node                                         │    │
│  │  - 订阅 /camera/image_raw                                │    │
│  │  - 发布 /relative_goal                                   │    │
│  │  - 发布 /cmd_vel                                         │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
          │                │
          ▼                ▼
┌─────────────────────────────────────────────────────────────────┐
│                  ai_decision_ros (C++)                          │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  AIDecisionNode                                          │    │
│  │  - 订阅 /camera/image_raw                                │    │
│  │  - 发布 /relative_goal → Nav2                            │    │
│  │  - 调用 LLMService 进行决策                               │    │
│  │  - 调用 VisionProcessor 进行视觉识别                       │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

## 数据流

```
用户指令: "找到红色方块"
    ↓
LLM 决策 (control_prompt.txt):
    ↓ 输出 JSON
{
  "action": "scan",
  "params": {},
  "reasoning": "需要先扫描环境"
}
    ↓
VisionProcessor 扫描:
    ↓ 调用 VLM (scan_prompt.txt)
    ↓ 输出 JSON
{
  "scan_id": "scan_001",
  "objects": [
    {"type": "red_block", "position": "left", "distance": "far", ...}
  ],
  "raw_description": "..."
}
    ↓
LLM 再次决策:
    ↓ 输出 JSON
{
  "action": "turn_left",
  "params": {"angle_deg": 15},
  "reasoning": "红色方块在左侧，需要转向"
}
    ↓
发布到 /relative_goal:
    Point {x: 0, y: 0, z: 15}
    ↓
Nav2 执行导航
```

---

## 测试环境准备

### 1. 安装依赖

```bash
# 系统依赖
sudo apt install -y python3-fastapi python3-uvicorn python3-opencv

# ROS 2 依赖
sudo apt install -y ros-humble-cv-bridge ros-humble-geometry-msgs

# 编译工作空间
cd /home/mox22/nav2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select ai_decision_core ai_decision_ros ai_decision_web
```

### 2. 配置 API Key

```bash
# 方式1: 环境变量
export AI_DECISION_API_KEY="your-qwen-api-key"

# 方式2: Web界面配置
# 启动后点击"API配置"按钮输入
```

### 3. 准备测试环境

- **仿真环境**: Gazebo + Nav2
- **真实环境**: 机器人 + 相机 + Nav2

---

## 测试用例

### 测试用例 1: 基础通信测试

**目的**: 验证 Web 服务与 ROS 2 节点通信正常

**步骤**:
```bash
# 终端1: 启动 Web 服务
source /home/mox22/nav2_ws/install/setup.bash
ros2 run ai_decision_web web_server

# 终端2: 检查话题
ros2 topic list | grep -E "camera|relative_goal|cmd_vel"

# 终端3: 发布测试图像
ros2 topic pub /camera/image_raw sensor_msgs/msg/Image "header: {frame_id: 'camera'}
height: 480
width: 640
encoding: 'bgr8'
data: [0]" --once

# 浏览器访问 http://localhost:5274
# 检查视频窗口是否显示
# 检查状态栏 ROS连接 是否为绿色
```

**预期结果**:
- Web 服务启动成功，端口 5274
- 话题列表包含 `/camera/image_raw`, `/relative_goal`, `/cmd_vel`
- 浏览器显示 Web 界面
- 状态栏显示 ROS 连接正常

---

### 测试用例 2: 视频流测试

**目的**: 验证相机图像能正确传输到 Web 界面

**步骤**:
```bash
# 终端1: 启动 Web 服务
ros2 run ai_decision_web web_server

# 终端2: 启动相机或发布测试图像
# 方式A: 真实相机
ros2 run usb_cam usb_cam_node_exe --ros-args -p image_topic:=/camera/image_raw

# 方式B: 仿真相机
ros2 topic pub /camera/image_raw sensor_msgs/msg/Image \
  "{header: {stamp: {sec: 0, nanosec: 0}, frame_id: 'camera'}, \
    height: 480, width: 640, encoding: 'bgr8', \
    is_bigendian: false, step: 1920, data: []}" --rate 10

# 浏览器访问 http://localhost:5274
# 观察视频窗口
```

**预期结果**:
- 视频窗口显示实时图像
- 状态栏"视频流"显示绿色

---

### 测试用例 3: 调试面板移动测试

**目的**: 验证移动命令能正确发布到 ROS 话题

**步骤**:
```bash
# 终端1: 启动 Web 服务
ros2 run ai_decision_web web_server

# 终端2: 监听 /relative_goal 话题
ros2 topic echo /relative_goal

# 浏览器操作:
# 1. 点击"前进10cm"按钮
# 2. 点击"左转15°"按钮
# 3. 点击"右转30°"按钮
```

**预期结果**:
- 点击"前进10cm"后，终端2显示:
  ```
  x: 0.1
  y: 0.0
  z: 0.0
  ```
- 点击"左转15°"后，终端2显示:
  ```
  x: 0.0
  y: 0.0
  z: 15.0
  ```
- 点击"右转30°"后，终端2显示:
  ```
  x: 0.0
  y: 0.0
  z: -30.0
  ```

---

### 测试用例 4: 扫描功能测试

**目的**: 验证 VLM 视觉识别功能

**前提条件**:
- 已配置有效的 Qwen API Key
- 相机有图像输入

**步骤**:
```bash
# 终端1: 启动 Web 服务 (带 API Key)
export AI_DECISION_API_KEY="your-api-key"
ros2 run ai_decision_web web_server

# 终端2: 发布测试图像 (或使用真实相机)
# ...

# 浏览器操作:
# 点击"扫描"按钮
```

**预期结果**:
- Web 界面显示扫描成功
- 控制台输出 VLM 识别结果

---

### 测试用例 5: 完整决策流程测试 (核心测试)

**目的**: 验证"视觉 → LLM决策 → 移动"完整流程

**测试指令**: `"向前移动20厘米"` (纯移动任务，不需要扫描)

**步骤**:
```bash
# 终端1: 启动 Nav2 (仿真或真实环境)
ros2 launch nav2_bringup navigation_launch.py

# 终端2: 启动 relative_goal_node
ros2 run my_nav2_slam_sim relative_goal_node

# 终端3: 启动 AI Decision 节点
export AI_DECISION_API_KEY="your-api-key"
ros2 run ai_decision_ros decision_node

# 终端4: 启动 Web 服务
ros2 run ai_decision_web web_server

# 终端5: 监听话题
ros2 topic echo /relative_goal

# 浏览器操作:
# 1. 选择 Control 模式
# 2. 输入指令: "向前移动20厘米"
# 3. 点击发送
```

**预期 LLM 输出**:
```json
{
  "action": "move_forward",
  "params": {"distance_cm": 20},
  "reasoning": "执行用户要求的向前移动"
}
```

**预期结果**:
- `/relative_goal` 话题收到消息: `{x: 0.2, y: 0.0, z: 0.0}`
- Nav2 开始执行导航
- 机器人向前移动约 20cm

---

### 测试用例 6: 视觉搜索任务测试

**测试指令**: `"找到红色方块"`

**步骤**:
```bash
# 同测试用例5的环境准备

# 浏览器操作:
# 输入指令: "找到红色方块"
# 点击发送
```

**预期决策流程**:

1. **第一次 LLM 调用**:
   ```json
   {
     "action": "scan",
     "params": {},
     "reasoning": "需要先扫描环境以寻找红色方块"
   }
   ```

2. **VLM 扫描结果** (示例):
   ```json
   {
     "scan_id": "scan_001",
     "objects": [
       {"type": "red_block", "position": "left", "distance": "middle", "confidence": 0.85}
     ],
     "raw_description": "场景中有一个红色方块位于左侧中间距离"
   }
   ```

3. **第二次 LLM 调用**:
   ```json
   {
     "action": "turn_left",
     "params": {"angle_deg": 15},
     "reasoning": "红色方块在左侧，需要左转以对准目标"
   }
   ```

4. **持续循环直到**:
   ```json
   {
     "action": "task_complete",
     "params": {},
     "reasoning": "已到达红色方块附近"
   }
   ```

---

## 测试检查清单

### 环境检查
- [ ] ROS 2 Humble 已安装
- [ ] 工作空间已编译 (`colcon build` 成功)
- [ ] API Key 已配置
- [ ] 相机话题 `/camera/image_raw` 有数据

### Web 服务检查
- [ ] Web 服务启动成功 (端口 5274)
- [ ] 浏览器能访问界面
- [ ] 视频窗口显示图像
- [ ] 状态栏显示连接正常

### 移动命令检查
- [ ] 点击"前进"按钮，`/relative_goal` 收到正确消息
- [ ] 点击"转向"按钮，`/relative_goal` 收到正确消息
- [ ] Nav2 能执行导航

### LLM 决策检查
- [ ] 输入"向前移动20厘米"，LLM 返回 `move_forward` 动作
- [ ] 动作参数验证通过 (distance_cm ≤ 50)

### VLM 视觉检查
- [ ] 点击"扫描"按钮，VLM 返回识别结果
- [ ] 识别结果包含 objects 数组
- [ ] 每个 object 包含 type, position, distance 字段

### 完整流程检查
- [ ] 输入搜索指令，系统能完成 scan → move → scan 循环
- [ ] 最终输出 `task_complete` 动作

---

## 常见问题排查

### 1. Web 服务无法启动

```bash
# 检查端口是否被占用
lsof -i :5274

# 检查 Python 依赖
python3 -c "import fastapi; import uvicorn; print('OK')"
```

### 2. 视频窗口黑屏

```bash
# 检查相机话题
ros2 topic hz /camera/image_raw

# 检查图像编码
ros2 topic echo /camera/image_raw --once | grep encoding
```

### 3. LLM 调用失败

```bash
# 检查 API Key
echo $AI_DECISION_API_KEY

# 测试 API 连接
curl -X POST https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions \
  -H "Authorization: Bearer $AI_DECISION_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen-plus", "messages": [{"role": "user", "content": "hello"}]}'
```

### 4. Nav2 不执行导航

```bash
# 检查 Nav2 状态
ros2 action list
ros2 action info /navigate_to_pose

# 检查 relative_goal_node 是否运行
ros2 node list | grep relative
```

---

## 测试执行顺序

1. **阶段1: 基础通信** (测试用例 1-2)
   - 验证 Web 服务和 ROS 通信

2. **阶段2: 单元功能** (测试用例 3-4)
   - 验证移动命令和扫描功能

3. **阶段3: 集成测试** (测试用例 5-6)
   - 验证完整决策流程

---

## 启动命令汇总

```bash
# 设置环境
source /opt/ros/humble/setup.bash
source /home/mox22/nav2_ws/install/setup.bash
export AI_DECISION_API_KEY="your-api-key"

# 启动 Web 服务
ros2 run ai_decision_web web_server

# 启动 AI Decision 节点
ros2 run ai_decision_ros decision_node

# 启动 relative_goal_node
ros2 run my_nav2_slam_sim relative_goal_node

# 启动 Nav2 (根据实际环境选择)
ros2 launch nav2_bringup navigation_launch.py
```
