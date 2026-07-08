# 机器人闭环测试指南

## 测试结果

### ✅ 离线测试已通过

使用 `111.jpg` 进行了完整的闭环测试：
- GroundingSAM 成功检测到物体
- LLM 决策循环正常工作
- 语义地图正确更新
- Dialog 交互流程正常
- 任务完成状态正确

---

## 机器人测试步骤

### 步骤 1: 启动 GroundingSAM 服务

```bash
# 终端 1
cd ~/nav2_ws/src/ai_decision_core/scripts
python3 grounding_sam_server.py
```

等待看到：
```
[INFO] Grounding DINO loaded successfully
[INFO] SAM loaded successfully
[INFO] Starting server on 0.0.0.0:8001
```

### 步骤 2: 启动 Gazebo 仿真

```bash
# 终端 2
source ~/nav2_ws/install/setup.bash
ros2 launch nav2_bringup tb3_simulation_launch.py
```

### 步骤 3: 启动 Nav2

```bash
# 终端 3
source ~/nav2_ws/install/setup.bash
ros2 launch nav2_bringup navigation_launch.py
```

### 步骤 4: 启动 AI Decision 节点

```bash
# 终端 4
source ~/nav2_ws/install/setup.bash
ros2 run ai_decision_ros ai_decision_node \
  --ros-args \
  -p use_sim_time:=true \
  -p fake_action_mode:=false \
  -p use_new_architecture:=true \
  -p api_key:="YOUR_API_KEY"
```

### 步骤 5: 启动 Web UI

```bash
# 终端 5
source ~/nav2_ws/install/setup.bash
ros2 run ai_decision_web web_server
```

### 步骤 6: 打开 Web 界面

浏览器访问: `http://localhost:5274`

### 步骤 7: 发送测试指令

在 Web UI 中输入：
```
寻找并靠近桌子
```

---

## 预期行为

1. **状态显示**: UI 显示 "运行中"，迭代次数递增
2. **扫描**: 机器人调用 GroundingSAM 扫描环境
3. **检测**: 机器人检测 "table" 物体
4. **语义地图**: UI 右侧显示检测到的物体
5. **Dialog**: 当找到桌子时，弹出确认对话框
6. **用户确认**: 点击 "确认" 按钮
7. **任务完成**: UI 显示 "已完成"

---

## 话题监控

### 监控决策状态
```bash
ros2 topic echo /ai_decision/task_status
```

### 监控语义地图
```bash
ros2 topic echo /ai_decision/semantic_map
```

### 监控导航目标
```bash
ros2 topic echo /ai_decision/nav_target
```

### 监控用户响应
```bash
ros2 topic echo /ai_decision/user_response
```

---

## 发送用户响应（命令行方式）

```bash
ros2 topic pub /ai_decision/user_response std_msgs/msg/String "{data: '是的，就是这个'}"
```

---

## 故障排除

### 问题 1: GroundingSAM 服务无响应
```bash
# 检查服务状态
curl http://localhost:8001/health

# 重启服务
pkill -f grounding_sam_server.py
python3 ~/nav2_ws/src/ai_decision_core/scripts/grounding_sam_server.py
```

### 问题 2: 机器人不移动
```bash
# 检查 Nav2 状态
ros2 topic echo /bt_navigator/transition_event

# 检查导航目标
ros2 topic echo /ai_decision/nav_target
```

### 问题 3: Web UI 不更新
```bash
# 检查 WebSocket 连接
# 浏览器控制台应该显示 "WebSocket connected"

# 检查话题发布
ros2 topic hz /ai_decision/task_status
```

---

## 文件清单

| 文件 | 用途 |
|------|------|
| `grounding_sam_server.py` | GroundingSAM HTTP 服务 |
| `test_closed_loop.py` | 离线闭环测试脚本 |
| `decision_node.cpp` | ROS2 决策节点 |
| `web_server.py` | Web UI 服务端 |
| `main.js` | Web UI 客户端 |

---

## 测试指令示例

1. **简单导航**: `向前走1米`
2. **物体搜索**: `寻找椅子`
3. **复杂任务**: `找到桌子并靠近它`
4. **探索任务**: `扫描周围环境`

---

## 坐标系说明

- **相机坐标系**: X右, Y下, Z前
- **机器人坐标系**: X前, Y左, Z上
- **世界坐标系**: 取决于 map frame

GroundingSAM 服务会自动进行坐标转换，输出 `robot_frame` 字段表示物体相对于机器人的位置。
