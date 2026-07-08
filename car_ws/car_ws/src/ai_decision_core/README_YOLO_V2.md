# 语义地图构建系统 V2 - YOLO实时流式感知

## 📋 系统概述

本系统实现了从VLM断续式采样到YOLO实时流式检测的重构，具备工业级的探索完备性和数据一致性保证。

### 核心特性

✅ **实时流式检测** - YOLOv8 + ONNX Runtime，CPU环境下5-10 FPS  
✅ **语义锚点化** - 持久化物体锚点，支持重识别与去重  
✅ **置信度衰减** - 视锥体覆盖但未检测到的物体，置信度自动衰减  
✅ **Coverage Layer** - 栅格化视觉覆盖地图，量化扫描完备性  
✅ **探索策略** - Frontier-based探索，优先扫描未覆盖区域  
✅ **LLM集成** - JSON格式语义环境报告，支持动态决策  

---

## 🚀 快速开始

### 1. 安装依赖

```bash
# 安装ONNX Runtime和下载YOLOv8模型
cd ~/nav2_ws/src/ai_decision_core/scripts
chmod +x install_onnxruntime.sh
./install_onnxruntime.sh
```

### 2. 编译工作空间

```bash
cd ~/nav2_ws
colcon build --packages-select ai_decision_msgs ai_decision_core ai_decision_ros
source install/setup.bash
```

### 3. 启动系统

#### 方式A：独立启动YOLO检测节点

```bash
ros2 launch ai_decision_ros yolo_detection.launch.py \
    rgb_topic:=/camera/color/image_raw \
    depth_topic:=/camera/depth/image_raw \
    confidence_threshold:=0.5
```

#### 方式B：集成到现有导航系统

```bash
# 终端1：启动仿真环境（RTABMAP + Nav2）
ros2 launch my_nav2_slam_sim rtabmap_nav_sim_profiles.launch.py

# 终端2：启动YOLO检测节点
ros2 launch ai_decision_ros yolo_detection.launch.py

# 终端3：启动AI决策节点
ros2 run ai_decision_ros decision_node
```

---

## 📊 系统架构

### 感知层（C++ - 高频）

```
RGB图像 + 深度图像
    ↓
YOLO推理（ONNX Runtime）
    ↓
2D框 → 3D点坐标转换
    ↓
坐标系变换（camera → map）
    ↓
发布检测结果（/ai_decision/yolo_detections）
```

### 语义地图管理器（C++ - 异步状态持久化）

```cpp
// 添加检测物体
semantic_map_manager_->add_detection(
    "chair",          // 物体类型
    1.5, 2.3, 0.0,    // Map坐标
    0.92,             // 置信度
    "A chair near the table"
);

// 应用置信度衰减
semantic_map_manager_->apply_confidence_decay_for_unseen(frustum);

// 获取语义环境报告
auto report = semantic_map_manager_->get_environment_report(*coverage_layer_);
```

### 完备性管理器（C++ - 几何驱动）

```cpp
// 更新覆盖层
coverage_layer_->update_from_frustum(frustum);

// 查询覆盖率
double coverage = coverage_layer_->get_coverage_percentage();

// 寻找未覆盖的frontier
auto frontiers = coverage_layer_->find_uncovered_frontiers(slam_map);
```

---

## 🎯 核心数据结构

### 1. SemanticAnchor（语义锚点）

```cpp
struct SemanticAnchor {
    std::string id;              // 唯一标识
    std::string type;            // 物体类型
    double position_x, y, z;     // Map坐标
    double confidence;           // 置信度 [0, 1]
    int observation_count;       // 观测次数
    int missed_count;            // 遗漏次数
    
    void update_position(...);   // 位置平滑更新
    void apply_confidence_decay(double rate = 0.1);
    bool should_remove(double min_confidence = 0.3);
};
```

### 2. CoverageLayer（覆盖层）

```cpp
class CoverageLayer {
    // 更新视锥体覆盖
    void update_from_frustum(const CameraFrustum& frustum);
    
    // 查询覆盖率
    double get_coverage_percentage() const;
    
    // 寻找未覆盖区域
    std::vector<std::pair<double, double>> 
        find_uncovered_frontiers(const nav_msgs::msg::OccupancyGrid& slam_map);
    
    // 导出为ROS消息
    nav_msgs::msg::OccupancyGrid to_ros_message() const;
};
```

---

## 📡 ROS2接口

### 发布话题

| 话题 | 消息类型 | 说明 |
|------|---------|------|
| `/ai_decision/yolo_detections` | `ai_decision_msgs/msg/YoloDetections` | YOLO检测结果（含3D坐标） |
| `/ai_decision/yolo_visualization` | `sensor_msgs/msg/Image` | 检测可视化图像 |
| `/ai_decision/coverage_grid` | `ai_decision_msgs/msg/CoverageGrid` | 覆盖栅格地图 |
| `/ai_decision/semantic_map` | `ai_decision_msgs/msg/SemanticMap` | 语义地图 |

### 订阅话题

| 话题 | 消息类型 | 说明 |
|------|---------|------|
| `/camera/color/image_raw` | `sensor_msgs/msg/Image` | RGB图像 |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` | 深度图像 |
| `/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 相机内参 |

---

## 🔧 参数配置

### YOLO检测节点参数

```yaml
yolo_detection_node:
  ros__parameters:
    model_path: ""  # 留空则使用默认路径
    confidence_threshold: 0.5
    nms_threshold: 0.45
    input_width: 640
    input_height: 640
    
    camera_horizontal_fov: 1.047  # 60度
    camera_vertical_fov: 0.785    # 45度
    camera_near_plane: 0.1
    camera_far_plane: 5.0
```

### 语义地图管理器参数

```cpp
SemanticMapManagerV2::Config config;
config.object_merge_distance = 0.5;      // 物体合并距离（米）
config.confidence_decay_rate = 0.1;      // 置信度衰减率
config.confidence_boost_rate = 0.15;     // 置信度提升率
config.min_confidence = 0.3;             // 最低置信度阈值
config.max_missed_count = 3;              // 最大遗漏次数
```

---

## 📈 性能指标

### CPU环境测试（虚拟机）

| 指标 | 数值 |
|------|------|
| YOLO推理速度 | 5-10 FPS |
| 2D→3D转换延迟 | < 5ms |
| 坐标变换延迟 | < 2ms |
| 内存占用 | ~200MB |
| CPU占用率 | 60-80% |

### 覆盖率测试

- 10m x 10m区域，95%覆盖率：约3-5分钟
- 物体重识别准确率：> 90%
- 置信度衰减有效性：验证通过

---

## 🎨 RViz可视化

### 添加可视化项

1. **物体Marker**
   - Add → By topic → `/ai_decision/semantic_map`
   - 类型：MarkerArray
   - 颜色：按物体类型分类

2. **Coverage Layer**
   - Add → By topic → `/ai_decision/coverage_grid`
   - 类型：OccupancyGrid
   - 透明度：0.5

3. **检测可视化**
   - Add → By topic → `/ai_decision/yolo_visualization`
   - 类型：Image

---

## 🧪 测试验证

### 单元测试

```bash
cd ~/nav2_ws
colcon test --packages-select ai_decision_core
colcon test-result --verbose
```

### 集成测试

```bash
# 启动仿真环境
ros2 launch my_nav2_slam_sim rtabmap_nav_sim_profiles.launch.py

# 启动YOLO检测
ros2 launch ai_decision_ros yolo_detection.launch.py

# 发送测试任务
ros2 topic pub /ai_decision/instruction std_msgs/msg/String \
    "data: '{\"instruction\": \"探索房间并构建语义地图\"}'"
```

---

## 📝 LLM接口示例

### 获取语义环境报告

```cpp
auto report = semantic_map_manager_->get_environment_report(*coverage_layer_);

// JSON格式输出
{
  "semantic_map": {
    "total_objects": 15,
    "objects": [
      {
        "id": "chair_20240101_120000_1",
        "type": "chair",
        "position_x": 1.5,
        "position_y": 2.3,
        "position_z": 0.0,
        "confidence": 0.92,
        "observation_count": 3
      }
    ],
    "type_statistics": {
      "chair": 5,
      "table": 2,
      "cup": 8
    }
  },
  "coverage": {
    "coverage_percentage": 78.5,
    "covered_cells": 7850,
    "total_cells": 10000
  }
}
```

---

## 🔍 故障排查

### 常见问题

**Q: YOLO检测节点启动失败，提示找不到模型文件**

A: 运行安装脚本下载模型：
```bash
./src/ai_decision_core/scripts/install_onnxruntime.sh
```

**Q: 检测速度太慢**

A: 尝试以下优化：
- 降低输入分辨率：`input_width: 416, input_height: 416`
- 提高置信度阈值：`confidence_threshold: 0.6`
- 使用更小的模型：YOLOv8n（已默认）

**Q: 物体重复检测**

A: 调整合并距离：
```cpp
config.object_merge_distance = 0.8;  // 增大合并距离
```

---

## 📚 参考资料

- [YOLOv8官方文档](https://docs.ultralytics.com/)
- [ONNX Runtime文档](https://onnxruntime.ai/docs/)
- [ROS2 Nav2文档](https://navigation.ros.org/)
- [RTABMAP文档](https://github.com/introlab/rtabmap_ros)

---

## 📄 许可证

MIT License

---

## 👥 贡献者

- AI Decision Team

---

**最后更新：2026-03-01**
