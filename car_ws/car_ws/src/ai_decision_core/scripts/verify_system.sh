#!/bin/bash
# Quick verification script for YOLO Semantic Map System V2

echo "======================================"
echo "YOLO Semantic Map System V2 - Verification"
echo "======================================"
echo ""

# Check ONNX Runtime
echo "[1/5] Checking ONNX Runtime installation..."
if [ -f /usr/local/lib/libonnxruntime.so ]; then
    echo "✓ ONNX Runtime found: $(ls -lh /usr/local/lib/libonnxruntime.so | awk '{print $9}')"
else
    echo "✗ ONNX Runtime not found"
    echo "  Run: ./src/ai_decision_core/scripts/install_onnxruntime.sh"
    exit 1
fi

# Check YOLO model
echo ""
echo "[2/5] Checking YOLO model..."
MODEL_PATH="$HOME/nav2_ws/src/ai_decision_core/models/yolov8n.onnx"
if [ -f "$MODEL_PATH" ]; then
    MODEL_SIZE=$(du -h "$MODEL_PATH" | cut -f1)
    echo "✓ YOLO model found: $MODEL_PATH"
    echo "  Size: $MODEL_SIZE"
else
    echo "✗ YOLO model not found at: $MODEL_PATH"
    echo "  Run: ./src/ai_decision_core/scripts/install_onnxruntime.sh"
    exit 1
fi

# Check ROS2 workspace
echo ""
echo "[3/5] Checking ROS2 workspace..."
if [ -f "$HOME/nav2_ws/install/setup.bash" ]; then
    echo "✓ ROS2 workspace found"
    source "$HOME/nav2_ws/install/setup.bash"
else
    echo "✗ ROS2 workspace not built"
    echo "  Run: cd ~/nav2_ws && colcon build"
    exit 1
fi

# Check compiled packages
echo ""
echo "[4/5] Checking compiled packages..."
PACKAGES_OK=true

if [ -d "$HOME/nav2_ws/install/ai_decision_msgs" ]; then
    echo "✓ ai_decision_msgs"
else
    echo "✗ ai_decision_msgs not found"
    PACKAGES_OK=false
fi

if [ -d "$HOME/nav2_ws/install/ai_decision_core" ]; then
    echo "✓ ai_decision_core"
else
    echo "✗ ai_decision_core not found"
    PACKAGES_OK=false
fi

if [ -d "$HOME/nav2_ws/install/ai_decision_ros" ]; then
    echo "✓ ai_decision_ros"
    
    # Check if YOLO node is compiled
    if [ -f "$HOME/nav2_ws/install/ai_decision_ros/lib/ai_decision_ros/yolo_detection_node" ]; then
        echo "  ✓ yolo_detection_node executable found"
    else
        echo "  ✗ yolo_detection_node not found (ONNX Runtime may not be detected during build)"
        echo "    Rebuild with: colcon build --packages-select ai_decision_ros"
    fi
else
    echo "✗ ai_decision_ros not found"
    PACKAGES_OK=false
fi

if [ "$PACKAGES_OK" = false ]; then
    echo ""
    echo "Some packages are missing. Rebuild with:"
    echo "  cd ~/nav2_ws"
    echo "  colcon build --packages-select ai_decision_msgs ai_decision_core ai_decision_ros"
    exit 1
fi

# Check ROS2 topics (if simulation is running)
echo ""
echo "[5/5] Checking ROS2 system..."
if ros2 topic list &>/dev/null; then
    TOPICS=$(ros2 topic list)
    
    if echo "$TOPICS" | grep -q "/camera/color/image_raw"; then
        echo "✓ Camera RGB topic found"
    else
        echo "  Camera RGB topic not found (simulation may not be running)"
    fi
    
    if echo "$TOPICS" | grep -q "/ai_decision/yolo_detections"; then
        echo "✓ YOLO detection topic is active"
    else
        echo "  YOLO detection topic not active"
    fi
else
    echo "  ROS2 daemon not running"
fi

echo ""
echo "======================================"
echo "Verification Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Start simulation:"
echo "   ros2 launch my_nav2_slam_sim rtabmap_nav_sim_profiles.launch.py"
echo ""
echo "2. Start YOLO detection:"
echo "   ros2 launch ai_decision_ros yolo_detection.launch.py"
echo ""
echo "3. Check detection results:"
echo "   ros2 topic echo /ai_decision/yolo_detections"
echo ""
echo "4. Visualize in RViz:"
echo "   Add topic: /ai_decision/yolo_visualization"
echo "   Add topic: /ai_decision/coverage_grid"
echo ""
