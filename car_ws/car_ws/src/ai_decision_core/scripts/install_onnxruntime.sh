#!/bin/bash
# Install ONNX Runtime for CPU inference

set -e

echo "======================================"
echo "Installing ONNX Runtime (CPU version)"
echo "======================================"

# Detect OS
if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$ID
else
    echo "Cannot detect OS"
    exit 1
fi

# Install ONNX Runtime based on OS
if [ "$OS" = "ubuntu" ]; then
    echo "Detected Ubuntu"
    
    # Install dependencies
    sudo apt-get update
    sudo apt-get install -y wget
    
    # Download and install ONNX Runtime
    ONNXRUNTIME_VERSION="1.16.3"
    ARCH=$(uname -m)
    
    if [ "$ARCH" = "x86_64" ]; then
        PACKAGE_NAME="onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}"
    elif [ "$ARCH" = "aarch64" ]; then
        PACKAGE_NAME="onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}"
    else
        echo "Unsupported architecture: $ARCH"
        exit 1
    fi
    
    echo "Downloading ${PACKAGE_NAME}..."
    cd /tmp
    wget -q https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${PACKAGE_NAME}.tgz
    
    echo "Extracting..."
    tar -xzf ${PACKAGE_NAME}.tgz
    
    echo "Installing..."
    sudo cp -r ${PACKAGE_NAME}/include/* /usr/local/include/
    sudo cp -r ${PACKAGE_NAME}/lib/* /usr/local/lib/
    sudo ldconfig
    
    # Cleanup
    rm -rf ${PACKAGE_NAME} ${PACKAGE_NAME}.tgz
    
    echo "✓ ONNX Runtime installed successfully"
    
else
    echo "Unsupported OS: $OS"
    echo "Please install ONNX Runtime manually from:"
    echo "https://github.com/microsoft/onnxruntime/releases"
    exit 1
fi

echo ""
echo "======================================"
echo "Downloading YOLOv8 ONNX model"
echo "======================================"

# Get script directory

MODEL_DIR="/home/mox22/nav2_ws/src/ai_decision_core/scripts/models"



# Download YOLOv8n model
MODEL_FILE="${MODEL_DIR}/yolov8n.onnx"
if [ -f "$MODEL_FILE" ]; then
    echo "✓ Model already exists: $MODEL_FILE"
else
    echo "Downloading YOLOv8n (nano) model..."
    wget -O "$MODEL_FILE" https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.onnx
    echo "✓ Model downloaded: $MODEL_FILE"
    echo "  Size: $(du -h "$MODEL_FILE" | cut -f1)"
fi

echo ""
echo "======================================"
echo "Installation Complete!"
echo "======================================"
echo ""
echo "Installed components:"
echo "  - ONNX Runtime: $(ls /usr/local/lib/libonnxruntime* 2>/dev/null | head -1)"
echo "  - YOLO Model: $MODEL_FILE"
echo ""
echo "To use in your code:"
echo "  YoloInferenceEngine engine({\"$MODEL_FILE\", 640, 640, 0.5f, 0.45f, 80, false});"
echo ""
