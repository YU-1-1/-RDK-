#!/bin/bash
# Install Grounding DINO + SAM for semantic detection

set -e

echo "======================================"
echo "Installing Grounding DINO + SAM"
echo "======================================"

# Detect OS
if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$ID
else
    echo "Cannot detect OS"
    exit 1
fi

MODELS_DIR="/home/mox22/nav2_ws/src/ai_decision_core/scripts/models"
mkdir -p "$MODELS_DIR"

echo ""
echo "======================================"
echo "Installing Python dependencies"
echo "======================================"

pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu 2>/dev/null || \
pip3 install torch torchvision

pip3 install opencv-python transformers==4.40.0 accelerate pillow requests flask

echo ""
echo "======================================"
echo "Downloading Grounding DINO (Tiny)"
echo "======================================"

GROUNDING_CONFIG="$MODELS_DIR/GroundingDINO_SwinT_OGC.py"
GROUNDING_WEIGHTS="$MODELS_DIR/groundingdino_swint_ogc.pth"

if [ -f "$GROUNDING_WEIGHTS" ]; then
    echo "✓ Grounding DINO weights already exist: $GROUNDING_WEIGHTS"
else
    echo "Downloading Grounding DINO SwinT OGC (smallest model)..."
    wget -O "$GROUNDING_WEIGHTS" https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
    echo "✓ Grounding DINO weights downloaded"
fi

# Download config file
if [ ! -f "$GROUNDING_CONFIG" ]; then
    echo "Downloading Grounding DINO config..."
    wget -O "$GROUNDING_CONFIG" https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py
    echo "✓ Grounding DINO config downloaded"
fi

echo ""
echo "======================================"
echo "Downloading SAM (ViT-B - smallest)"
echo "======================================"

SAM_CHECKPOINT="$MODELS_DIR/sam_vit_b_01ec64.pth"

if [ -f "$SAM_CHECKPOINT" ]; then
    echo "✓ SAM checkpoint already exists: $SAM_CHECKPOINT"
else
    echo "Downloading SAM ViT-B (smallest model, ~375MB)..."
    wget -O "$SAM_CHECKPOINT" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
    echo "✓ SAM checkpoint downloaded"
fi

echo ""
echo "======================================"
echo "Installing Grounding DINO package"
echo "======================================"

if ! python3 -c "import groundingdino" 2>/dev/null; then
    echo "Installing groundingdino from source..."
    cd /home/mox22/nav2_ws/src/毕设v1.0
    pip3 install -e GroundingDINO-main

    echo "✓ Grounding DINO installed"
else
    echo "✓ Grounding DINO already installed"
fi

echo ""
echo "======================================"
echo "Installing Segment Anything"
echo "======================================"

if ! python3 -c "import segment_anything" 2>/dev/null; then
    echo "Installing segment-anything..."
    pip3 install -e /home/mox22/nav2_ws/src/毕设v1.0/segment-anything-main
    echo "✓ Segment Anything installed"
else
    echo "✓ Segment Anything already installed"
fi

echo ""
echo "======================================"
echo "Installation Complete!"
echo "======================================"
echo ""
echo "Installed components:"
echo "  - Grounding DINO: $GROUNDING_WEIGHTS"
echo "  - SAM: $SAM_CHECKPOINT"
echo ""
echo "To start the detection service:"
echo "  ros2 run ai_decision_core grounding_sam_server.py"
echo ""
