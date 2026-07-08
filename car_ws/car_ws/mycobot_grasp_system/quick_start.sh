#!/bin/bash

echo "=========================================="
echo "mycobot_grasp_system 快速启动"
echo "=========================================="
echo ""

cd /home/fjj/car_ws/mycobot_grasp_system

echo "检测RealSense设备..."
python3 detect_realsense_devices.py

echo ""
echo "=========================================="
echo "选择操作:"
echo "=========================================="
echo "1. 运行完整环境测试"
echo "2. 运行抓取程序（默认配置）"
echo "3. 运行抓取程序（自定义参数）"
echo "4. 检测RealSense设备"
echo "5. 退出"
echo ""
read -p "请选择 (1-5): " choice

case $choice in
    1)
        echo ""
        echo "运行完整环境测试..."
        python3 test_full_environment.py
        ;;
    2)
        echo ""
        echo "运行抓取程序（默认配置）..."
        echo "目标颜色: black"
        echo "色块尺寸: 40mm"
        echo "相机序列号: 152222070872"
        echo ""
        python3 color_block_follower_d435_eye_in_hand.py
        ;;
    3)
        echo ""
        read -p "目标颜色 (black/red/blue/green/yellow): " color
        read -p "色块尺寸 (mm): " size
        read -p "相机序列号 (默认152222070872): " serial
        read -p "机械臂串口 (默认/dev/ttyACM2): " port
        
        color=${color:-black}
        size=${size:-40.0}
        serial=${serial:-152222070872}
        port=${port:-/dev/ttyACM2}
        
        echo ""
        echo "运行抓取程序..."
        echo "  颜色: $color"
        echo "  尺寸: $size mm"
        echo "  序列号: $serial"
        echo "  串口: $port"
        echo ""
        python3 color_block_follower_d435_eye_in_hand.py \
            --color $color \
            --size $size \
            --serial $serial \
            --port $port
        ;;
    4)
        echo ""
        echo "检测RealSense设备..."
        python3 detect_realsense_devices.py
        ;;
    5)
        echo "退出"
        exit 0
        ;;
    *)
        echo "无效选择"
        exit 1
        ;;
esac
