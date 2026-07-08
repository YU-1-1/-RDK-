#!/usr/bin/env python3
"""
RealSense设备检测脚本
检测所有连接的RealSense设备并显示其序列号
"""

import pyrealsense2 as rs

print("=" * 60)
print("RealSense设备检测")
print("=" * 60)

ctx = rs.context()
devices = ctx.query_devices()

if len(devices) == 0:
    print("\n未检测到任何RealSense设备")
    print("\n可能的原因:")
    print("  1. 设备未正确连接")
    print("  2. USB权限问题")
    print("  3. 设备驱动问题")
    print("\n建议操作:")
    print("  1. 检查USB连接")
    print("  2. 运行: lsusb | grep Intel")
    print("  3. 重新插拔设备")
else:
    print(f"\n检测到 {len(devices)} 个RealSense设备:\n")
    
    for i, dev in enumerate(devices):
        print(f"设备 {i+1}:")
        print(f"  名称: {dev.get_info(rs.camera_info.name)}")
        print(f"  序列号: {dev.get_info(rs.camera_info.serial_number)}")
        print(f"  固件版本: {dev.get_info(rs.camera_info.firmware_version)}")
        print(f"  USB类型: {dev.get_info(rs.camera_info.usb_type_descriptor)}")
        print(f"  产品ID: {dev.get_info(rs.camera_info.product_id)}")
        print()

print("=" * 60)
