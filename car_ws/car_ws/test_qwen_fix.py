#!/usr/bin/env python3
"""
测试修复后的qwen_vl_server是否能够接受没有Content-Type头的请求
"""
import requests
import base64
import json
import numpy as np
import cv2

def test_without_content_type():
    """测试不设置Content-Type头的情况"""
    print("=" * 60)
    print("测试1: 不设置Content-Type头发送请求")
    print("=" * 60)
    
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = [100, 100, 100]
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    depth_img = np.zeros((480, 640), dtype=np.float32)
    depth_img[:] = 1.5
    depth_bytes = depth_img.tobytes()
    depth_base64 = base64.b64encode(depth_bytes).decode('utf-8')
    
    payload = {
        "image": f"data:image/jpeg;base64,{img_base64}",
        "depth_image": f"data:application/octet-stream;base64,{depth_base64}",
        "depth_width": 640,
        "depth_height": 480,
        "text_prompt": "person"
    }
    
    url = "http://localhost:8001/detect"
    
    print(f"请求URL: {url}")
    print(f"请求体大小: {len(json.dumps(payload))} bytes")
    
    try:
        response = requests.post(url, data=json.dumps(payload))
        
        print(f"响应状态码: {response.status_code}")
        print(f"响应内容: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        
        if response.status_code == 200:
            print("\n✅ 测试成功: 服务器接受了没有Content-Type头的请求")
        else:
            print("\n❌ 测试失败: 服务器返回错误")
            
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")

def test_with_content_type():
    """测试设置正确的Content-Type头的情况"""
    print("\n" + "=" * 60)
    print("测试2: 设置正确的Content-Type头发送请求")
    print("=" * 60)
    
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = [100, 100, 100]
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    depth_img = np.zeros((480, 640), dtype=np.float32)
    depth_img[:] = 1.5
    depth_bytes = depth_img.tobytes()
    depth_base64 = base64.b64encode(depth_bytes).decode('utf-8')
    
    payload = {
        "image": f"data:image/jpeg;base64,{img_base64}",
        "depth_image": f"data:application/octet-stream;base64,{depth_base64}",
        "depth_width": 640,
        "depth_height": 480,
        "text_prompt": "person"
    }
    
    url = "http://localhost:8001/detect"
    headers = {"Content-Type": "application/json"}
    
    print(f"请求URL: {url}")
    print(f"请求头: {headers}")
    print(f"请求体大小: {len(json.dumps(payload))} bytes")
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        
        print(f"响应状态码: {response.status_code}")
        print(f"响应内容: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        
        if response.status_code == 200:
            print("\n✅ 测试成功: 服务器接受了正确的Content-Type头的请求")
        else:
            print("\n❌ 测试失败: 服务器返回错误")
            
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")

if __name__ == "__main__":
    print("开始测试qwen_vl_server的Content-Type兼容性修复")
    print("请确保qwen_vl_server已经在运行 (python3 qwen_vl_server.py)")
    print()
    
    test_without_content_type()
    test_with_content_type()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
