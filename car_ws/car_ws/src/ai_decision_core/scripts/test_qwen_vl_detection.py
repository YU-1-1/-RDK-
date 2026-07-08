#!/usr/bin/env python3
"""
Qwen VL Server Detection Test Script
测试 qwen_vl_server.py 的识别效果

功能：
1. 输入RGB图片和深度图
2. 调用检测服务器进行识别
3. 输出多种可视化结果：
   - mask图（物体分割掩码）
   - 深度图可视化
   - 深度mask图（物体区域的深度）
   - 带检测框和数值的结果图（距离、角度等）

使用方法：
python3 test_qwen_vl_detection.py --rgb <rgb_image> --depth <depth_image> --prompt "chair" [--output-dir ./output]

深度图格式支持：
- .npy: numpy数组文件
- .png/.jpg: 普通图像文件（16位或8位）
- .bin: 原始二进制数据（需指定 --depth-width 和 --depth-height）
"""

import requests
import base64
import numpy as np
import cv2
import os
import argparse
import json
from datetime import datetime


def load_rgb_image(path: str) -> np.ndarray:
    """加载RGB图片"""
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"无法加载RGB图片: {path}")
    return image


def load_depth_image(path: str, width: int = None, height: int = None, dtype: str = None) -> np.ndarray:
    """加载深度图，支持多种格式"""
    ext = os.path.splitext(path)[1].lower()
    
    if ext == '.npy':
        depth = np.load(path)
        print(f"[INFO] 从NPY加载深度图: shape={depth.shape}, dtype={depth.dtype}")
        
    elif ext == '.bin':
        if width is None or height is None:
            raise ValueError("BIN格式需要指定 --depth-width 和 --depth-height")
        if dtype is None:
            dtype = 'float32'
        
        np_dtype = np.float32 if dtype == 'float32' else np.uint16
        depth = np.fromfile(path, dtype=np_dtype).reshape(height, width)
        print(f"[INFO] 从BIN加载深度图: shape={depth.shape}, dtype={depth.dtype}")
        
    elif ext in ['.png', '.jpg', '.jpeg', '.tiff']:
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"无法加载深度图: {path}")
        
        if depth.dtype == np.uint8:
            depth = depth.astype(np.float32) / 255.0 * 10.0
            print(f"[INFO] 8位深度图转换为米: shape={depth.shape}")
        elif depth.dtype == np.uint16:
            depth = depth.astype(np.float32) / 1000.0
            print(f"[INFO] 16位深度图转换为米: shape={depth.shape}")
        else:
            print(f"[INFO] 加载深度图: shape={depth.shape}, dtype={depth.dtype}")
    else:
        raise ValueError(f"不支持的深度图格式: {ext}")
    
    return depth


def encode_image_base64(image: np.ndarray) -> str:
    """将图片编码为base64"""
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')


def encode_depth_base64(depth: np.ndarray) -> tuple:
    """将深度图编码为base64原始字节"""
    if depth.dtype == np.float64:
        depth = depth.astype(np.float32)
    
    depth_bytes = depth.tobytes()
    depth_base64 = base64.b64encode(depth_bytes).decode('utf-8')
    
    return depth_base64, depth.shape[1], depth.shape[0]


def call_detection_server(rgb_image: np.ndarray, depth_image: np.ndarray, 
                          text_prompt: str, server_url: str,
                          box_threshold: float = 0.3,
                          text_threshold: float = 0.25) -> dict:
    """调用检测服务器"""
    rgb_base64 = encode_image_base64(rgb_image)
    depth_base64, depth_w, depth_h = encode_depth_base64(depth_image)
    
    payload = {
        "image": rgb_base64,
        "text_prompt": text_prompt,
        "box_threshold": box_threshold,
        "text_threshold": text_threshold,
        "depth_image": depth_base64,
        "depth_width": depth_w,
        "depth_height": depth_h
    }
    
    print(f"[INFO] 发送检测请求: prompt='{text_prompt}', server={server_url}")
    
    try:
        response = requests.post(f"{server_url}/detect", json=payload, timeout=120)
        result = response.json()
        return result
    except Exception as e:
        raise RuntimeError(f"检测请求失败: {e}")


def visualize_mask(rgb_image: np.ndarray, detections: list) -> np.ndarray:
    """可视化物体mask"""
    h, w = rgb_image.shape[:2]
    mask_combined = np.zeros((h, w), dtype=np.uint8)
    
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 255), (255, 128, 0), (0, 255, 128)
    ]
    
    mask_colored = np.zeros_like(rgb_image)
    
    for i, det in enumerate(detections):
        bbox = det.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, bw, bh = [int(v) for v in bbox]
            x2 = x1 + bw
            y2 = y1 + bh
            
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            color = colors[i % len(colors)]
            mask_colored[y1:y2, x1:x2] = color
            mask_combined[y1:y2, x1:x2] = 255
    
    overlay = cv2.addWeighted(rgb_image, 0.6, mask_colored, 0.4, 0)
    
    for i, det in enumerate(detections):
        bbox = det.get('bbox', [])
        label = det.get('label', 'object')
        if len(bbox) == 4:
            x1, y1, bw, bh = [int(v) for v in bbox]
            x2 = x1 + bw
            y2 = y1 + bh
            
            color = colors[i % len(colors)]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(overlay, f"{i+1}: {label}", (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return overlay, mask_combined


def visualize_depth(depth_image: np.ndarray) -> np.ndarray:
    """可视化深度图"""
    if depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
        valid_mask = np.isfinite(depth_image) & (depth_image > 0.01) & (depth_image < 20.0)
    else:
        valid_mask = (depth_image > 100) & (depth_image < 20000)
        depth_image = depth_image.astype(np.float32) / 1000.0
    
    if np.any(valid_mask):
        valid_depths = depth_image[valid_mask]
        min_depth = np.min(valid_depths)
        max_depth = np.max(valid_depths)
        
        depth_normalized = np.zeros_like(depth_image, dtype=np.float32)
        depth_normalized[valid_mask] = (depth_image[valid_mask] - min_depth) / (max_depth - min_depth + 0.001)
        
        depth_colored = (depth_normalized * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_colored, cv2.COLORMAP_JET)
    else:
        depth_colored = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
    
    return depth_colored


def visualize_depth_mask(depth_image: np.ndarray, detections: list) -> np.ndarray:
    """可视化深度mask（仅物体区域的深度）"""
    h, w = depth_image.shape[:2]
    
    mask_combined = np.zeros((h, w), dtype=np.uint8)
    for det in detections:
        bbox = det.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, bw, bh = [int(v) for v in bbox]
            x2 = x1 + bw
            y2 = y1 + bh
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask_combined[y1:y2, x1:x2] = 255
    
    depth_masked = depth_image.copy()
    if depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
        depth_masked[mask_combined == 0] = 0
    else:
        depth_masked[mask_combined == 0] = 0
    
    if depth_masked.dtype == np.float32 or depth_masked.dtype == np.float64:
        valid_mask = np.isfinite(depth_masked) & (depth_masked > 0.01) & (depth_masked < 20.0)
    else:
        valid_mask = (depth_masked > 100) & (depth_masked < 20000)
        depth_masked = depth_masked.astype(np.float32) / 1000.0
    
    if np.any(valid_mask):
        valid_depths = depth_masked[valid_mask]
        min_depth = np.min(valid_depths)
        max_depth = np.max(valid_depths)
        
        depth_normalized = np.zeros_like(depth_masked, dtype=np.float32)
        depth_normalized[valid_mask] = (depth_masked[valid_mask] - min_depth) / (max_depth - min_depth + 0.001)
        
        depth_colored = (depth_normalized * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_colored, cv2.COLORMAP_JET)
        
        depth_colored[mask_combined == 0] = [0, 0, 0]
    else:
        depth_colored = np.zeros((h, w, 3), dtype=np.uint8)
    
    return depth_colored, mask_combined


def visualize_result_with_values(rgb_image: np.ndarray, detections: list) -> np.ndarray:
    """可视化带检测框和数值的结果图"""
    result = rgb_image.copy()
    h, w = result.shape[:2]
    
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255)
    ]
    
    for i, det in enumerate(detections):
        bbox = det.get('bbox', [])
        label = det.get('label', 'object')
        color = colors[i % len(colors)]
        
        if len(bbox) == 4:
            x1, y1, bw, bh = [int(v) for v in bbox]
            x2 = x1 + bw
            y2 = y1 + bh
            
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 3)
            
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(result, (center_x, center_y), 5, (0, 0, 255), -1)
            
            info_lines = [f"{i+1}: {label}"]
            
            distance_m = det.get('distance_m')
            angle_deg = det.get('angle_deg')
            forward_m = det.get('forward_m')
            left_m = det.get('left_m')
            
            if distance_m is not None:
                info_lines.append(f"Dist: {distance_m:.2f}m")
            if angle_deg is not None:
                info_lines.append(f"Angle: {angle_deg:.1f}deg")
            if forward_m is not None and left_m is not None:
                info_lines.append(f"Fwd: {forward_m:.2f}m, Left: {left_m:.2f}m")
            
            depth_stats = det.get('depth_stats', {})
            if depth_stats:
                min_d = depth_stats.get('min_depth_m')
                max_d = depth_stats.get('max_depth_m')
                median_d = depth_stats.get('median_depth_m')
                if min_d is not None:
                    info_lines.append(f"Depth: {min_d:.2f}-{max_d:.2f}m")
                if median_d is not None:
                    info_lines.append(f"Median: {median_d:.2f}m")
            
            for j, line in enumerate(info_lines):
                text_y = y1 - 10 - j * 20
                if text_y < 10:
                    text_y = y2 + 20 + j * 20
                cv2.putText(result, line, (x1, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    info_y = 30
    cv2.putText(result, f"Detections: {len(detections)}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    info_y += 25
    
    for i, det in enumerate(detections):
        label = det.get('label', 'object')
        distance_m = det.get('distance_m')
        angle_deg = det.get('angle_deg')
        
        if distance_m is not None and angle_deg is not None:
            info_text = f"#{i+1} {label}: {distance_m:.2f}m, {angle_deg:.1f}deg"
            cv2.putText(result, info_text, (10, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[i % len(colors)], 2)
            info_y += 20
    
    return result


def save_results(output_dir: str, rgb_image: np.ndarray, depth_image: np.ndarray,
                 detections: list, prefix: str = ""):
    """保存所有结果图片"""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if prefix:
        prefix = f"{prefix}_"
    
    mask_vis, mask_binary = visualize_mask(rgb_image, detections)
    mask_path = os.path.join(output_dir, f"{prefix}{timestamp}_mask.jpg")
    cv2.imwrite(mask_path, mask_vis)
    print(f"[INFO] 保存mask图: {mask_path}")
    
    mask_binary_path = os.path.join(output_dir, f"{prefix}{timestamp}_mask_binary.png")
    cv2.imwrite(mask_binary_path, mask_binary)
    print(f"[INFO] 保存二值mask: {mask_binary_path}")
    
    depth_vis = visualize_depth(depth_image)
    depth_path = os.path.join(output_dir, f"{prefix}{timestamp}_depth.jpg")
    cv2.imwrite(depth_path, depth_vis)
    print(f"[INFO] 保存深度图: {depth_path}")
    
    depth_mask_vis, depth_mask_binary = visualize_depth_mask(depth_image, detections)
    depth_mask_path = os.path.join(output_dir, f"{prefix}{timestamp}_depth_mask.jpg")
    cv2.imwrite(depth_mask_path, depth_mask_vis)
    print(f"[INFO] 保存深度mask图: {depth_mask_path}")
    
    result_vis = visualize_result_with_values(rgb_image, detections)
    result_path = os.path.join(output_dir, f"{prefix}{timestamp}_result.jpg")
    cv2.imwrite(result_path, result_vis)
    print(f"[INFO] 保存结果图: {result_path}")
    
    combined = np.zeros((rgb_image.shape[0] * 2, rgb_image.shape[1] * 2, 3), dtype=np.uint8)
    h, w = rgb_image.shape[:2]
    
    mask_resized = cv2.resize(mask_vis, (w, h))
    depth_resized = cv2.resize(depth_vis, (w, h))
    depth_mask_resized = cv2.resize(depth_mask_vis, (w, h))
    result_resized = cv2.resize(result_vis, (w, h))
    
    combined[0:h, 0:w] = mask_resized
    combined[0:h, w:2*w] = depth_resized
    combined[h:2*h, 0:w] = depth_mask_resized
    combined[h:2*h, w:2*w] = result_resized
    
    combined_path = os.path.join(output_dir, f"{prefix}{timestamp}_combined.jpg")
    cv2.imwrite(combined_path, combined)
    print(f"[INFO] 保存组合图: {combined_path}")
    
    json_path = os.path.join(output_dir, f"{prefix}{timestamp}_detections.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(detections, f, indent=2, ensure_ascii=False)
    print(f"[INFO] 保存检测数据: {json_path}")
    
    return {
        'mask': mask_path,
        'mask_binary': mask_binary_path,
        'depth': depth_path,
        'depth_mask': depth_mask_path,
        'result': result_path,
        'combined': combined_path,
        'json': json_path
    }


def print_detection_results(detections: list):
    """打印检测结果"""
    print("\n" + "=" * 60)
    print(f"检测到 {len(detections)} 个物体")
    print("=" * 60)
    
    for i, det in enumerate(detections):
        print(f"\n--- 物体 {i+1} ---")
        print(f"  标签: {det.get('label', 'unknown')}")
        print(f"  置信度: {det.get('confidence', 0):.2%}")
        print(f"  边界框: {det.get('bbox', [])}")
        
        depth_stats = det.get('depth_stats', {})
        if depth_stats:
            print(f"  深度统计:")
            print(f"    最小深度: {depth_stats.get('min_depth_m', 0):.3f} m")
            print(f"    最大深度: {depth_stats.get('max_depth_m', 0):.3f} m")
            print(f"    中位深度: {depth_stats.get('median_depth_m', 0):.3f} m")
            print(f"    平均深度: {depth_stats.get('mean_depth_m', 0):.3f} m")
            print(f"    有效像素: {depth_stats.get('valid_pixels', 0)}")
            print(f"    深度单位: {depth_stats.get('depth_unit_detected', 'unknown')}")
        
        if det.get('distance_m') is not None:
            print(f"  距离: {det['distance_m']:.3f} m")
        if det.get('angle_deg') is not None:
            print(f"  角度: {det['angle_deg']:.2f} deg")
        if det.get('forward_m') is not None:
            print(f"  前向距离: {det['forward_m']:.3f} m")
        if det.get('left_m') is not None:
            print(f"  左向距离: {det['left_m']:.3f} m")
        
        robot_frame = det.get('robot_frame', {})
        if robot_frame:
            print(f"  机器人坐标系:")
            print(f"    x: {robot_frame.get('x', 0):.3f} m")
            print(f"    y: {robot_frame.get('y', 0):.3f} m")
            print(f"    z: {robot_frame.get('z', 0):.3f} m")


def main():
    parser = argparse.ArgumentParser(description="Qwen VL检测测试脚本")
    parser.add_argument("--rgb", type=str, required=True, help="RGB图片路径")
    parser.add_argument("--depth", type=str, required=True, help="深度图路径")
    parser.add_argument("--prompt", type=str, default="chair", help="检测提示词")
    parser.add_argument("--output-dir", type=str, default="./detection_output", help="输出目录")
    parser.add_argument("--depth-width", type=int, default=None, help="深度图宽度（BIN格式需要）")
    parser.add_argument("--depth-height", type=int, default=None, help="深度图高度（BIN格式需要）")
    parser.add_argument("--depth-dtype", type=str, default="float32", choices=["float32", "uint16"],
                       help="深度图数据类型（BIN格式需要）")
    parser.add_argument("--box-threshold", type=float, default=0.3, help="边界框阈值")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="文本阈值")
    parser.add_argument("--server", type=str, default="http://localhost:8001", help="检测服务器地址")
    parser.add_argument("--show", action="store_true", help="显示结果窗口")
    
    args = parser.parse_args()
    
    server_url = args.server
    
    print("=" * 60)
    print("Qwen VL Detection Test")
    print("=" * 60)
    print(f"RGB图片: {args.rgb}")
    print(f"深度图: {args.depth}")
    print(f"检测提示: {args.prompt}")
    print(f"输出目录: {args.output_dir}")
    print(f"服务器: {server_url}")
    print("=" * 60)
    
    try:
        response = requests.get(f"{server_url}/health", timeout=5)
        if response.status_code != 200:
            print(f"[ERROR] 服务器不可用: {server_url}")
            return
        print(f"[INFO] 服务器状态: {response.json()}")
    except Exception as e:
        print(f"[ERROR] 无法连接服务器: {e}")
        return
    
    print("\n[INFO] 加载图片...")
    rgb_image = load_rgb_image(args.rgb)
    depth_image = load_depth_image(args.depth, args.depth_width, args.depth_height, args.depth_dtype)
    
    print(f"[INFO] RGB尺寸: {rgb_image.shape}")
    print(f"[INFO] 深度图尺寸: {depth_image.shape}, dtype: {depth_image.dtype}")
    
    if depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
        valid_mask = np.isfinite(depth_image) & (depth_image > 0.01) & (depth_image < 20.0)
    else:
        valid_mask = (depth_image > 100) & (depth_image < 20000)
    
    if np.any(valid_mask):
        valid_depths = depth_image[valid_mask]
        if depth_image.dtype != np.float32 and depth_image.dtype != np.float64:
            valid_depths = valid_depths.astype(np.float32) / 1000.0
        print(f"[INFO] 深度范围: {np.min(valid_depths):.2f} - {np.max(valid_depths):.2f} m")
    
    print("\n[INFO] 调用检测服务器...")
    result = call_detection_server(rgb_image, depth_image, args.prompt, 
                                   server_url, args.box_threshold, args.text_threshold)
    
    if not result.get('success'):
        print(f"[ERROR] 检测失败: {result.get('error')}")
        return
    
    detections = result.get('detections', [])
    print_detection_results(detections)
    
    print("\n[INFO] 保存结果...")
    saved_files = save_results(args.output_dir, rgb_image, depth_image, detections)
    
    print("\n" + "=" * 60)
    print("输出文件:")
    for name, path in saved_files.items():
        print(f"  {name}: {path}")
    print("=" * 60)
    
    if args.show:
        print("\n[INFO] 显示结果窗口...")
        
        mask_vis, _ = visualize_mask(rgb_image, detections)
        depth_vis = visualize_depth(depth_image)
        depth_mask_vis, _ = visualize_depth_mask(depth_image, detections)
        result_vis = visualize_result_with_values(rgb_image, detections)
        
        cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Depth", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Depth Mask", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
        
        cv2.imshow("Mask", mask_vis)
        cv2.imshow("Depth", depth_vis)
        cv2.imshow("Depth Mask", depth_mask_vis)
        cv2.imshow("Result", result_vis)
        
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
