#!/usr/bin/env python3
"""
VLM图像裁剪检测程序
功能：
1. 加载任意尺寸的图片
2. 通过鼠标拖拽进行裁剪
3. 使用VLM检测指定物体
4. 在裁剪后的区域内标注检测结果
5. 支持深度图，输出三维坐标用于机械臂抓取

================================================================================
使用说明：
================================================================================

1. 运行程序: python3 vlm_image_cropper.py --image <图片路径> --depth <深度图路径>
2. 输入要检测的物体名称（英文）
3. 在图片上用鼠标拖拽选择裁剪区域
4. 按 'd' 键进行检测
5. 按 'r' 键重置裁剪区域
6. 按 's' 键保存结果图片
7. 按 'q' 键退出

================================================================================
三维坐标说明：
================================================================================

输出坐标为相机坐标系下的三维坐标：
- X: 相机右侧方向（正值向右，负值向左）
- Y: 相机下方方向（正值向下，负值向上）
- Z: 相机前方方向（正值向前，即深度）

机械臂抓取时，通常需要将相机坐标系转换到机械臂基座坐标系。

================================================================================
"""

import cv2
import numpy as np
import argparse
import sys
import os
import base64
import io
import re
import math
from PIL import Image

os.environ['QT_QPA_PLATFORM'] = 'xcb'


def load_meta_file(meta_path: str) -> dict:
    """加载 meta.txt 文件，获取相机和深度信息"""
    meta = {}
    if not os.path.exists(meta_path):
        return meta
    
    with open(meta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=')
                try:
                    meta[key] = float(value)
                except ValueError:
                    meta[key] = value
    return meta


def calculate_3d_position(pixel_x: float, pixel_y: float, depth_m: float,
                          image_width: int, image_height: int,
                          fx: float = None, fy: float = None,
                          cx: float = None, cy: float = None) -> dict:
    """
    从像素坐标和深度值计算三维坐标
    
    Args:
        pixel_x: 像素 x 坐标
        pixel_y: 像素 y 坐标
        depth_m: 深度值（米）
        image_width: 图像宽度
        image_height: 图像高度
        fx, fy: 相机焦距（可选，默认使用估算值）
        cx, cy: 相机光心（可选，默认使用图像中心）
    
    Returns:
        dict: 包含三维坐标和相关信息
    """
    if depth_m <= 0:
        return None
    
    if cx is None:
        cx = image_width / 2.0
    if cy is None:
        cy = image_height / 2.0
    
    if fx is None:
        fx = image_width * 0.97
    if fy is None:
        fy = image_height * 1.73
    
    camera_x = (pixel_x - cx) * depth_m / fx
    camera_y = (pixel_y - cy) * depth_m / fy
    camera_z = depth_m
    
    distance = math.sqrt(camera_x**2 + camera_y**2 + camera_z**2)
    
    angle_h = math.atan2(camera_x, camera_z) * 180.0 / math.pi
    angle_v = math.atan2(camera_y, camera_z) * 180.0 / math.pi
    
    return {
        'x': camera_x,
        'y': camera_y,
        'z': camera_z,
        'distance': distance,
        'angle_h': angle_h,
        'angle_v': angle_v,
        'pixel_x': pixel_x,
        'pixel_y': pixel_y,
        'depth': depth_m
    }


class VLMDetector:
    def __init__(self, target_object: str):
        self.target_object = target_object
        
        from openai import OpenAI
        self.client = OpenAI(
            api_key='sk-46278726b1ec4c56bab7deaa0ce716a6',
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        print("[INFO] Qwen VL client initialized")
        
        self.detection_history = []
        self.history_size = 3
        self.detection_threshold = 2

    def detect(self, image: np.ndarray, draw: bool = True) -> list:
        detected_objects = []
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        buffered = io.BytesIO()
        pil_image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        h, w = image.shape[:2]
        
        prompt = f"""Detect objects matching: {self.target_object}

Rules:
- Bounding box MUST tightly fit the object edges, no background included
- Normalized coordinates 0-1000
- Each object labeled once only
- Skip occluded/tiny/blurry objects

Output format (one per line):
label: [x1,y1,x2,y2], angle: N

angle = long axis angle relative to horizontal, 0-180 degrees. 0=horizontal, 90=vertical. For round/square objects use 0.

If nothing found, reply "未检测到"."""

        try:
            response = self.client.chat.completions.create(
                model="qwen3.6-plus",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}"
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                max_tokens=1024,
            )
            
            response_text = response.choices[0].message.content
            print(f"[INFO] VLM response: {response_text}")
            
            parsed_detections = self._parse_bounding_boxes(response_text, w, h)
            
            if not parsed_detections:
                print("[WARNING] No bounding boxes parsed from response")
                self.detection_history.append(False)
                if len(self.detection_history) > self.history_size:
                    self.detection_history.pop(0)
                return []
            
            self.detection_history.append(True)
            if len(self.detection_history) > self.history_size:
                self.detection_history.pop(0)
            
            for detection in parsed_detections:
                x1, y1, box_width, box_height = detection['bbox']
                center_x = x1 + box_width / 2
                center_y = y1 + box_height / 2
                
                detected_objects.append({
                    'center': np.array([center_x, center_y]),
                    'bbox': [x1, y1, x1 + box_width, y1 + box_height],
                    'area': box_width * box_height,
                    'label': detection['label'],
                    'angle': detection['angle'],
                })
            
            return detected_objects
            
        except Exception as e:
            print(f"[ERROR] VLM detection failed: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _parse_bounding_boxes(self, response_text: str, image_width: int, image_height: int) -> list:
        detections = []
        
        box_pattern = r'\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]'
        angle_pattern = r'angle[:\s]*(\d+(?:\.\d+)?)'
        
        lines = response_text.strip().split('\n')
        
        for line in lines:
            matches = re.findall(box_pattern, line)
            
            if matches:
                label_match = re.search(r'^([^:：\[]+)', line)
                label = label_match.group(1).strip() if label_match else self.target_object
                
                if label.startswith('"') or label.startswith("'"):
                    label = label[1:]
                if label.endswith('"') or label.endswith("'"):
                    label = label[:-1]
                
                angle_match = re.search(angle_pattern, line, re.IGNORECASE)
                angle = float(angle_match.group(1)) if angle_match else 0.0
                
                print(f"[INFO] 解析到角度: {angle}°")
                
                for match in matches:
                    coords = [float(x) for x in match]
                    
                    print(f"[INFO] 原始坐标: {coords}, 图像尺寸: {image_width}x{image_height}")
                    
                    if all(0 <= c <= 1000 for c in coords):
                        print("[INFO] 检测到0-1000范围坐标，转换中...")
                        x1 = int(coords[0] / 1000 * image_width)
                        y1 = int(coords[1] / 1000 * image_height)
                        x2 = int(coords[2] / 1000 * image_width)
                        y2 = int(coords[3] / 1000 * image_height)
                    elif all(0 <= c <= 1 for c in coords):
                        print("[INFO] 检测到0-1范围坐标，转换中...")
                        x1 = int(coords[0] * image_width)
                        y1 = int(coords[1] * image_height)
                        x2 = int(coords[2] * image_width)
                        y2 = int(coords[3] * image_height)
                    else:
                        print("[INFO] 检测到原始像素坐标，直接使用")
                        x1 = int(coords[0])
                        y1 = int(coords[1])
                        x2 = int(coords[2])
                        y2 = int(coords[3])
                    
                    print(f"[INFO] 转换后像素坐标: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                    
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(image_width - 1, x2)
                    y2 = min(image_height - 1, y2)
                    
                    box_width = x2 - x1
                    box_height = y2 - y1
                    
                    if box_width <= 0 or box_height <= 0:
                        print(f"[WARNING] 边界框尺寸无效: {box_width}x{box_height}")
                        continue
                    
                    if box_width * box_height < image_width * image_height * 0.0001:
                        print(f"[WARNING] 边界框太小: {box_width}x{box_height}")
                        continue
                    
                    print(f"[INFO] 最终边界框: [{x1}, {y1}, {box_width}, {box_height}], 角度: {angle}°")
                    
                    detections.append({
                        "label": label,
                        "bbox": [x1, y1, box_width, box_height],
                        "angle": angle,
                    })
        
        return detections


class ImageCropperDetector:
    def __init__(self, image_path: str, target_object: str, font_scale: float = 0.5,
                 depth_path: str = None, fx: float = None, fy: float = None,
                 cx: float = None, cy: float = None):
        self.image_path = image_path
        self.target_object = target_object
        
        self.font_scale = font_scale
        self.font_thickness = max(1.5, int(font_scale * 4))
        
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            raise ValueError(f"无法加载图片: {image_path}")
        
        self.h, self.w = self.original_image.shape[:2]
        
        print(f"[INFO] 图片加载成功: {image_path}")
        print(f"[INFO] 图片尺寸: {self.w} x {self.h}")
        print(f"[INFO] 字体比例: {self.font_scale}, 线条粗细: {self.font_thickness}")
        
        self.depth_image = None
        self.depth_scale = 1.0
        self.depth_unit = 'meters'
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        
        if depth_path:
            self._load_depth(depth_path)
        else:
            self._auto_find_depth()
        
        if self.depth_image is not None:
            print(f"[INFO] 深度图加载成功，尺寸: {self.depth_image.shape}")
            print(f"[INFO] 深度单位: {self.depth_unit}, 深度比例: {self.depth_scale}")
        
        if self.fx is None:
            self.fx = self.w * 0.97
        if self.fy is None:
            self.fy = self.h * 1.73
        if self.cx is None:
            self.cx = self.w / 2.0
        if self.cy is None:
            self.cy = self.h / 2.0
        
        print(f"[INFO] 相机内参: fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}")
        
        self.detector = VLMDetector(target_object)
        
        self.cropping = False
        self.crop_start = None
        self.crop_end = None
        self.crop_rect = None
        
        self.cropped_image = None
        self.cropped_depth = None
        self.detected_objects = []
        
        self.display_scale = 1.0
        self.window_name = f"VLM Cropper - {target_object}"
    
    def _load_depth(self, depth_path: str):
        """加载深度图文件"""
        if not os.path.exists(depth_path):
            print(f"[WARNING] 深度图不存在: {depth_path}")
            return
        
        try:
            self.depth_image = np.load(depth_path)
            print(f"[INFO] 深度图加载成功: {depth_path}")
            
            meta_path = depth_path.replace('_depth.npy', '_meta.txt')
            meta = load_meta_file(meta_path)
            
            if 'depth_scale' in meta:
                self.depth_scale = meta['depth_scale']
            if 'depth_unit' in meta:
                self.depth_unit = meta['depth_unit']
            
            if self.depth_unit == 'meters':
                self.depth_scale = 1.0
            elif self.depth_unit == 'millimeters':
                self.depth_scale = 0.001
            
            print(f"[INFO] 深度单位: {self.depth_unit}, 最终转换比例: {self.depth_scale}")
            
        except Exception as e:
            print(f"[ERROR] 加载深度图失败: {e}")
            self.depth_image = None
    
    def _auto_find_depth(self):
        """自动查找深度图文件"""
        base_path = self.image_path
        
        depth_path = base_path.replace('_rgb.jpg', '_depth.npy')
        depth_path = depth_path.replace('_rgb.png', '_depth.npy')
        depth_path = depth_path.replace('.jpg', '_depth.npy')
        depth_path = depth_path.replace('.png', '_depth.npy')
        
        if os.path.exists(depth_path):
            self._load_depth(depth_path)
        else:
            print(f"[INFO] 未找到自动匹配的深度图，尝试路径: {depth_path}")
    
    def _get_depth_at_pixel(self, x: int, y: int, radius: int = 5) -> float:
        """获取像素位置的深度值，使用周围区域的平均值"""
        if self.depth_image is None:
            return 0.0
        
        x1 = max(0, x - radius)
        y1 = max(0, y - radius)
        x2 = min(self.depth_image.shape[1], x + radius + 1)
        y2 = min(self.depth_image.shape[0], y + radius + 1)
        
        depth_region = self.depth_image[y1:y2, x1:x2]
        
        valid_depths = depth_region[depth_region > 0]
        
        if len(valid_depths) == 0:
            return 0.0
        
        depth_value = np.median(valid_depths)
        
        if self.depth_scale != 1.0:
            depth_value = depth_value * self.depth_scale
        
        return float(depth_value)
    
    def _calculate_display_scale(self, image: np.ndarray, max_width: int = 1280, max_height: int = 720) -> float:
        h, w = image.shape[:2]
        scale_w = max_width / w if w > max_width else 1.0
        scale_h = max_height / h if h > max_height else 1.0
        return min(scale_w, scale_h)
    
    def _mouse_callback(self, event, x, y, flags, param):
        orig_x = int(x / self.display_scale)
        orig_y = int(y / self.display_scale)
        
        if event == cv2.EVENT_LBUTTONDOWN:
            self.cropping = True
            self.crop_start = (orig_x, orig_y)
            self.crop_end = (orig_x, orig_y)
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.cropping:
                self.crop_end = (orig_x, orig_y)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.cropping = False
            self.crop_end = (orig_x, orig_y)
            
            if self.crop_start and self.crop_end:
                x1 = min(self.crop_start[0], self.crop_end[0])
                y1 = min(self.crop_start[1], self.crop_end[1])
                x2 = max(self.crop_start[0], self.crop_end[0])
                y2 = max(self.crop_start[1], self.crop_end[1])
                
                if x2 - x1 > 10 and y2 - y1 > 10:
                    self.crop_rect = (x1, y1, x2, y2)
                    self.cropped_image = self.original_image[y1:y2, x1:x2].copy()
                    if self.depth_image is not None:
                        self.cropped_depth = self.depth_image[y1:y2, x1:x2].copy()
                    print(f"[INFO] 裁剪区域: ({x1}, {y1}) -> ({x2}, {y2})")
                    print(f"[INFO] 裁剪后尺寸: {x2-x1} x {y2-y1}")
    
    def _draw_overlay(self, image: np.ndarray, show_crop: bool = True) -> np.ndarray:
        display = image.copy()
        fs = self.font_scale
        ft = self.font_thickness
        
        if show_crop and self.crop_start and self.crop_end:
            x1 = min(self.crop_start[0], self.crop_end[0])
            y1 = min(self.crop_start[1], self.crop_end[1])
            x2 = max(self.crop_start[0], self.crop_end[0])
            y2 = max(self.crop_start[1], self.crop_end[1])
            
            cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 0), ft)
            
            if self.cropping:
                cv2.putText(display, f"Crop: {x2-x1}x{y2-y1}", (x1, y1 - int(10*fs)),
                           cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), ft)
        
        if self.crop_rect:
            x1, y1, x2, y2 = self.crop_rect
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), ft + 1)
            cv2.putText(display, "Selected Region", (x1, y1 - int(10*fs)),
                       cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), ft)
        
        return display
    
    def _draw_detection_results(self, image: np.ndarray, objects: list, 
                                 offset_x: int = 0, offset_y: int = 0) -> np.ndarray:
        display = image.copy()
        h, w = display.shape[:2]
        fs = self.font_scale
        ft = self.font_thickness
        
        if not objects:
            cv2.putText(display, f"NO {self.target_object} DETECTED",
                       (10, int(30*fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), ft)
            return display
        
        for i, obj in enumerate(objects):
            bbox = obj['bbox']
            x1, y1, x2, y2 = [int(v) for v in bbox]
            center_x = int(obj['center'][0])
            center_y = int(obj['center'][1])
            angle = obj.get('angle', 0.0)
            label = obj.get('label', self.target_object)
            
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), ft)
            
            cv2.circle(display, (center_x, center_y), max(3, int(5*fs)), (0, 0, 255), -1)
            
            cv2.putText(display, label, (x1, y1 - int(10*fs)),
                       cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), ft)
            
            arrow_len = int(40 * fs)
            angle_rad = np.radians(angle)
            arrow_x = int(center_x + arrow_len * np.cos(angle_rad))
            arrow_y = int(center_y + arrow_len * np.sin(angle_rad))
            cv2.arrowedLine(display, (center_x, center_y), (arrow_x, arrow_y), (255, 0, 0), ft, tipLength=0.3)
            
            perp_rad = angle_rad + np.pi / 2
            perp_x = int(center_x + arrow_len * np.cos(perp_rad))
            perp_y = int(center_y + arrow_len * np.sin(perp_rad))
            cv2.arrowedLine(display, (center_x, center_y), (perp_x, perp_y), (0, 255, 255), ft, tipLength=0.3)
            
            info_texts = [
                f"TARGET: {self.target_object}",
                f"Object {i+1}: {label}",
                f"Pixel: ({center_x}, {center_y})",
                f"Angle: {angle:.1f} deg",
            ]
            
            if 'position_3d' in obj and obj['position_3d'] is not None:
                pos = obj['position_3d']
                info_texts.extend([
                    f"X: {pos['x']*1000:.1f} mm",
                    f"Y: {pos['y']*1000:.1f} mm",
                    f"Z: {pos['z']*1000:.1f} mm (depth)",
                    f"Dist: {pos['distance']*1000:.1f} mm",
                ])
            else:
                info_texts.append("3D: No depth data")
            
            text_y_start = int(30 * fs) + i * int(200 * fs)
            line_height = int(28 * fs)
            for j, text in enumerate(info_texts):
                if j == 0:
                    color = (0, 255, 0)
                elif "X:" in text or "Y:" in text or "Z:" in text or "Dist:" in text:
                    color = (255, 200, 0)
                else:
                    color = (255, 255, 0)
                cv2.putText(display, text, (10, text_y_start + j * line_height),
                           cv2.FONT_HERSHEY_SIMPLEX, fs, color, ft)
        
        return display
    
    def _calculate_3d_for_objects(self, objects: list, offset_x: int = 0, offset_y: int = 0):
        """为检测到的物体计算三维坐标"""
        for obj in objects:
            center_x = obj['center'][0] + offset_x
            center_y = obj['center'][1] + offset_y
            
            depth = self._get_depth_at_pixel(int(center_x), int(center_y))
            
            if depth > 0:
                position_3d = calculate_3d_position(
                    center_x, center_y, depth,
                    self.w, self.h,
                    self.fx, self.fy, self.cx, self.cy
                )
                obj['position_3d'] = position_3d
                obj['depth'] = depth
                
                print(f"[INFO] 3D坐标计算成功:")
                print(f"       像素坐标: ({center_x:.1f}, {center_y:.1f})")
                print(f"       深度: {depth*1000:.1f} mm")
                print(f"       三维坐标: X={position_3d['x']*1000:.1f}, Y={position_3d['y']*1000:.1f}, Z={position_3d['z']*1000:.1f} mm")
                print(f"       距离: {position_3d['distance']*1000:.1f} mm")
            else:
                obj['position_3d'] = None
                obj['depth'] = 0
                print(f"[WARNING] 无法获取有效深度值 at ({center_x}, {center_y})")
    
    def run(self):
        print("\n" + "=" * 60)
        print("VLM图像裁剪检测程序 (支持三维坐标)")
        print("=" * 60)
        print(f"目标物体: {self.target_object}")
        print(f"原始图片: {self.image_path}")
        print(f"图片尺寸: {self.w} x {self.h}")
        if self.depth_image is not None:
            print(f"深度图: 已加载")
            print(f"相机内参: fx={self.fx:.2f}, fy={self.fy:.2f}")
            print(f"         cx={self.cx:.2f}, cy={self.cy:.2f}")
        else:
            print("深度图: 未加载 (将无法输出三维坐标)")
        print("")
        print("操作说明:")
        print("  - 鼠标拖拽: 选择裁剪区域")
        print("  - 'd' 键: 对裁剪区域进行检测")
        print("  - 'r' 键: 重置裁剪区域")
        print("  - 'a' 键: 对整张图片进行检测")
        print("  - 's' 键: 保存结果图片")
        print("  - 'q' 键: 退出")
        print("=" * 60)
        
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        
        self.display_scale = self._calculate_display_scale(self.original_image)
        display_width = int(self.w * self.display_scale)
        display_height = int(self.h * self.display_scale)
        cv2.resizeWindow(self.window_name, display_width, display_height)
        
        running = True
        result_display = None
        show_result = False
        
        while running:
            if show_result and result_display is not None:
                display = result_display.copy()
            else:
                display = self._draw_overlay(self.original_image)
            
            display_scaled = cv2.resize(display, None, fx=self.display_scale, fy=self.display_scale,
                                       interpolation=cv2.INTER_LINEAR if self.display_scale < 1 else cv2.INTER_NEAREST)
            
            cv2.imshow(self.window_name, display_scaled)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                print("\n[INFO] 用户退出")
                running = False
                
            elif key == ord('r'):
                print("\n[INFO] 重置裁剪区域")
                self.crop_start = None
                self.crop_end = None
                self.crop_rect = None
                self.cropped_image = None
                self.cropped_depth = None
                self.detected_objects = []
                show_result = False
                result_display = None
                
            elif key == ord('d'):
                if self.cropped_image is not None:
                    print(f"\n[INFO] 开始检测裁剪区域...")
                    print(f"[INFO] 检测目标: {self.target_object}")
                    
                    self.detected_objects = self.detector.detect(self.cropped_image)
                    
                    if self.detected_objects:
                        print(f"[INFO] 检测到 {len(self.detected_objects)} 个物体")
                        
                        result_display = self.original_image.copy()
                        crop_x1, crop_y1, crop_x2, crop_y2 = self.crop_rect
                        
                        for obj in self.detected_objects:
                            bbox = obj['bbox']
                            obj['bbox'][0] += crop_x1
                            obj['bbox'][1] += crop_y1
                            obj['bbox'][2] += crop_x1
                            obj['bbox'][3] += crop_y1
                            obj['center'][0] += crop_x1
                            obj['center'][1] += crop_y1
                        
                        self._calculate_3d_for_objects(self.detected_objects)
                        
                        result_display = self._draw_detection_results(result_display, self.detected_objects)
                        cv2.rectangle(result_display, (crop_x1, crop_y1), (crop_x2, crop_y2), (0, 255, 255), 2)
                        show_result = True
                    else:
                        print("[WARNING] 未检测到目标物体")
                        result_display = self.original_image.copy()
                        cv2.rectangle(result_display, (crop_x1, crop_y1), (crop_x2, crop_y2), (0, 255, 255), self.font_thickness + 1)
                        cv2.putText(result_display, f"NO {self.target_object} DETECTED",
                                   (crop_x1, crop_y1 - int(10*self.font_scale)), cv2.FONT_HERSHEY_SIMPLEX, 
                                   self.font_scale, (0, 0, 255), self.font_thickness)
                        show_result = True
                else:
                    print("\n[WARNING] 请先选择裁剪区域")
                    
            elif key == ord('a'):
                print(f"\n[INFO] 开始检测整张图片...")
                print(f"[INFO] 检测目标: {self.target_object}")
                
                self.detected_objects = self.detector.detect(self.original_image)
                
                if self.detected_objects:
                    print(f"[INFO] 检测到 {len(self.detected_objects)} 个物体")
                    
                    self._calculate_3d_for_objects(self.detected_objects)
                    
                    result_display = self._draw_detection_results(self.original_image.copy(), self.detected_objects)
                    show_result = True
                else:
                    print("[WARNING] 未检测到目标物体")
                    result_display = self._draw_detection_results(self.original_image.copy(), [])
                    show_result = True
                    
            elif key == ord('s'):
                if result_display is not None:
                    timestamp = __import__('time').strftime("%Y%m%d_%H%M%S")
                    output_path = f"detection_result_{timestamp}.jpg"
                    cv2.imwrite(output_path, result_display)
                    print(f"\n[INFO] 结果已保存: {output_path}")
                    
                    if self.detected_objects:
                        print("\n[INFO] 检测结果摘要:")
                        for i, obj in enumerate(self.detected_objects):
                            print(f"  物体 {i+1}: {obj['label']}")
                            print(f"    像素坐标: ({obj['center'][0]:.1f}, {obj['center'][1]:.1f})")
                            if 'position_3d' in obj and obj['position_3d'] is not None:
                                pos = obj['position_3d']
                                print(f"    三维坐标: X={pos['x']*1000:.1f}, Y={pos['y']*1000:.1f}, Z={pos['z']*1000:.1f} mm")
                                print(f"    距离: {pos['distance']*1000:.1f} mm")
                else:
                    print("\n[WARNING] 没有检测结果可保存")
        
        cv2.destroyAllWindows()


def get_target_object():
    print("\n" + "=" * 60)
    print("VLM图像检测系统")
    print("=" * 60)
    print("\n请输入要检测的物体名称（英文）：")
    print("示例：")
    print("  - red cup")
    print("  - blue block")
    print("  - yellow bottle")
    print("  - black cube")
    print("  - wooden box")
    print("\n提示：描述越精确，识别效果越好")
    print("=" * 60)
    
    while True:
        target = input("\n目标物体: ").strip()
        if target:
            return target
        print("请输入有效的物体名称！")


def main():
    parser = argparse.ArgumentParser(description="VLM图像裁剪检测程序（支持三维坐标输出）")
    parser.add_argument("--image", type=str, required=True,
                       help="要检测的图片路径")
    parser.add_argument("--depth", type=str, default=None,
                       help="深度图路径（.npy文件，如果不提供会自动查找）")
    parser.add_argument("--target", type=str, default=None,
                       help="目标物体名称（如果不提供，程序会询问）")
    parser.add_argument("--font-scale", type=float, default=0.5,
                       help="字体比例参数，用于调节所有文字大小 (默认: 0.5，建议范围: 0.3-1.5)")
    parser.add_argument("--fx", type=float, default=None,
                       help="相机焦距 fx（可选，默认自动估算）")
    parser.add_argument("--fy", type=float, default=None,
                       help="相机焦距 fy（可选，默认自动估算）")
    parser.add_argument("--cx", type=float, default=None,
                       help="相机光心 cx（可选，默认图像中心）")
    parser.add_argument("--cy", type=float, default=None,
                       help="相机光心 cy（可选，默认图像中心）")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"[ERROR] 图片不存在: {args.image}")
        sys.exit(1)
    
    if args.target:
        target_object = args.target
    else:
        target_object = get_target_object()
    
    print(f"\n目标物体: {target_object}")
    print(f"图片路径: {args.image}")
    if args.depth:
        print(f"深度图路径: {args.depth}")
    print(f"字体比例: {args.font_scale}")
    print("正在初始化...\n")
    
    app = ImageCropperDetector(
        args.image, target_object, 
        font_scale=args.font_scale,
        depth_path=args.depth,
        fx=args.fx, fy=args.fy,
        cx=args.cx, cy=args.cy
    )
    app.run()


if __name__ == "__main__":
    main()