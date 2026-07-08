#!/usr/bin/env python3
"""
Qwen VL Detection Server with Required Depth Support
RGB用于识别和画框，深度图用于距离计算（必须提供）
"""

import os
import base64
import io
import json
import math
import numpy as np
import cv2
from PIL import Image
from io import BytesIO
from flask import Flask, request, jsonify
import re

app = Flask(__name__)

client = None


def load_models():
    global client
    
    from openai import OpenAI
    

    client = OpenAI(
        api_key='sk-46278726b1ec4c56bab7deaa0ce716a6',
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    print("[INFO] Qwen VL client initialized successfully")


def extract_depth_from_mask(depth_image, mask, depth_unit="auto"):
    """Extract depth statistics from mask region with background filtering
    
    Args:
        depth_image: Depth image as numpy array (必须提供)
        mask: Binary mask from SAM segmentation
        depth_unit: "auto", "meters", "millimeters", or "16bit"
    """
    if depth_image is None or mask is None:
        return None
    
    mask_indices = np.where(mask > 0)
    if len(mask_indices[0]) == 0:
        return None
    
    depth_values = depth_image[mask_indices]
    
    if depth_unit == "auto":
        if depth_image.dtype == np.uint16:
            depth_unit = "millimeters"
        elif depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
            depth_unit = "meters"
        else:
            depth_unit = "millimeters"
    
    if depth_unit == "meters":
        valid_mask = (
            np.isfinite(depth_values) & 
            (depth_values > 0.1) & 
            (depth_values < 20.0)
        )
        valid_depths_m = depth_values[valid_mask]
    else:
        valid_mask = (
            (depth_values > 100) &
            (depth_values < 20000)
        )
        valid_depths = depth_values[valid_mask]
        valid_depths_m = valid_depths / 1000.0
    
    if len(valid_depths_m) == 0:
        return None
    
    sorted_depths = np.sort(valid_depths_m)
    
    hist, bin_edges = np.histogram(sorted_depths, bins=50)
    
    peak_idx = np.argmax(hist)
    peak_depth = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
    
    depth_window = peak_depth * 0.3
    min_object_depth = max(0.1, peak_depth - depth_window)
    max_object_depth = peak_depth + depth_window
    
    object_mask = (valid_depths_m >= min_object_depth) & (valid_depths_m <= max_object_depth)
    object_depths = valid_depths_m[object_mask]
    
    if len(object_depths) < len(valid_depths_m) * 0.3:
        q1 = np.percentile(valid_depths_m, 25)
        q3 = np.percentile(valid_depths_m, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        object_mask = (valid_depths_m >= lower_bound) & (valid_depths_m <= upper_bound)
        object_depths = valid_depths_m[object_mask]
    
    if len(object_depths) < len(valid_depths_m) * 0.2:
        median_depth = np.median(valid_depths_m)
        object_mask = (valid_depths_m >= median_depth * 0.5) & (valid_depths_m <= median_depth * 1.5)
        object_depths = valid_depths_m[object_mask]
    
    if len(object_depths) == 0:
        object_depths = valid_depths_m
    
    stats = {
        "min_depth_m": float(np.min(object_depths)),
        "max_depth_m": float(np.max(object_depths)),
        "mean_depth_m": float(np.mean(object_depths)),
        "median_depth_m": float(np.median(object_depths)),
        "center_depth_m": float(object_depths[len(object_depths) // 2]),
        "valid_pixels": int(len(object_depths)),
        "original_pixels": int(len(valid_depths_m)),
        "depth_unit_detected": depth_unit,
        "peak_depth_m": float(peak_depth),
        "filtered_ratio": float(len(object_depths) / len(valid_depths_m))
    }
    
    if len(object_depths) < len(valid_depths_m) * 0.8:
        print(f"[INFO] Depth filtering: {len(valid_depths_m)} -> {len(object_depths)} pixels "
              f"({stats['filtered_ratio']*100:.1f}% kept, peak={peak_depth:.2f}m)")
    
    return stats


def calculate_relative_position(pixel_x, pixel_y, depth_m, image_width, image_height, 
                                 fx=None, fy=None, cx=None, cy=None,
                                 camera_fov_h=69.4, camera_fov_v=42.5):
    """
    Calculate relative position (distance and angle) from camera to object.
    This matches the logic used in vision_tuning_script.py for accurate navigation.
    
    Args:
        pixel_x: Object center pixel x coordinate
        pixel_y: Object center pixel y coordinate
        depth_m: Depth in meters
        image_width: Image width in pixels
        image_height: Image height in pixels
        fx, fy, cx, cy: Camera intrinsics (optional, more accurate if provided)
        camera_fov_h: Horizontal FOV in degrees (default: D435 typical value)
        camera_fov_v: Vertical FOV in degrees (default: D435 typical value)
    
    Returns:
        dict with:
            - distance: straight-line distance to object (meters)
            - angle: angle relative to camera forward direction (degrees)
            - forward: forward distance in robot frame (meters)
            - left: left distance in robot frame (meters)
            - camera_x, camera_y, camera_z: position in camera optical frame
    """
    if depth_m <= 0:
        return None
    
    if fx is not None and fy is not None and cx is not None and cy is not None:
        camera_z = depth_m
        camera_x = (pixel_x - cx) * depth_m / fx
        camera_y = (pixel_y - cy) * depth_m / fy
        
        forward = camera_z
        left = -camera_x
        
        distance = math.sqrt(forward**2 + left**2)
        angle = math.atan2(left, forward) * 180.0 / math.pi
        
    else:
        center_x = image_width / 2.0
        center_y = image_height / 2.0
        
        angle_h = ((pixel_x - center_x) / image_width) * camera_fov_h
        angle_v = ((pixel_y - center_y) / image_height) * camera_fov_v
        
        angle_h_rad = angle_h * math.pi / 180.0
        angle_v_rad = angle_v * math.pi / 180.0
        
        camera_z = depth_m * math.cos(angle_v_rad)
        camera_x = depth_m * math.sin(angle_h_rad)
        camera_y = depth_m * math.sin(angle_v_rad)
        
        forward = camera_z
        left = -camera_x
        
        distance = math.sqrt(forward**2 + left**2)
        angle = -angle_h
    
    return {
        'distance': distance,
        'angle': angle,
        'camera_x': camera_x,
        'camera_y': camera_y,
        'camera_z': camera_z,
        'forward': forward if fx is not None else camera_z,
        'left': left if fx is not None else -camera_x
    }


def parse_bounding_boxes(response_text, image_width, image_height):
    """Parse bounding boxes from Qwen VL response
    
    Args:
        response_text: Response text from Qwen VL
        image_width: Image width
        image_height: Image height
    
    Returns:
        List of parsed detections
    """
    detections = []
    
    box_pattern = r'\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]'
    
    lines = response_text.strip().split('\n')
    
    for line in lines:
        matches = re.findall(box_pattern, line)
        
        if matches:
            label_match = re.search(r'^([^:：\[]+)', line)
            label = label_match.group(1).strip() if label_match else "object"
            
            if label.startswith('"') or label.startswith("'"):
                label = label[1:]
            if label.endswith('"') or label.endswith("'"):
                label = label[:-1]
            
            for match in matches:
                coords = [float(x) for x in match]
                
                if all(0 <= c <= 1 for c in coords):
                    x1 = int(coords[0] * image_width)
                    y1 = int(coords[1] * image_height)
                    x2 = int(coords[2] * image_width)
                    y2 = int(coords[3] * image_height)
                    
                    cx = (coords[0] + coords[2]) / 2
                    cy = (coords[1] + coords[3]) / 2
                    bw = coords[2] - coords[0]
                    bh = coords[3] - coords[1]
                elif all(0 <= c <= 999 for c in coords):
                    x1 = int(coords[0] / 999 * image_width)
                    y1 = int(coords[1] / 999 * image_height)
                    x2 = int(coords[2] / 999 * image_width)
                    y2 = int(coords[3] / 999 * image_height)
                    
                    cx = (coords[0] + coords[2]) / 2 / 999
                    cy = (coords[1] + coords[3]) / 2 / 999
                    bw = (coords[2] - coords[0]) / 999
                    bh = (coords[3] - coords[1]) / 999
                else:
                    x1 = int(coords[0])
                    y1 = int(coords[1])
                    x2 = int(coords[2])
                    y2 = int(coords[3])
                    
                    cx = (x1 + x2) / 2 / image_width
                    cy = (y1 + y2) / 2 / image_height
                    bw = (x2 - x1) / image_width
                    bh = (y2 - y1) / image_height
                
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(image_width - 1, x2)
                y2 = min(image_height - 1, y2)
                
                box_width = x2 - x1
                box_height = y2 - y1
                
                if box_width <= 0 or box_height <= 0:
                    continue
                
                center_pixel_x = (x1 + x2) / 2.0
                center_pixel_y = (y1 + y2) / 2.0
                
                detection = {
                    "label": label,
                    "confidence": 0.9,
                    "bbox": [x1, y1, box_width, box_height],
                    "bbox_normalized": [float(cx), float(cy), float(bw), float(bh)],
                    "mask_center": [int(center_pixel_x), int(center_pixel_y)]
                }
                
                detections.append(detection)
    
    return detections


def detect_objects(
    image: np.ndarray,
    depth_image: np.ndarray,
    text_prompt: str,
    box_threshold: float = 0.35,
    text_threshold: float = 0.25
) -> list:
    """Detect objects using RGB image and depth image
    
    Args:
        image: RGB image for detection (BGR format from OpenCV)
        depth_image: Depth image for distance calculation (必须提供)
        text_prompt: Text prompt for detection
        box_threshold: Box confidence threshold
        text_threshold: Text confidence threshold
    
    Returns:
        List of detections with 3D positions
    """
    global client
    
    detections = []
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    pil_image = Image.fromarray(image_rgb)
    
    buffered = io.BytesIO()
    pil_image.save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    h, w = image.shape[:2]
    
    # Parse text_prompt to handle both "word . word . word" and natural language formats
    search_items = []
    if " . " in text_prompt:
        # Grounding DINO format: "table . chair . door"
        search_items = [item.strip() for item in text_prompt.split(" . ") if item.strip()]
        search_description = ", ".join(search_items)
    else:
        # Natural language format: "blue chair with backrest"
        search_items = [text_prompt.strip()]
        search_description = text_prompt
    
    prompt = f"""你是一个物体检测器。请在图像中寻找以下物体: {search_description}

检测规则（必须严格遵守）：

1. 标签必须用英文，小写，保留所有属性描述（颜色、材质、形状、样式等）。
   - 搜索 "blue chair with backrest" → 找到的物体标签应为 "blue chair with backrest"
   - 搜索 "chair" → 图中有蓝色椅子和白色椅子，应分别标注为 "blue chair" 和 "white chair"
   - 搜索 "table" → 图中有木桌和玻璃桌，应分别标注为 "wooden table" 和 "glass table"

2. 每个真实物体只标注一次。同一把椅子不要同时标注为 "chair" 和 "blue chair"。

3. 用标签区分不同物体。如果图中有多个同类物体，必须用可见属性（颜色、大小、位置等）区分它们。
   - 两把不同颜色的椅子 → "blue chair", "white chair"
   - 两张相同桌子 → "left table", "right table"（用位置区分）

4. 忽略模糊不清、被遮挡超过50%、或面积小于图像3%的物体。

5. 只寻找与搜索描述匹配的物体。如果搜索 "blue chair"，不要标注红色椅子。

边界框格式为 [x1, y1, x2, y2]，坐标归一化到 0-1 范围。每行一个物体，格式：
标签: [x1, y1, x2, y2]

如果图像中没有找到匹配的物体，请返回"未检测到指定物体"。"""

    try:
        response = client.chat.completions.create(
            model="qwen3.6-flash",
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
        print(f"[INFO] Qwen VL response: {response_text}")
        
        parsed_detections = parse_bounding_boxes(response_text, w, h)
        
        if not parsed_detections:
            print(f"[WARN] No bounding boxes parsed from response")
            return detections
        
        for i, detection in enumerate(parsed_detections):
            phrase = detection["label"]
            center_pixel_x = detection["mask_center"][0]
            center_pixel_y = detection["mask_center"][1]
            
            x1, y1, box_width, box_height = detection["bbox"]
            
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y1:y1+box_height, x1:x1+box_width] = 1
            
            depth_stats = extract_depth_from_mask(depth_image, mask)
            
            if depth_stats is None:
                center_x = int(center_pixel_x)
                center_y = int(center_pixel_y)
                y_start = max(0, center_y - 5)
                y_end = min(depth_image.shape[0], center_y + 5)
                x_start = max(0, center_x - 5)
                x_end = min(depth_image.shape[1], center_x + 5)
                
                if y_end > y_start and x_end > x_start:
                    bbox_mask = np.zeros_like(depth_image, dtype=np.uint8)
                    bbox_mask[y_start:y_end, x_start:x_end] = 1
                    depth_stats = extract_depth_from_mask(depth_image, bbox_mask)
            
            if depth_stats:
                detection["depth_stats"] = depth_stats
                
                estimated_depth = depth_stats["min_depth_m"]
                detection["depth_distance_m"] = estimated_depth
                
                print(f"[INFO] Using min_depth ({estimated_depth:.2f}m) instead of median ({depth_stats['median_depth_m']:.2f}m) to avoid background pollution")
                
                detection["camera_frame"] = {
                    "pixel_x": int(center_pixel_x),
                    "pixel_y": int(center_pixel_y),
                    "depth_m": round(estimated_depth, 3)
                }
                
                relative_pos = calculate_relative_position(
                    pixel_x=center_pixel_x,
                    pixel_y=center_pixel_y,
                    depth_m=estimated_depth,
                    image_width=w,
                    image_height=h
                )
                
                if relative_pos:
                    detection["relative_position"] = relative_pos
                    detection["distance_m"] = round(relative_pos["distance"], 3)
                    detection["angle_deg"] = round(relative_pos["angle"], 2)
                    detection["forward_m"] = round(relative_pos["forward"], 3)
                    detection["left_m"] = round(relative_pos["left"], 3)
                    
                    detection["position_3d"] = {
                        "x": round(relative_pos["forward"], 3),
                        "y": round(relative_pos["left"], 3),
                        "z": 0.0
                    }
                    
                    detection["robot_frame"] = {
                        "x": round(relative_pos["forward"], 3),
                        "y": round(relative_pos["left"], 3),
                        "distance": round(relative_pos["distance"], 3),
                        "angle_deg": round(relative_pos["angle"], 2)
                    }
                    
                    print(f"[INFO] {phrase}: distance={relative_pos['distance']:.2f}m, "
                          f"angle={relative_pos['angle']:.1f}deg, "
                          f"forward={relative_pos['forward']:.2f}m, left={relative_pos['left']:.2f}m")
                else:
                    detection["distance_m"] = round(estimated_depth, 2)
                    detection["position_3d"] = {
                        "x": round(estimated_depth, 3),
                        "y": 0.0,
                        "z": 0.0
                    }
                
                min_dist = depth_stats["min_depth_m"]
                max_dist = depth_stats["max_depth_m"]
                detection["footprint"] = {
                    "near_distance_m": round(min_dist, 2),
                    "far_distance_m": round(max_dist, 2),
                    "depth_span_m": round(max_dist - min_dist, 2)
                }
            else:
                print(f"[WARN] Could not extract depth for detection {i} ({phrase}), skipping")
                continue
            
            detections.append(detection)
    
    except Exception as e:
        print(f"[ERROR] Qwen VL detection failed: {e}")
        import traceback
        traceback.print_exc()
    
    return detections


def decode_image(image_data: str) -> np.ndarray:
    if "," in image_data:
        image_data = image_data.split(",")[1]
    
    image_bytes = base64.b64decode(image_data)
    image = Image.open(BytesIO(image_bytes))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def decode_depth_image(image_data: str, width: int, height: int) -> np.ndarray:
    """Decode depth image from base64
    
    Args:
        image_data: Base64 encoded depth image
        width: Expected width
        height: Expected height
    
    Returns:
        Decoded depth image as numpy array
    """
    if "," in image_data:
        image_data = image_data.split(",")[1]
    
    image_bytes = base64.b64decode(image_data)
    
    expected_size_float32 = width * height * 4
    expected_size_uint16 = width * height * 2
    
    if len(image_bytes) == expected_size_float32:
        depth_image = np.frombuffer(image_bytes, dtype=np.float32).reshape(height, width)
        print(f"[INFO] Decoded as 32FC1 float32, shape: {depth_image.shape}")
        return depth_image
    elif len(image_bytes) == expected_size_uint16:
        depth_image = np.frombuffer(image_bytes, dtype=np.uint16).reshape(height, width)
        print(f"[INFO] Decoded as 16UC1 uint16, shape: {depth_image.shape}")
        return depth_image
    
    depth_image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    
    if depth_image is not None:
        print(f"[INFO] Decoded as compressed image, shape: {depth_image.shape}, dtype: {depth_image.dtype}")
        return depth_image
    
    raise ValueError(f"Could not decode depth image. Expected {expected_size_float32} or {expected_size_uint16} bytes, got {len(image_bytes)}")


@app.route("/detect", methods=["POST"])
def detect():
    try:
        data = request.get_json()
        
        if "image" not in data:
            return jsonify({"success": False, "error": "No image provided"}), 400
        
        if "depth_image" not in data:
            return jsonify({"success": False, "error": "No depth_image provided. Depth image is required for distance calculation."}), 400
        
        if "depth_width" not in data or "depth_height" not in data:
            return jsonify({"success": False, "error": "depth_width and depth_height are required"}), 400
        
        text_prompt = data.get("text_prompt", "table . chair . door")
        if not text_prompt or not text_prompt.strip():
            text_prompt = "table . chair . door"
            print(f"[WARN] Empty text_prompt received, using default: {text_prompt}")
        else:
            text_prompt = text_prompt.strip()
            print(f"[INFO] Using text_prompt: {text_prompt}")
        
        box_threshold = data.get("box_threshold", 0.40)
        text_threshold = data.get("text_threshold", 0.30)
        
        image = decode_image(data["image"])
        img_h, img_w = image.shape[:2]
        
        try:
            depth_width = data["depth_width"]
            depth_height = data["depth_height"]
            depth_image = decode_depth_image(data["depth_image"], depth_width, depth_height)
            print(f"[INFO] Depth image decoded: shape={depth_image.shape}, dtype={depth_image.dtype}")
            print(f"[INFO] Depth range: {np.nanmin(depth_image):.2f} - {np.nanmax(depth_image):.2f}")
        except Exception as e:
            print(f"[ERROR] Failed to decode depth image: {e}")
            return jsonify({"success": False, "error": f"Failed to decode depth image: {str(e)}"}), 400
        
        detections = detect_objects(
            image=image,
            depth_image=depth_image,
            text_prompt=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )
        
        return jsonify({
            "success": True,
            "message": f"Detected {len(detections)} objects",
            "detections": detections,
            "image_size": [image.shape[1], image.shape[0]],
            "depth_size": [depth_image.shape[1], depth_image.shape[0]]
        })
        
    except Exception as e:
        import traceback
        print(f"[ERROR] Detection failed: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": client is not None})


if __name__ == "__main__":
    print("=" * 50)
    print("Qwen VL Detection Server v1.0")
    print("REQUIRED: Depth Image for Accurate Distance")
    print("=" * 50)
    
    load_models()
    
    print()
    print("[INFO] Starting server on 0.0.0.0:8001")
    print("[INFO] Depth image is REQUIRED for all detection requests")
    app.run(host="0.0.0.0", port=8001, debug=False)