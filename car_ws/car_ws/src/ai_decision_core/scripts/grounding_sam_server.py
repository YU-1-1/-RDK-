#!/usr/bin/env python3
"""
Grounding DINO + SAM Detection Server with Depth Support
Supports mask-based depth extraction for accurate distance estimation
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import base64
import io
import json
import math
import numpy as np
import cv2
from PIL import Image
from io import BytesIO
from flask import Flask, request, jsonify

app = Flask(__name__)

grounding_model = None
sam_predictor = None
device = "cpu"

CAMERA_FOV_HORIZ = 69.4  # degrees
CAMERA_FOV_VERT = 42.5   # degrees
CAMERA_HEIGHT = 0.5      # meters from ground


def load_models():
    global grounding_model, sam_predictor, device
    
    import torch
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    
    print("[INFO] Loading Grounding DINO...")
    from groundingdino.models import build_model
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.util.utils import clean_state_dict
    import torch
    
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "models", "GroundingDINO", "groundingdino", "config", "GroundingDINO_SwinT_OGC.py")
    weights_path = os.path.join(script_dir, "models", "groundingdino_swint_ogc.pth")
    
    if not os.path.exists(config_path):
        config_path = "/home/mox22/nav2_ws/src/毕设v1.0/GroundingDINO-main/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    if not os.path.exists(weights_path):
        weights_path = "/home/mox22/nav2_ws/src/毕设v1.0/weights/groundingdino_swint_ogc.pth"
    
    args = SLConfig.fromfile(config_path)
    args.device = device
    
    grounding_model = build_model(args)
    checkpoint = torch.load(weights_path, map_location=device)
    grounding_model.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)
    grounding_model.to(device)
    grounding_model.eval()
    print("[INFO] Grounding DINO loaded successfully")
    
    print("[INFO] Loading SAM...")
    from segment_anything import sam_model_registry, SamPredictor
    
    sam_checkpoint = os.path.join(script_dir, "models", "sam_vit_b_01ec64.pth")
    if not os.path.exists(sam_checkpoint):
        raise FileNotFoundError(f"SAM checkpoint not found: {sam_checkpoint}")
    
    sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
    sam.to(device)
    sam_predictor = SamPredictor(sam)
    print("[INFO] SAM loaded successfully")


def pixel_to_camera_frame(pixel_x, pixel_y, depth_m, image_width, image_height):
    """Convert pixel coordinates + depth to camera frame coordinates"""
    fov_h_rad = math.radians(CAMERA_FOV_HORIZ)
    fov_v_rad = math.radians(CAMERA_FOV_VERT)
    
    cx = image_width / 2.0
    cy = image_height / 2.0
    
    fx = (image_width / 2.0) / math.tan(fov_h_rad / 2.0)
    fy = (image_height / 2.0) / math.tan(fov_v_rad / 2.0)
    
    cam_x = depth_m
    cam_y = (pixel_x - cx) * depth_m / fx
    cam_z = (pixel_y - cy) * depth_m / fy
    
    return cam_x, cam_y, cam_z


def camera_to_robot_frame(cam_x, cam_y, cam_z):
    """Transform from camera frame to robot base frame
    
    Camera frame (ROS optical frame):
      X: right
      Y: down
      Z: forward (depth)
    
    Robot frame:
      X: forward
      Y: left
      Z: up
    """
    # In camera frame, cam_x is depth (forward direction)
    # robot_x = depth (forward)
    # robot_y = -cam_y (camera Y is right, robot Y is left)
    # robot_z = camera height - cam_z (camera Z is down, robot Z is up)
    
    robot_x = cam_x  # Depth is forward distance
    robot_y = -cam_y  # Mirror Y axis
    robot_z = CAMERA_HEIGHT - cam_z  # Camera height minus downward offset
    
    return robot_x, robot_y, robot_z


def extract_depth_from_mask(depth_image, mask, depth_unit="auto"):
    """Extract depth statistics from mask region
    
    Args:
        depth_image: Depth image as numpy array
        mask: Binary mask from SAM segmentation
        depth_unit: "auto", "meters", "millimeters", or "16bit"
            - "auto": auto-detect from image dtype
            - "meters": 32FC1 format, values in meters
            - "millimeters": values in millimeters
            - "16bit": 16UC1 format, values in millimeters
    """
    if depth_image is None or mask is None:
        return None
    
    mask_indices = np.where(mask > 0)
    if len(mask_indices[0]) == 0:
        return None
    
    depth_values = depth_image[mask_indices]
    
    # Auto-detect depth unit from dtype
    if depth_unit == "auto":
        if depth_image.dtype == np.uint16:
            # 16-bit depth, typically in millimeters
            depth_unit = "millimeters"
        elif depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
            # 32FC1, typically in meters
            depth_unit = "meters"
        else:
            depth_unit = "millimeters"  # Default assumption
    
    # Filter invalid values (0, inf, nan, and unrealistic values)
    if depth_unit == "meters":
        # For float depth in meters
        valid_mask = (
            np.isfinite(depth_values) & 
            (depth_values > 0.1) & 
            (depth_values < 20.0)  # Max 20 meters
        )
        valid_depths_m = depth_values[valid_mask]
    else:
        # For integer depth in millimeters
        valid_mask = (
            (depth_values > 100) &  # Min 0.1m = 100mm
            (depth_values < 20000)  # Max 20m = 20000mm
        )
        valid_depths = depth_values[valid_mask]
        valid_depths_m = valid_depths / 1000.0  # Convert mm to meters
    
    if len(valid_depths_m) == 0:
        return None
    
    return {
        "min_depth_m": float(np.min(valid_depths_m)),
        "max_depth_m": float(np.max(valid_depths_m)),
        "mean_depth_m": float(np.mean(valid_depths_m)),
        "median_depth_m": float(np.median(valid_depths_m)),
        "center_depth_m": float(valid_depths_m[len(valid_depths_m) // 2]),
        "valid_pixels": int(len(valid_depths_m)),
        "depth_unit_detected": depth_unit
    }


def estimate_distance_from_bbox(box_width, box_height, label, img_w, img_h):
    """Fallback depth estimation from bounding box size"""
    typical_sizes = {
        "table": 1.0,
        "chair": 0.5,
        "desk": 1.0,
        "door": 0.9,
        "cabinet": 0.8,
        "shelf": 0.4,
        "sofa": 1.5,
        "bed": 1.5,
        "refrigerator": 0.8,
        "default": 0.5
    }
    
    label_lower = label.lower()
    typical_size = typical_sizes.get("default")
    for key, size in typical_sizes.items():
        if key in label_lower:
            typical_size = size
            break
    
    bbox_diagonal = math.sqrt(box_width**2 + box_height**2)
    image_diagonal = math.sqrt(img_w**2 + img_h**2)
    ratio = bbox_diagonal / image_diagonal
    
    if ratio < 0.1:
        return 5.0
    elif ratio < 0.2:
        return 3.0
    elif ratio < 0.3:
        return 2.0
    elif ratio < 0.5:
        return 1.5
    else:
        return 1.0


def detect_objects(
    image: np.ndarray,
    text_prompt: str,
    box_threshold: float = 0.35,
    text_threshold: float = 0.25,
    estimate_3d: bool = True,
    depth_image: np.ndarray = None
) -> list:
    global grounding_model, sam_predictor, device
    
    import torch
    from groundingdino.util.utils import get_phrases_from_posmap
    
    detections = []
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    from torchvision import transforms
    from PIL import Image as PILImage
    
    transform = transforms.Compose([transforms.ToTensor()])
    pil_image = PILImage.fromarray(image_rgb)
    image_tensor = transform(pil_image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = grounding_model(image_tensor, captions=[text_prompt])
    
    logits = outputs["pred_logits"].cpu().sigmoid()[0]
    boxes = outputs["pred_boxes"].cpu()[0]
    
    logits_max = logits.max(dim=1)[0]
    mask = logits_max > box_threshold
    boxes_filtered = boxes[mask]
    logits_filtered = logits[mask]
    
    tokenized = grounding_model.tokenizer(text_prompt)
    phrases = []
    for logit in logits_filtered:
        phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, grounding_model.tokenizer)
        phrases.append(phrase)
    
    if len(boxes_filtered) == 0:
        return detections
    
    boxes_np = boxes_filtered.numpy()
    logits_np = logits_filtered.max(dim=1)[0].numpy()
    
    h, w = image.shape[:2]
    
    if sam_predictor is not None:
        sam_predictor.set_image(image_rgb)
    
    for i, (box, score, phrase) in enumerate(zip(boxes_np, logits_np, phrases)):
        cx, cy, bw, bh = box
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)
        
        box_width = x2 - x1
        box_height = y2 - y1
        
        center_pixel_x = (x1 + x2) / 2.0
        center_pixel_y = (y1 + y2) / 2.0
        
        detection = {
            "label": phrase,
            "confidence": float(score),
            "bbox": [x1, y1, box_width, box_height],
            "bbox_normalized": [float(cx), float(cy), float(bw), float(bh)],
            "mask_center": [int(center_pixel_x), int(center_pixel_y)]
        }
        
        mask = None
        if sam_predictor is not None:
            try:
                input_box = np.array([x1, y1, x2, y2])
                
                masks, scores, _ = sam_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False
                )
                
                if len(masks) > 0:
                    mask = masks[0]
                    detection["mask_shape"] = list(mask.shape)
                    detection["mask_pixels"] = int(np.sum(mask > 0))
            except Exception as e:
                print(f"[WARN] SAM prediction failed for detection {i}: {e}")
        
        # 深度处理
        depth_stats = None
        if depth_image is not None and mask is not None:
            depth_stats = extract_depth_from_mask(depth_image, mask)
            if depth_stats:
                detection["depth_stats"] = depth_stats
                detection["depth_distance_m"] = depth_stats["median_depth_m"]
        
        if estimate_3d:
            # 使用深度或估算距离
            if depth_stats:
                estimated_depth = depth_stats["median_depth_m"]
            else:
                estimated_depth = estimate_distance_from_bbox(
                    box_width, box_height, phrase, w, h
                )
            
            cam_x, cam_y, cam_z = pixel_to_camera_frame(
                center_pixel_x, center_pixel_y, estimated_depth, w, h
            )
            
            robot_x, robot_y, robot_z = camera_to_robot_frame(cam_x, cam_y, cam_z)
            
            detection["depth_estimate"] = estimated_depth
            detection["camera_frame"] = {
                "x": round(cam_x, 3),
                "y": round(cam_y, 3),
                "z": round(cam_z, 3)
            }
            detection["robot_frame"] = {
                "x": round(robot_x, 3),
                "y": round(robot_y, 3),
                "z": round(robot_z, 3)
            }
            detection["position_3d"] = [robot_x, robot_y, robot_z]
            detection["distance_m"] = round(robot_x, 2)
            detection["angle_deg"] = round(math.degrees(math.atan2(robot_y, robot_x)), 1)
            
            # 如果有深度统计，添加占地面积信息
            if depth_stats:
                min_dist = depth_stats["min_depth_m"]
                max_dist = depth_stats["max_depth_m"]
                detection["footprint"] = {
                    "near_distance_m": round(min_dist, 2),
                    "far_distance_m": round(max_dist, 2),
                    "depth_span_m": round(max_dist - min_dist, 2)
                }
        
        detections.append(detection)
    
    return detections


def decode_image(image_data: str) -> np.ndarray:
    if "," in image_data:
        image_data = image_data.split(",")[1]
    
    image_bytes = base64.b64decode(image_data)
    image = Image.open(BytesIO(image_bytes))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def decode_depth_image(image_data: str, width: int = None, height: int = None) -> np.ndarray:
    """Decode depth image from base64
    
    Supports multiple formats:
    - Raw float32 bytes (32FC1)
    - Raw uint16 bytes (16UC1)  
    - Compressed image (PNG/JPEG)
    """
    if "," in image_data:
        image_data = image_data.split(",")[1]
    
    image_bytes = base64.b64decode(image_data)
    
    # Try to decode as raw float32 first (32FC1 format)
    if width and height:
        expected_size_float32 = width * height * 4  # 4 bytes per float32
        expected_size_uint16 = width * height * 2    # 2 bytes per uint16
        
        if len(image_bytes) == expected_size_float32:
            depth_image = np.frombuffer(image_bytes, dtype=np.float32).reshape(height, width)
            print(f"[INFO] Decoded as 32FC1 float32, shape: {depth_image.shape}")
            return depth_image
        elif len(image_bytes) == expected_size_uint16:
            depth_image = np.frombuffer(image_bytes, dtype=np.uint16).reshape(height, width)
            print(f"[INFO] Decoded as 16UC1 uint16, shape: {depth_image.shape}")
            return depth_image
    
    # Try compressed image formats
    depth_image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    
    if depth_image is not None:
        print(f"[INFO] Decoded as compressed image, shape: {depth_image.shape}, dtype: {depth_image.dtype}")
        return depth_image
    
    # Fallback: try as raw float32
    try:
        # Assume square or common aspect ratio
        total_pixels = len(image_bytes) // 4
        if total_pixels * 4 == len(image_bytes):
            # Try common resolutions
            for w, h in [(320, 240), (640, 480), (640, 360), (1280, 720)]:
                if w * h == total_pixels:
                    depth_image = np.frombuffer(image_bytes, dtype=np.float32).reshape(h, w)
                    print(f"[INFO] Decoded as raw float32 {w}x{h}")
                    return depth_image
    except Exception as e:
        print(f"[WARN] Failed to decode as raw float32: {e}")
    
    # Last resort: try PIL
    try:
        depth_image = np.array(Image.open(BytesIO(image_bytes)))
        print(f"[INFO] Decoded via PIL, shape: {depth_image.shape}")
        return depth_image
    except Exception as e:
        print(f"[WARN] Failed to decode via PIL: {e}")
    
    return None


@app.route("/detect", methods=["POST"])
def detect():
    try:
        data = request.get_json()
        
        if "image" not in data:
            return jsonify({"success": False, "error": "No image provided"}), 400
        
        text_prompt = data.get("text_prompt", "table . chair . door")
        box_threshold = data.get("box_threshold", 0.35)
        text_threshold = data.get("text_threshold", 0.25)
        estimate_3d = data.get("estimate_3d", True)
        
        image = decode_image(data["image"])
        img_h, img_w = image.shape[:2]
        
        depth_image = None
        if "depth_image" in data:
            try:
                # Pass image dimensions for raw depth decoding
                depth_width = data.get("depth_width", img_w)
                depth_height = data.get("depth_height", img_h)
                depth_image = decode_depth_image(
                    data["depth_image"], 
                    width=depth_width, 
                    height=depth_height
                )
                if depth_image is not None:
                    print(f"[INFO] Depth image decoded: shape={depth_image.shape}, dtype={depth_image.dtype}")
                    print(f"[INFO] Depth range: {np.nanmin(depth_image):.2f} - {np.nanmax(depth_image):.2f}")
            except Exception as e:
                print(f"[WARN] Failed to decode depth image: {e}")
        
        detections = detect_objects(
            image=image,
            text_prompt=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            estimate_3d=estimate_3d,
            depth_image=depth_image
        )
        
        return jsonify({
            "success": True,
            "message": f"Detected {len(detections)} objects",
            "detections": detections,
            "image_size": [image.shape[1], image.shape[0]]
        })
        
    except Exception as e:
        import traceback
        print(f"[ERROR] Detection failed: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": grounding_model is not None})


if __name__ == "__main__":
    print("=" * 50)
    print("Grounding DINO + SAM Detection Server v3.0")
    print("With Depth Image Support for Accurate Distance")
    print("=" * 50)
    
    load_models()
    
    print()
    print("[INFO] Starting server on 0.0.0.0:8001")
    app.run(host="0.0.0.0", port=8001, debug=False)
