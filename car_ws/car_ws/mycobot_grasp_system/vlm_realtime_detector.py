#!/usr/bin/env python3
"""
VLM实时识别程序 - Windows普通摄像头版本
功能：
1. 使用普通摄像头实时获取图像
2. 使用Qwen VL视觉语言模型检测目标物体
3. 实时显示边界框和检测结果

================================================================================
使用说明：
================================================================================

1. 启动程序: python3 vlm_realtime_detector.py --target "目标物体名称"
2. 程序会持续检测并在画面上显示边界框
3. 按 'q' 或 ESC 键退出

================================================================================
"""

import cv2
import numpy as np
import time
import argparse
import sys
import os
import threading
import base64
import io
import re
import math
from PIL import Image

os.environ['QT_QPA_PLATFORM'] = 'xcb'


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

    def detect(self, image: np.ndarray) -> list:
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


class VLMRealtimeDetector:
    def __init__(self, target_object: str, camera_id: int = 0, 
                 detect_interval: float = 2.0, font_scale: float = 0.5):
        
        self.target_object = target_object
        self.camera_id = camera_id
        self.detect_interval = detect_interval
        self.font_scale = font_scale
        self.font_thickness = max(2, int(font_scale * 4))
        
        print(f"[INFO] 目标物体: {target_object}")
        print(f"[INFO] 摄像头ID: {camera_id}")
        print(f"[INFO] 检测间隔: {detect_interval}s")
        print(f"[INFO] 字体比例: {font_scale}")
        
        # 初始化摄像头
        print("[INFO] 初始化摄像头...")
        self.camera = cv2.VideoCapture(camera_id)
        if not self.camera.isOpened():
            raise ValueError(f"无法打开摄像头 {camera_id}")
        
        # 设置摄像头分辨率
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] 摄像头分辨率: {self.width} x {self.height}")
        
        # 初始化VLM检测器
        self.detector = VLMDetector(target_object)
        
        self.running = True
        
        # 线程锁和缓存
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        
        self._det_lock = threading.Lock()
        self._det_result = {
            'detected': False,
            'bbox': None,
            'label': '',
            'center': (0, 0),
            'angle': 0.0,
            'timestamp': 0.0,
        }
        
        self._vlm_thread = None
        self._vlm_running = False
        
        self.last_detect_time = 0

    def _start_vlm_thread(self):
        """启动VLM后台检测线程"""
        if self._vlm_thread and self._vlm_thread.is_alive():
            return
        self._vlm_running = True
        self._vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
        self._vlm_thread.start()
        print(f"[INFO] VLM后台检测线程已启动 (间隔: {self.detect_interval}s)")

    def _stop_vlm_thread(self):
        """停止VLM检测线程"""
        self._vlm_running = False
        if self._vlm_thread:
            self._vlm_thread.join(timeout=5)
            self._vlm_thread = None

    def _vlm_worker(self):
        """VLM检测工作线程"""
        print("[INFO] VLM工作线程启动")
        while self._vlm_running and self.running:
            try:
                with self._frame_lock:
                    if self._latest_frame is None:
                        time.sleep(0.1)
                        continue
                    frame = self._latest_frame.copy()

                print(f"[INFO] 开始VLM检测...")
                objects = self.detector.detect(frame)

                with self._det_lock:
                    if objects:
                        obj = objects[0]
                        bbox = obj['bbox']
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        center_x = int(obj['center'][0])
                        center_y = int(obj['center'][1])
                        obj_angle = obj.get('angle', 0.0)
                        obj_label = obj.get('label', self.target_object)

                        self._det_result = {
                            'detected': True,
                            'bbox': [x1, y1, x2, y2],
                            'label': obj_label,
                            'center': (center_x, center_y),
                            'angle': obj_angle,
                            'timestamp': time.time(),
                        }
                        print(f"[INFO] 检测成功: {obj_label}, bbox=[{x1},{y1},{x2},{y2}], angle={obj_angle}°")
                    else:
                        self._det_result['detected'] = False
                        self._det_result['timestamp'] = time.time()
                        print("[INFO] 未检测到目标物体")

            except Exception as e:
                print(f"[ERROR] VLM工作线程异常: {e}")
                import traceback
                traceback.print_exc()

            time.sleep(self.detect_interval)

    def _get_cached_detection(self):
        """获取缓存的检测结果"""
        with self._det_lock:
            return dict(self._det_result)

    def _draw_overlay(self, frame, det):
        """在画面上绘制检测结果"""
        display = frame.copy()
        fs = self.font_scale
        ft = self.font_thickness
        
        if det['detected'] and det['bbox']:
            x1, y1, x2, y2 = det['bbox']
            cx, cy = det['center']
            angle = det['angle']
            label = det['label']
            
            # 绘制边界框
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), ft)
            
            # 绘制中心点
            cv2.circle(display, (cx, cy), max(3, int(5*fs)), (0, 0, 255), -1)
            
            # 绘制标签
            cv2.putText(display, label, (x1, y1 - int(10*fs)),
                       cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), ft)
            
            # 绘制角度箭头
            arrow_len = int(40 * fs)
            angle_rad = np.radians(angle)
            arrow_x = int(cx + arrow_len * np.cos(angle_rad))
            arrow_y = int(cx + arrow_len * np.sin(angle_rad))
            cv2.arrowedLine(display, (cx, cy), (arrow_x, arrow_y), (255, 0, 0), ft, tipLength=0.3)
            
            # 绘制垂直方向箭头
            perp_rad = angle_rad + np.pi / 2
            perp_x = int(cx + arrow_len * np.cos(perp_rad))
            perp_y = int(cy + arrow_len * np.sin(perp_rad))
            cv2.arrowedLine(display, (cx, cy), (perp_x, perp_y), (0, 255, 255), ft, tipLength=0.3)
            
            # 绘制信息文本
            info_texts = [
                f"TARGET: {self.target_object}",
                f"Object: {label}",
                f"Pixel: ({cx}, {cy})",
                f"Angle: {angle:.1f} deg",
                f"BBox: [{x1}, {y1}, {x2}, {y2}]",
            ]
            
            text_y_start = int(30 * fs)
            line_height = int(28 * fs)
            for i, text in enumerate(info_texts):
                color = (0, 255, 0) if i == 0 else (255, 255, 0)
                cv2.putText(display, text, (10, text_y_start + i * line_height),
                           cv2.FONT_HERSHEY_SIMPLEX, fs, color, ft)
        else:
            # 未检测到物体
            cv2.putText(display, f"Searching: {self.target_object}",
                       (10, int(30*fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), ft)
            cv2.putText(display, "Press 'q' to quit",
                       (10, int(60*fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), ft)
        
        # 显示检测间隔信息
        elapsed = time.time() - det['timestamp']
        status = f"Last detect: {elapsed:.1f}s ago" if elapsed < 10 else "Detecting..."
        cv2.putText(display, status, (10, display.shape[0] - int(20*fs)),
                   cv2.FONT_HERSHEY_SIMPLEX, fs, (200, 200, 200), ft)
        
        return display

    def cleanup(self):
        """清理资源"""
        print("\n[INFO] 清理资源...")
        self._stop_vlm_thread()
        if self.camera:
            self.camera.release()
        cv2.destroyAllWindows()

    def run(self):
        """运行实时检测"""
        print("\n" + "=" * 60)
        print("VLM实时识别程序")
        print("=" * 60)
        print(f"目标物体: {self.target_object}")
        print(f"摄像头: {self.camera_id} ({self.width}x{self.height})")
        print(f"检测间隔: {self.detect_interval}s")
        print("")
        print("操作说明:")
        print("  - 程序会在后台持续检测物体")
        print("  - 检测到物体时会显示绿色边界框")
        print("  - 按 'q' 或 ESC 键退出")
        print("=" * 60)
        
        window_name = f"VLM Detector - {self.target_object}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
        
        self._start_vlm_thread()
        
        try:
            while self.running:
                ret, frame = self.camera.read()
                if not ret:
                    print("[WARNING] 无法获取摄像头画面")
                    time.sleep(0.1)
                    continue
                
                # 缓存当前帧
                with self._frame_lock:
                    self._latest_frame = frame.copy()
                
                # 获取检测结果并绘制
                det = self._get_cached_detection()
                display = self._draw_overlay(frame, det)
                
                cv2.imshow(window_name, display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:  # q 或 ESC
                    print("\n[INFO] 用户退出")
                    self.running = False
                    break
                
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            print("\n[INFO] 程序被中断")
        finally:
            self.cleanup()
            print("\n[INFO] 程序结束")


def get_target_object():
    """交互式获取目标物体名称"""
    print("\n" + "=" * 60)
    print("VLM实时识别系统")
    print("=" * 60)
    print("\n请输入要检测的物体名称（英文）：")
    print("示例：")
    print("  - red cup")
    print("  - blue block")
    print("  - yellow bottle")
    print("  - black cube")
    print("  - wooden box")
    print("  - Green button under the tag activation")
    print("\n提示：描述越精确，识别效果越好")
    print("=" * 60)
    
    while True:
        target = input("\n目标物体: ").strip()
        if target:
            return target
        print("请输入有效的物体名称！")


def main():
    parser = argparse.ArgumentParser(description="VLM实时识别程序（普通摄像头版本）")
    parser.add_argument("--target", type=str, default=None,
                       help="目标物体名称（如果不提供，程序会询问）")
    parser.add_argument("--camera", type=int, default=0,
                       help="摄像头ID (默认: 0)")
    parser.add_argument("--interval", type=float, default=2.0,
                       help="VLM检测间隔(秒) (默认: 2.0)")
    parser.add_argument("--font-scale", type=float, default=0.5,
                       help="字体比例 (默认: 0.5)")
    
    args = parser.parse_args()
    
    if args.target:
        target_object = args.target
    else:
        target_object = get_target_object()
    
    print(f"\n目标物体: {target_object}")
    print(f"摄像头ID: {args.camera}")
    print("正在初始化...\n")
    
    detector = VLMRealtimeDetector(
        target_object=target_object,
        camera_id=args.camera,
        detect_interval=args.interval,
        font_scale=args.font_scale
    )
    
    detector.run()


if __name__ == "__main__":
    main()