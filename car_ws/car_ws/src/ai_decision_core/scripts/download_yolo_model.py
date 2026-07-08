#!/usr/bin/env python3
"""
Download YOLOv8 ONNX model for CPU inference
"""

import os
import urllib.request
import sys

def download_yolov8_model(model_name="yolov8n", output_dir="models"):
    """
    Download YOLOv8 ONNX model from Ultralytics
    
    Args:
        model_name: Model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        output_dir: Directory to save the model
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, f"{model_name}.onnx")
    
    if os.path.exists(output_path):
        print(f"✓ Model already exists: {output_path}")
        return output_path
    
    url = f"https://github.com/ultralytics/assets/releases/download/v8.1.0/{model_name}.onnx"
    
    print(f"Downloading {model_name}.onnx from Ultralytics...")
    print(f"URL: {url}")
    print(f"Output: {output_path}")
    
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"✓ Download complete: {output_path}")
        print(f"  Model size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
        return output_path
    except Exception as e:
        print(f"✗ Download failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download YOLOv8 ONNX model")
    parser.add_argument(
        "--model", 
        default="yolov8n",
        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
        help="YOLOv8 model variant (default: yolov8n - nano, fastest for CPU)"
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Output directory for the model (default: models)"
    )
    
    args = parser.parse_args()
    
    model_path = download_yolov8_model(args.model, args.output_dir)
    print(f"\nModel ready for use: {model_path}")
    print("\nTo use in your code:")
    print(f'  YoloInferenceEngine engine({{"{model_path}", 640, 640, 0.5f, 0.45f, 80, false}});')
