import cv2
import numpy as np
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import os

from utils.logger import GraspLogger


@dataclass
class DetectedObject:
    class_id: int
    class_name: str
    confidence: float
    bbox: np.ndarray
    center: np.ndarray
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox.tolist(),
            "center": self.center.tolist()
        }


class YOLODetector:
    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush"
    ]
    
    GRASPABLE_OBJECTS = [
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "potted plant", "book",
        "vase", "scissors", "teddy bear", "toothbrush", "cell phone",
        "remote", "keyboard", "mouse"
    ]
    
    def __init__(self,
                 model_name: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.45,
                 logger: Optional[GraspLogger] = None):
        
        self.logger = logger or GraspLogger()
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        
        self.model = None
        self._load_model()
    
    def _load_model(self):
        try:
            from ultralytics import YOLO
            
            model_path = self._get_model_path()
            
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                self.logger.info(f"YOLO模型已加载: {model_path}")
            else:
                self.logger.info(f"下载YOLO模型: {self.model_name}")
                self.model = YOLO(self.model_name)
                self.logger.info(f"YOLO模型已下载并加载: {self.model_name}")
            
        except ImportError:
            self.logger.error("ultralytics库未安装，请运行: pip install ultralytics")
            raise
        except Exception as e:
            self.logger.error(f"加载YOLO模型失败: {e}")
            raise
    
    def _get_model_path(self) -> str:
        home_dir = os.path.expanduser("~")
        model_dir = os.path.join(home_dir, ".cache", "yolo_models")
        os.makedirs(model_dir, exist_ok=True)
        return os.path.join(model_dir, self.model_name)
    
    def detect(self, 
               image: np.ndarray, 
               target_classes: Optional[List[str]] = None,
               draw: bool = True) -> List[DetectedObject]:
        
        if self.model is None:
            self.logger.error("模型未加载")
            return []
        
        try:
            results = self.model(image, conf=self.confidence_threshold, verbose=False)
            
            detected_objects = []
            
            for result in results:
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    box = boxes.xyxy[i].cpu().numpy()
                    conf = boxes.conf[i].cpu().numpy()
                    cls = boxes.cls[i].cpu().numpy()
                    
                    class_id = int(cls[0])
                    class_name = self.COCO_CLASSES[class_id]
                    
                    if target_classes and class_name not in target_classes:
                        continue
                    
                    x1, y1, x2, y2 = box
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    detected_obj = DetectedObject(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=float(conf[0]),
                        bbox=box,
                        center=np.array([center_x, center_y])
                    )
                    
                    detected_objects.append(detected_obj)
            
            if draw:
                self._draw_detections(image, detected_objects)
            
            return detected_objects
            
        except Exception as e:
            self.logger.error(f"检测失败: {e}")
            return []
    
    def _draw_detections(self, image: np.ndarray, detections: List[DetectedObject]):
        for det in detections:
            x1, y1, x2, y2 = det.bbox.astype(int)
            
            color = (0, 255, 0) if det.class_name in self.GRASPABLE_OBJECTS else (255, 165, 0)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            center = det.center.astype(int)
            cv2.circle(image, tuple(center), 5, (0, 0, 255), -1)
            
            label = f"{det.class_name}: {det.confidence:.2f}"
            cv2.putText(image, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def get_graspable_objects(self, detections: List[DetectedObject]) -> List[DetectedObject]:
        return [det for det in detections if det.class_name in self.GRASPABLE_OBJECTS]
    
    def filter_by_class(self, 
                        detections: List[DetectedObject], 
                        class_names: List[str]) -> List[DetectedObject]:
        return [det for det in detections if det.class_name in class_names]
    
    @staticmethod
    def download_model(model_name: str = "yolov8n.pt"):
        try:
            from ultralytics import YOLO
            print(f"下载YOLO模型: {model_name}")
            model = YOLO(model_name)
            print(f"模型下载完成: {model_name}")
            print(f"可用类别: {len(YOLODetector.COCO_CLASSES)} 个")
            print(f"可抓取物体: {len(YOLODetector.GRASPABLE_OBJECTS)} 个")
            return True
        except Exception as e:
            print(f"下载失败: {e}")
            return False


def test_yolo_detector():
    print("测试YOLO检测器...")
    
    try:
        detector = YOLODetector(model_name="yolov8n.pt", confidence_threshold=0.5)
        
        print(f"\n可抓取物体列表 ({len(detector.GRASPABLE_OBJECTS)} 个):")
        for i, obj in enumerate(detector.GRASPABLE_OBJECTS, 1):
            print(f"  {i}. {obj}")
        
        print("\n按 'q' 键退出...")
        
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detections = detector.detect(frame, draw=True)
            
            graspable = detector.get_graspable_objects(detections)
            
            cv2.putText(frame, f"Total: {len(detections)} | Graspable: {len(graspable)}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("YOLO Detection", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"测试失败: {e}")


if __name__ == "__main__":
    test_yolo_detector()
