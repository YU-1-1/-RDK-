# YoloDetections.msg
# Array of YOLO detection results

std_msgs/Header header
YoloDetection[] detections
int32 total_detections
float32 inference_time_ms
