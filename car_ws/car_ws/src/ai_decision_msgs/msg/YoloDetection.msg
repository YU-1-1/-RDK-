# YoloDetection.msg
# Single YOLO detection result with 3D position

std_msgs/Header header

# 2D bounding box
float32 bbox_center_x
float32 bbox_center_y
float32 bbox_width
float32 bbox_height

# Object classification
string class_name
int32 class_id
float32 confidence

# 3D position in camera frame
float32 position_x
float32 position_y
float32 position_z
bool has_3d_position

# 3D position in map frame (after TF transform)
float32 map_x
float32 map_y
float32 map_z
bool has_map_position
