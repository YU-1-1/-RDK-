#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg_dir = get_package_share_directory('ai_decision_ros')
    
    declare_model_path_cmd = DeclareLaunchArgument(
        'model_path',
        default_value='',
        description='Path to YOLO ONNX model file'
    )
    
    declare_rgb_topic_cmd = DeclareLaunchArgument(
        'rgb_topic',
        default_value='/camera/image_raw',
        description='RGB image topic'
    )
    
    declare_depth_topic_cmd = DeclareLaunchArgument(
        'depth_topic',
        default_value='/camera/depth/image_raw',
        description='Depth image topic'
    )
    
    declare_camera_info_topic_cmd = DeclareLaunchArgument(
        'camera_info_topic',
        default_value='/camera/camera_info',
        description='Camera info topic'
    )
    
    declare_confidence_threshold_cmd = DeclareLaunchArgument(
        'confidence_threshold',
        default_value='0.5',
        description='YOLO confidence threshold'
    )
    
    yolo_detection_node = Node(
        package='ai_decision_ros',
        executable='yolo_detection_node',
        name='yolo_detection_node',
        output='screen',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'rgb_topic': LaunchConfiguration('rgb_topic'),
            'depth_topic': LaunchConfiguration('depth_topic'),
            'camera_info_topic': LaunchConfiguration('camera_info_topic'),
            'confidence_threshold': LaunchConfiguration('confidence_threshold'),
            'input_width': 640,
            'input_height': 640,
            'nms_threshold': 0.45,
            'camera_horizontal_fov': 1.047,
            'camera_vertical_fov': 0.785,
            'camera_near_plane': 0.1,
            'camera_far_plane': 5.0
        }]
    )
    
    return LaunchDescription([
        declare_model_path_cmd,
        declare_rgb_topic_cmd,
        declare_depth_topic_cmd,
        declare_camera_info_topic_cmd,
        declare_confidence_threshold_cmd,
        yolo_detection_node
    ])
