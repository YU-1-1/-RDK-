# Source Generated with Decompyle++
# File: t265_d435_cameras.launch.cpython-310.pyc (Python 3.10)

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def launch_setup(context, *args, **kwargs):
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    t265_params = {
        'camera_name': 't265',
        'device_type': 't265',
        'serial_no': '952322110256',
        'enable_pose': True,
        'pose_fps': 200,
        'enable_fisheye1': False,
        'enable_fisheye2': False,
        'enable_accel': True,
        'enable_gyro': True,
        'unite_imu_method': 2,
        'publish_odom_tf': True,
        'publish_tf': True,
        'base_frame_id': 'base_link',
        'tf_publish_rate': 0 }
    d435_params = {
        'camera_name': 'camera',
        'device_type': 'd435',
        'serial_no': '136522070687',
        'enable_depth': True,
        'enable_color': True,
        'enable_infra1': False,
        'enable_infra2': False,
        'depth_module.profile': '640,480,30',
        'rgb_camera.profile': '640,480,30',
        'align_depth.enable': True,
        'publish_tf': False,
        'tf_publish_rate': 0 }
    t265_node = Node('realsense2_camera', 'realsense2_camera_node', 't265_camera', 't265', [
        t265_params], 'screen', [
        '--ros-args',
        '--log-level',
        'info'], True, **('package', 'executable', 'name', 'namespace', 'parameters', 'output', 'arguments', 'emulate_tty'))
    d435_node = Node('realsense2_camera', 'realsense2_camera_node', 'd435_camera', 'camera', [
        d435_params], 'screen', [
        '--ros-args',
        '--log-level',
        'info'], True, **('package', 'executable', 'name', 'namespace', 'parameters', 'output', 'arguments', 'emulate_tty'))
    t265_to_base_tf_cmd = Node('tf2_ros', 'static_transform_publisher', 't265_to_base_tf_publisher', [
        '--x',
        '0.12',
        '--y',
        '0.04',
        '--z',
        '0.252',
        '--roll',
        '0.0',
        '--pitch',
        '0.0',
        '--yaw',
        '0.0',
        '--frame-id',
        'base_link',
        '--child-frame-id',
        't265_link'], **('package', 'executable', 'name', 'arguments'))
    d435_to_base_tf_cmd = Node('tf2_ros', 'static_transform_publisher', 'd435_to_base_tf_publisher', [
        '--x',
        '0.12',
        '--y',
        '0.06',
        '--z',
        '0.28',
        '--roll',
        '0.0',
        '--pitch',
        '0.0',
        '--yaw',
        '0.0',
        '--frame-id',
        'base_link',
        '--child-frame-id',
        'camera_link'], **('package', 'executable', 'name', 'arguments'))
    camera_optical_frame_tf_cmd = Node('tf2_ros', 'static_transform_publisher', 'camera_optical_frame_tf_publisher', [
        '--x',
        '0.0',
        '--y',
        '0.0',
        '--z',
        '0.0',
        '--roll',
        '-1.5708',
        '--pitch',
        '0.0',
        '--yaw',
        '-1.5708',
        '--frame-id',
        'camera_link',
        '--child-frame-id',
        'camera_color_optical_frame'], **('package', 'executable', 'name', 'arguments'))
    return [
        t265_node,
        d435_node,
        t265_to_base_tf_cmd,
        d435_to_base_tf_cmd,
        camera_optical_frame_tf_cmd]


def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(launch_setup, **('function',))])

