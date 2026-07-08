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
        'publish_tf': False,
        'odom_frame_id': 'odom_frame',
        'base_frame_id': 't265_pose_frame',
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
    t265_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='t265_camera',
        namespace='t265',
        parameters=[t265_params],
        output='screen',
        arguments=['--ros-args', '--log-level', 'info'],
        emulate_tty=True)
    d435_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='d435_camera',
        namespace='camera',
        parameters=[d435_params],
        output='screen',
        arguments=['--ros-args', '--log-level', 'info'],
        emulate_tty=True)
    t265_to_base_tf_cmd = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='t265_to_base_tf_publisher',
        arguments=['--x', '-0.12', '--y', '0.04', '--z', '-0.252',
                   '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
                   '--frame-id', 't265_pose_frame', '--child-frame-id', 'base_link'])
    base_to_camera_tf_cmd = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_to_camera_tf_publisher',
        arguments=['--x', '0.12', '--y', '0.06', '--z', '0.28',
                   '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
                   '--frame-id', 'base_link', '--child-frame-id', 'camera_link'])
    camera_optical_frame_tf_cmd = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_optical_frame_tf_publisher',
        arguments=['--x', '0.0', '--y', '0.0', '--z', '0.0',
                   '--roll', '-1.5708', '--pitch', '0.0', '--yaw', '-1.5708',
                   '--frame-id', 'camera_link', '--child-frame-id', 'camera_color_optical_frame'])
    return [
        t265_node,
        d435_node,
        t265_to_base_tf_cmd,
        base_to_camera_tf_cmd,
        camera_optical_frame_tf_cmd]

def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(function=launch_setup)])
