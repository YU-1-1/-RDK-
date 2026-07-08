Unsupported opcode: MAP_ADD (188)
# Source Generated with Decompyle++
# File: rtabmap_rgbd_real_high.launch.cpython-310.pyc (Python 3.10)

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def launch_setup(context = None, *args, **kwargs):
    use_sim_time = LaunchConfiguration('use_sim_time')
    localization = LaunchConfiguration('localization').perform(context)
    if not localization == 'true':
        pass
    localization = localization == 'True'
    shared_parameters = {
        'use_sim_time': use_sim_time,
        'frame_id': 'base_footprint',
        'qos': 1,
        'approx_sync': True,
        'wait_for_transform': 0.2 }
# WARNING: Decompyle incomplete


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', 'false', 'Use simulated clock.', **('default_value', 'description')),
        DeclareLaunchArgument('localization', 'false', 'Localization mode.', **('default_value', 'description')),
        OpaqueFunction(launch_setup, **('function',))])

