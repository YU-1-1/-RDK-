Unsupported opcode: MAP_ADD (188)
# Source Generated with Decompyle++
# File: rtabmap_test.launch.cpython-310.pyc (Python 3.10)

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def launch_setup(context, *args, **kwargs):
    pass
# WARNING: Decompyle incomplete


def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(launch_setup, **('function',))])

