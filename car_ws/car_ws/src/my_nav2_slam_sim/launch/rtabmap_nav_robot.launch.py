Unsupported opcode: MAP_ADD (188)
# Source Generated with Decompyle++
# File: rtabmap_nav_robot.launch.cpython-310.pyc (Python 3.10)

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

def launch_setup(context, *args, **kwargs):
    bringup_dir = get_package_share_directory('nav2_bringup')
    launch_dir = os.path.join(bringup_dir, 'launch')
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    chassis_pkg = get_package_share_directory('turn_on_dlrobot_robot')
    namespace = LaunchConfiguration('namespace')
    use_namespace = LaunchConfiguration('use_namespace')
    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    use_respawn = LaunchConfiguration('use_respawn')
    params_file = os.path.join(pkg_dir, 'params', 'nav2_rtabmap_params_robot.yaml')
    urdf_file = os.path.join(chassis_pkg, 'urdf', 'dlrobot_robot.urdf')
    with open(urdf_file, 'r') as infp:
        robot_description = infp.read()
        None(None, None, None)
    with None:
        if not None:
            pass
    nav2_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, 'navigation_launch.py')), {
        'namespace': namespace,
        'use_sim_time': use_sim_time,
        'autostart': autostart,
        'params_file': params_file,
        'use_composition': 'False',
        'use_respawn': use_respawn }.items(), **('launch_arguments',))
    stereo_odometry_params = [
        {
            'frame_id': 'camera_link',
            'subscribe_stereo': True,
            'use_sim_time': False,
            'odom_frame_id': 'odom',
            'publish_tf': False,
            'approx_sync': False,
            'queue_size': 30 }]
# WARNING: Decompyle incomplete


def generate_launch_description():
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    declare_namespace_cmd = DeclareLaunchArgument('namespace', '', 'Top-level namespace', **('default_value', 'description'))
    declare_use_namespace_cmd = DeclareLaunchArgument('use_namespace', 'false', 'Whether to apply a namespace to the navigation stack', **('default_value', 'description'))
    declare_use_sim_time_cmd = DeclareLaunchArgument('use_sim_time', 'false', 'Use simulation clock if true', **('default_value', 'description'))
    declare_autostart_cmd = DeclareLaunchArgument('autostart', 'true', 'Automatically startup the nav2 stack', **('default_value', 'description'))
    declare_use_respawn_cmd = DeclareLaunchArgument('use_respawn', 'False', 'Whether to respawn if a node crashes. Applied when composition is disabled.', **('default_value', 'description'))
    ld = LaunchDescription()
    ld.add_action(declare_namespace_cmd)
    ld.add_action(declare_use_namespace_cmd)
    ld.add_action(declare_use_sim_time_cmd)
    ld.add_action(declare_autostart_cmd)
    ld.add_action(declare_use_respawn_cmd)
    ld.add_action(OpaqueFunction(launch_setup, **('function',)))
    return ld

