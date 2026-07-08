# Source Generated with Decompyle++
# File: rtabmap_nav_real_rgbd.launch.cpython-310.pyc (Python 3.10)

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def launch_setup(context, *args, **kwargs):
    bringup_dir = get_package_share_directory('nav2_bringup')
    launch_dir = os.path.join(bringup_dir, 'launch')
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    turn_on_dlrobot_dir = get_package_share_directory('turn_on_dlrobot_robot')
    namespace = LaunchConfiguration('namespace')
    use_namespace = LaunchConfiguration('use_namespace')
    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    use_composition = LaunchConfiguration('use_composition')
    use_respawn = LaunchConfiguration('use_respawn')
    rviz_config_file = LaunchConfiguration('rviz_config_file')
    use_robot_state_pub = LaunchConfiguration('use_robot_state_pub')
    use_rviz = LaunchConfiguration('use_rviz')
    use_dlrobot = LaunchConfiguration('use_dlrobot')
    use_realsense = LaunchConfiguration('use_realsense')
    profile = LaunchConfiguration('profile').perform(context)
    params_file = os.path.join(pkg_dir, 'params', 'nav2_rtabmap_rgbd_params.yaml')
    if profile == 'high':
        rtabmap_launch = os.path.join(pkg_dir, 'launch', 'rtabmap_rgbd_real_high.launch.py')
    else:
        rtabmap_launch = os.path.join(pkg_dir, 'launch', 'rtabmap_rgbd_real_low.launch.py')
    remappings = [
        ('/tf', 'tf'),
        ('/tf_static', 'tf_static')]
    nav2_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, 'navigation_launch.py')), {
        'namespace': namespace,
        'use_sim_time': use_sim_time,
        'autostart': autostart,
        'params_file': params_file,
        'use_composition': 'False',
        'use_respawn': use_respawn }.items(), **('launch_arguments',))
    urdf = os.path.join(turn_on_dlrobot_dir, 'urdf', 'dlrobot_robot.urdf')
    with open(urdf, 'r') as infp:
        robot_description = infp.read()
        None(None, None, None)
    with None:
        if not None:
            pass
    start_robot_state_publisher_cmd = Node(IfCondition(use_robot_state_pub), 'robot_state_publisher', 'robot_state_publisher', 'robot_state_publisher', namespace, 'screen', [
        {
            'use_sim_time': use_sim_time,
            'robot_description': robot_description }], remappings, **('condition', 'package', 'executable', 'name', 'namespace', 'output', 'parameters', 'remappings'))
    start_dlrobot_robot_cmd = Node(IfCondition(use_dlrobot), 'turn_on_dlrobot_robot', 'dlrobot_robot_node', 'dlrobot_robot', 'screen', [
        {
            'use_sim_time': use_sim_time,
            'usart_port_name': '/dev/ttyACM0',
            'serial_baud_rate': 115200,
            'robot_frame_id': 'base_footprint',
            'odom_frame_id': 'odom',
            'cmd_vel': 'cmd_vel',
            'akm_cmd_vel': 'none',
            'product_number': 0 }], **('condition', 'package', 'executable', 'name', 'output', 'parameters'))
    imu_filter_cmd = Node(IfCondition(use_dlrobot), 'imu_filter_madgwick', 'imu_filter_madgwick_node', 'imu_filter_madgwick', 'screen', [
        {
            'use_sim_time': use_sim_time,
            'use_mag': False,
            'world_frame': 'enu',
            'publish_tf': False }], [
        ('imu/data_raw', '/mobile_base/sensors/imu_data'),
        ('imu/data', '/imu/data')], **('condition', 'package', 'executable', 'name', 'output', 'parameters', 'remappings'))
    realsense_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource([
        os.path.join(get_package_share_directory('realsense2_camera'), 'launch'),
        '/rs_launch.py']), IfCondition(use_realsense), {
        'enable_gyro': 'true',
        'enable_accel': 'true',
        'unite_imu_method': '2',
        'align_depth.enable': 'true',
        'enable_sync': 'true',
        'rgb_camera.profile': '640x480x30',
        'depth_module.profile': '640x480x30' }.items(), **('condition', 'launch_arguments'))
    rviz_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, 'rviz_launch.py')), IfCondition(use_rviz), {
        'namespace': namespace,
        'use_namespace': use_namespace,
        'rviz_config': rviz_config_file }.items(), **('condition', 'launch_arguments'))
    rtabmap_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource(rtabmap_launch), {
        'use_sim_time': use_sim_time }.items(), **('launch_arguments',))
    return [
        start_robot_state_publisher_cmd,
        start_dlrobot_robot_cmd,
        imu_filter_cmd,
        realsense_cmd,
        rtabmap_cmd,
        rviz_cmd,
        nav2_cmd]


def generate_launch_description():
    bringup_dir = get_package_share_directory('nav2_bringup')
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    turn_on_dlrobot_dir = get_package_share_directory('turn_on_dlrobot_robot')
    declare_namespace_cmd = DeclareLaunchArgument('namespace', '', 'Top-level namespace', **('default_value', 'description'))
    declare_use_namespace_cmd = DeclareLaunchArgument('use_namespace', 'false', 'Whether to apply a namespace to the navigation stack', **('default_value', 'description'))
    declare_use_sim_time_cmd = DeclareLaunchArgument('use_sim_time', 'false', 'Use simulation clock if true', **('default_value', 'description'))
    declare_autostart_cmd = DeclareLaunchArgument('autostart', 'true', 'Automatically startup the nav2 stack', **('default_value', 'description'))
    declare_use_composition_cmd = DeclareLaunchArgument('use_composition', 'True', 'Whether to use composed bringup', **('default_value', 'description'))
    declare_use_respawn_cmd = DeclareLaunchArgument('use_respawn', 'False', 'Whether to respawn if a node crashes. Applied when composition is disabled.', **('default_value', 'description'))
    declare_rviz_config_file_cmd = DeclareLaunchArgument('rviz_config_file', os.path.join(pkg_dir, 'config', 'rtabmap_viz.rviz'), 'Full path to the RVIZ config file to use', **('default_value', 'description'))
    declare_use_robot_state_pub_cmd = DeclareLaunchArgument('use_robot_state_pub', 'True', 'Whether to start the robot state publisher', **('default_value', 'description'))
    declare_use_rviz_cmd = DeclareLaunchArgument('use_rviz', 'True', 'Whether to start RVIZ', **('default_value', 'description'))
    declare_use_dlrobot_cmd = DeclareLaunchArgument('use_dlrobot', 'True', 'Whether to start DLRobot robot driver (for IMU data)', **('default_value', 'description'))
    declare_use_realsense_cmd = DeclareLaunchArgument('use_realsense', 'True', 'Whether to start RealSense camera', **('default_value', 'description'))
    declare_profile_cmd = DeclareLaunchArgument('profile', 'low', [
        'low',
        'high'], 'Performance profile: low (testing), high (presentation)', **('default_value', 'choices', 'description'))
    ld = LaunchDescription()
    ld.add_action(declare_namespace_cmd)
    ld.add_action(declare_use_namespace_cmd)
    ld.add_action(declare_use_sim_time_cmd)
    ld.add_action(declare_autostart_cmd)
    ld.add_action(declare_use_composition_cmd)
    ld.add_action(declare_use_respawn_cmd)
    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_use_robot_state_pub_cmd)
    ld.add_action(declare_use_rviz_cmd)
    ld.add_action(declare_use_dlrobot_cmd)
    ld.add_action(declare_use_realsense_cmd)
    ld.add_action(declare_profile_cmd)
    ld.add_action(OpaqueFunction(launch_setup, **('function',)))
    return ld

