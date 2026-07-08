# Source Generated with Decompyle++
# File: slam_nav_sim.launch.cpython-310.pyc (Python 3.10)

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

def generate_launch_description():
    bringup_dir = get_package_share_directory('nav2_bringup')
    launch_dir = os.path.join(bringup_dir, 'launch')
    namespace = LaunchConfiguration('namespace')
    use_namespace = LaunchConfiguration('use_namespace')
    use_sim_time = LaunchConfiguration('use_sim_time')
    params_file = LaunchConfiguration('params_file')
    autostart = LaunchConfiguration('autostart')
    use_composition = LaunchConfiguration('use_composition')
    use_respawn = LaunchConfiguration('use_respawn')
    rviz_config_file = LaunchConfiguration('rviz_config_file')
    use_simulator = LaunchConfiguration('use_simulator')
    use_robot_state_pub = LaunchConfiguration('use_robot_state_pub')
    use_rviz = LaunchConfiguration('use_rviz')
    headless = LaunchConfiguration('headless')
    world = LaunchConfiguration('world')
    pose = {
        'x': LaunchConfiguration('x_pose', '-2.00', **('default',)),
        'y': LaunchConfiguration('y_pose', '-0.50', **('default',)),
        'z': LaunchConfiguration('z_pose', '0.01', **('default',)),
        'R': LaunchConfiguration('roll', '0.00', **('default',)),
        'P': LaunchConfiguration('pitch', '0.00', **('default',)),
        'Y': LaunchConfiguration('yaw', '0.00', **('default',)) }
    robot_name = LaunchConfiguration('robot_name')
    robot_sdf = LaunchConfiguration('robot_sdf')
    remappings = [
        ('/tf', 'tf'),
        ('/tf_static', 'tf_static')]
    declare_namespace_cmd = DeclareLaunchArgument('namespace', '', 'Top-level namespace', **('default_value', 'description'))
    declare_use_namespace_cmd = DeclareLaunchArgument('use_namespace', 'false', 'Whether to apply a namespace to the navigation stack', **('default_value', 'description'))
    declare_use_sim_time_cmd = DeclareLaunchArgument('use_sim_time', 'true', 'Use simulation clock if true', **('default_value', 'description'))
    declare_params_file_cmd = DeclareLaunchArgument('params_file', os.path.join(bringup_dir, 'params', 'nav2_params.yaml'), 'Full path to the ROS2 parameters file to use for all launched nodes', **('default_value', 'description'))
    declare_autostart_cmd = DeclareLaunchArgument('autostart', 'true', 'Automatically startup the nav2 stack', **('default_value', 'description'))
    declare_use_composition_cmd = DeclareLaunchArgument('use_composition', 'True', 'Whether to use composed bringup', **('default_value', 'description'))
    declare_use_respawn_cmd = DeclareLaunchArgument('use_respawn', 'False', 'Whether to respawn if a node crashes. Applied when composition is disabled.', **('default_value', 'description'))
    declare_rviz_config_file_cmd = DeclareLaunchArgument('rviz_config_file', os.path.join(bringup_dir, 'rviz', 'nav2_default_view.rviz'), 'Full path to the RVIZ config file to use', **('default_value', 'description'))
    declare_use_simulator_cmd = DeclareLaunchArgument('use_simulator', 'True', 'Whether to start the simulator', **('default_value', 'description'))
    declare_use_robot_state_pub_cmd = DeclareLaunchArgument('use_robot_state_pub', 'True', 'Whether to start the robot state publisher', **('default_value', 'description'))
    declare_use_rviz_cmd = DeclareLaunchArgument('use_rviz', 'True', 'Whether to start RVIZ', **('default_value', 'description'))
    declare_simulator_cmd = DeclareLaunchArgument('headless', 'True', 'Whether to execute gzclient', **('default_value', 'description'))
    declare_world_cmd = DeclareLaunchArgument('world', os.path.join(get_package_share_directory('my_nav2_slam_sim'), 'worlds', 'two_room_hall.world'), 'Full path to world model file to load', **('default_value', 'description'))
    declare_robot_name_cmd = DeclareLaunchArgument('robot_name', 'turtlebot3_waffle', 'name of the robot', **('default_value', 'description'))
    declare_robot_sdf_cmd = DeclareLaunchArgument('robot_sdf', os.path.join(bringup_dir, 'worlds', 'waffle.model'), 'Full path to robot sdf file to spawn the robot in gazebo', **('default_value', 'description'))
    start_gazebo_server_cmd = ExecuteProcess(IfCondition(use_simulator), [
        'gzserver',
        '-s',
        'libgazebo_ros_init.so',
        '-s',
        'libgazebo_ros_factory.so',
        world], [
        launch_dir], 'screen', **('condition', 'cmd', 'cwd', 'output'))
    start_gazebo_client_cmd = ExecuteProcess(IfCondition(PythonExpression([
        use_simulator,
        ' and not ',
        headless])), [
        'gzclient'], [
        launch_dir], 'screen', **('condition', 'cmd', 'cwd', 'output'))
    urdf = os.path.join(bringup_dir, 'urdf', 'turtlebot3_waffle.urdf')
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
    start_gazebo_spawner_cmd = Node('gazebo_ros', 'spawn_entity.py', 'screen', [
        '-entity',
        robot_name,
        '-file',
        robot_sdf,
        '-robot_namespace',
        namespace,
        '-x',
        pose['x'],
        '-y',
        pose['y'],
        '-z',
        pose['z'],
        '-R',
        pose['R'],
        '-P',
        pose['P'],
        '-Y',
        pose['Y']], **('package', 'executable', 'output', 'arguments'))
    rviz_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, 'rviz_launch.py')), IfCondition(use_rviz), {
        'namespace': namespace,
        'use_namespace': use_namespace,
        'rviz_config': rviz_config_file }.items(), **('condition', 'launch_arguments'))
    bringup_cmd = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, 'bringup_launch.py')), {
        'namespace': namespace,
        'use_namespace': use_namespace,
        'slam': 'True',
        'map': '',
        'use_sim_time': use_sim_time,
        'params_file': params_file,
        'autostart': autostart,
        'use_composition': use_composition,
        'use_respawn': use_respawn }.items(), **('launch_arguments',))
    ld = LaunchDescription()
    ld.add_action(declare_namespace_cmd)
    ld.add_action(declare_use_namespace_cmd)
    ld.add_action(declare_use_sim_time_cmd)
    ld.add_action(declare_params_file_cmd)
    ld.add_action(declare_autostart_cmd)
    ld.add_action(declare_use_composition_cmd)
    ld.add_action(declare_use_respawn_cmd)
    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_use_simulator_cmd)
    ld.add_action(declare_use_robot_state_pub_cmd)
    ld.add_action(declare_use_rviz_cmd)
    ld.add_action(declare_simulator_cmd)
    ld.add_action(declare_world_cmd)
    ld.add_action(declare_robot_name_cmd)
    ld.add_action(declare_robot_sdf_cmd)
    ld.add_action(start_gazebo_server_cmd)
    ld.add_action(start_gazebo_client_cmd)
    ld.add_action(start_gazebo_spawner_cmd)
    ld.add_action(start_robot_state_publisher_cmd)
    ld.add_action(rviz_cmd)
    ld.add_action(bringup_cmd)
    return ld

