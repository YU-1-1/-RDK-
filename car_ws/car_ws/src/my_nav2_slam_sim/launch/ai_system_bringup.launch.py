import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    ai_decision_ros_dir = get_package_share_directory('ai_decision_ros')
    ai_decision_web_dir = get_package_share_directory('ai_decision_web')
    
    api_key = LaunchConfiguration('api_key')
    backend = LaunchConfiguration('backend')
    camera_topic = LaunchConfiguration('camera_topic')
    relative_goal_topic = LaunchConfiguration('relative_goal_topic')
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    
    declare_api_key_cmd = DeclareLaunchArgument(
        'api_key',
        default_value='sk-46278726b1ec4c56bab7deaa0ce716a6',
        description='API key for LLM service')
    
    declare_backend_cmd = DeclareLaunchArgument(
        'backend',
        default_value='qwen',
        description='LLM backend (openai or qwen)')
    
    declare_camera_topic_cmd = DeclareLaunchArgument(
        'camera_topic',
        default_value='/camera/color/image_raw',
        description='Camera image topic')
    
    declare_relative_goal_topic_cmd = DeclareLaunchArgument(
        'relative_goal_topic',
        default_value='/relative_goal',
        description='Relative goal topic for Nav2 integration')
    
    declare_cmd_vel_topic_cmd = DeclareLaunchArgument(
        'cmd_vel_topic',
        default_value='/cmd_vel',
        description='Direct velocity command topic')
    
    ai_decision_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ai_decision_ros_dir, 'launch', 'ai_decision.launch.py')),
        launch_arguments={
            'api_key': api_key,
            'backend': backend,
            'camera_topic': camera_topic,
            'relative_goal_topic': relative_goal_topic,
            'cmd_vel_topic': cmd_vel_topic
        }.items())
    
    web_server_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ai_decision_web_dir, 'launch', 'web_server.launch.py')))
    
    relative_goal_node = Node(
        package='my_nav2_slam_sim',
        executable='relative_goal_node',
        name='relative_goal_node',
        output='screen')
    
    ld = LaunchDescription()
    ld.add_action(declare_api_key_cmd)
    ld.add_action(declare_backend_cmd)
    ld.add_action(declare_camera_topic_cmd)
    ld.add_action(declare_relative_goal_topic_cmd)
    ld.add_action(declare_cmd_vel_topic_cmd)
    ld.add_action(ai_decision_launch)
    ld.add_action(web_server_launch)
    ld.add_action(relative_goal_node)
    return ld
