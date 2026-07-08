from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_topic',
            default_value='/camera/image_raw',
            description='Camera image topic'
        ),
        DeclareLaunchArgument(
            'relative_goal_topic',
            default_value='/relative_goal',
            description='Relative goal topic for Nav2 integration'
        ),
        DeclareLaunchArgument(
            'cmd_vel_topic',
            default_value='/cmd_vel',
            description='Direct velocity command topic'
        ),
        DeclareLaunchArgument(
            'backend',
            default_value='qwen',
            description='LLM backend (openai or qwen)'
        ),
        DeclareLaunchArgument(
            'api_key',
            default_value='',
            description='API key for LLM service'
        ),
        
        Node(
            package='ai_decision_ros',
            executable='decision_node',
            name='ai_decision_node',
            output='screen',
            parameters=[{
                'camera_topic': LaunchConfiguration('camera_topic'),
                'relative_goal_topic': LaunchConfiguration('relative_goal_topic'),
                'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
                'backend': LaunchConfiguration('backend'),
                'api_key': LaunchConfiguration('api_key'),
            }]
        ),
    ])
