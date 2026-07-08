from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.conditions import UnlessCondition
import launch_ros.actions


def generate_launch_description():
    return LaunchDescription([
        launch_ros.actions.Node(
            package='turn_on_dlrobot_robot',
            executable='dlrobot_robot_node',
            parameters=[{
                'usart_port_name': '/dev/ttyACM_chassis',
                'serial_baud_rate': 115200,
                'robot_frame_id': 'base_link',
                'odom_frame_id': 'odom_frame',
                'cmd_vel': 'cmd_vel',
                'akm_cmd_vel': 'none',
                'product_number': 0
            }]
        )
    ])
