import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition  # 正确导入位置


def launch_setup(context, *args, **kwargs):
    bringup_dir = get_package_share_directory('nav2_bringup')
    launch_dir = os.path.join(bringup_dir, 'launch')
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    chassis_pkg = get_package_share_directory('turn_on_dlrobot_robot')
    
    # 获取参数的值
    use_rtabmap_viz = LaunchConfiguration('use_rtabmap_viz').perform(context)  # 转换为字符串
    use_rviz = LaunchConfiguration('use_rviz').perform(context)
    namespace = LaunchConfiguration('namespace')
    use_namespace = LaunchConfiguration('use_namespace')
    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    use_respawn = LaunchConfiguration('use_respawn')
    
    params_file = os.path.join(pkg_dir, 'params', 'nav2_rtabmap_params_robot.yaml')
    urdf_file = os.path.join(chassis_pkg, 'urdf', 'dlrobot_robot.urdf')
    
    with open(urdf_file, 'r') as infhp:
        robot_description = infhp.read()
    
    nav2_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(launch_dir, 'navigation_launch.py')),
        launch_arguments={'namespace': namespace,
                          'use_sim_time': use_sim_time,
                          'autostart': autostart,
                          'params_file': params_file,
                          'use_composition': 'False',
                          'use_respawn': use_respawn}.items())
    
    rtabmap_slam_params = [{
        'frame_id': 'camera_link',
        'subscribe_rgbd': False,
        'subscribe_depth': True,
        'subscribe_odom': True,
        'subscribe_odom_info': False,
        'approx_sync': True,
        'approx_sync_max_interval': 0.08,
        'topic_queue_size': 30,
        'sync_queue_size': 10,
        'Vis/MaxFeatures': '1000',
        'odom_frame_id': 'odom_frame',
        'odom_topic': '/t265/pose/sample',
        'map_frame_id': 'map',
        'base_frame_id': 'base_link',
        'publish_tf': True,
        'Rtabmap/DetectionRate': '5.0',
        'Rtabmap/TimeThr': '0',
        'RGBD/OptimizeMaxError': '0.0',
        'RGBD/NeighborLinkRefining': 'true',
        'Reg/Strategy': '0',
        'qos': 0,
        
        'Grid/RayTracing': 'true',
        'Grid/3D': 'false',
        'Grid/RangeMax': '8.0',
        'Grid/CellSize': '0.1',
        'Grid/FromDepth': 'false',
        'Grid/ClusterRadius': '0.1',
        'Grid/MinClusterSize': '3',
        
        'Grid/MaxObstacleHeight': '2.0',
        'Grid/MinGroundHeight': '-0.5',
        'Grid/MaxGroundHeight': '0.15',
        
        'Grid/FlatObstacleDetected': 'true',
    }]
    
    rgbd_remappings = [
        ('rgb/image', '/camera/color/image_raw'),
        ('rgb/camera_info', '/camera/color/camera_info'),
        ('depth/image', '/camera/depth/image_rect_raw'),
        ('odom', '/t265/pose/sample'),
    ]
    
    robot_state_publisher_cmd = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': False,
                     'robot_description': robot_description}],
    )

    # 底盘驱动节点 - 订阅 cmd_vel 并控制电机
    dlrobot_robot_cmd = Node(
        package='turn_on_dlrobot_robot',
        executable='dlrobot_robot_node',
        name='dlrobot_robot',
        output='screen',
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

    rtabmap_slam_cmd = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        output='screen',
        parameters=rtabmap_slam_params,
        remappings=rgbd_remappings,
        arguments=['-d'])
    
    rtabmap_viz_params = [{
        'frame_id': 'camera_link',
        'subscribe_rgbd': True,  # 改为 false，因为你不是用 rgbd 话题
        'subscribe_depth': True,
        'subscribe_odom_info': False,
        'approx_sync': True,  # 改为 true
        'approx_sync_max_interval': 0.08,  # 与 rtabmap 一致
        'topic_queue_size': 5,
        'sync_queue_size': 3,
        'odom_frame_id': 'odom_frame',
        'map_frame_id': 'map',
        'base_frame_id': 'base_link',
        'qos': 0,
        # 显示相关参数
        'cloud_decimation': 4,
        'cloud_max_depth': 4.0,
        'cloud_min_depth': 0.0,
        'cloud_voxel_size': 0.01,
        'cloud_from_scan': False,
        'node_filtering_angle': 30.0,
        'node_filtering_radius': 0.0,
        'download_graph': False,
        'download_map': False,
    }]

    rtabmap_viz_cmd = Node(
        package='rtabmap_viz',
        executable='rtabmap_viz',
        name='rtabmap_viz',
        output='screen',
        parameters=rtabmap_viz_params,
        remappings=rgbd_remappings,
        condition=IfCondition(str(use_rtabmap_viz == 'true').lower()))

    rviz_config_file = os.path.join(pkg_dir, 'config', 'rtabmap_viz.rviz')
    
    rviz_cmd = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen',
        condition=IfCondition(str(use_rviz == 'true').lower()))

    # 只返回无条件启动的节点
    nodes_to_return = [
        robot_state_publisher_cmd,
        dlrobot_robot_cmd,
        rtabmap_slam_cmd,
        nav2_cmd,
    ]
    
    # 根据条件添加可选节点
    if use_rtabmap_viz == 'true':
        nodes_to_return.append(rtabmap_viz_cmd)
    
    if use_rviz == 'true':
        nodes_to_return.append(rviz_cmd)
    
    return nodes_to_return


def generate_launch_description():
    pkg_dir = get_package_share_directory('my_nav2_slam_sim')
    
    declare_namespace_cmd = DeclareLaunchArgument(
        'namespace',
        default_value='',
        description='Top-level namespace')
    
    declare_use_namespace_cmd = DeclareLaunchArgument(
        'use_namespace',
        default_value='false',
        description='Whether to apply a namespace to the navigation stack')
    
    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation clock if true')

    declare_autostart_cmd = DeclareLaunchArgument(
        'autostart', default_value='true',
        description='Automatically startup the nav2 stack')

    declare_use_respawn_cmd = DeclareLaunchArgument(
        'use_respawn', default_value='False',
        description='Whether to respawn if a node crashes. Applied when composition is disabled.')

    declare_use_rtabmap_viz_cmd = DeclareLaunchArgument(
        'use_rtabmap_viz', default_value='false',
        description='Whether to launch rtabmap_viz for visualization')

    declare_use_rviz_cmd = DeclareLaunchArgument(
        'use_rviz', default_value='false',
        description='Whether to launch rviz2 for visualization')
    
    ld = LaunchDescription()

    ld.add_action(declare_namespace_cmd)
    ld.add_action(declare_use_namespace_cmd)
    ld.add_action(declare_use_sim_time_cmd)
    ld.add_action(declare_autostart_cmd)
    ld.add_action(declare_use_respawn_cmd)
    ld.add_action(declare_use_rtabmap_viz_cmd)
    ld.add_action(declare_use_rviz_cmd)

    ld.add_action(OpaqueFunction(function=launch_setup))

    return ld