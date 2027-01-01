# ros2 launch ~/frontier_exploration/ardu.launch.py
# Start Gazebo and sim_vehicle.py first, each in its own terminal.
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

CONFIG = os.path.expanduser('~/frontier_exploration/src/drone_control/config')


def include(package, file, **args):
    path = os.path.join(get_package_share_directory(package), 'launch', file)
    return IncludeLaunchDescription(AnyLaunchDescriptionSource(path), launch_arguments=args.items())


def generate_launch_description():
    sim = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('fcu_url', default_value='tcp://127.0.0.1:5762'),

        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': os.path.join(CONFIG, 'ardupiolet_bridge.yaml')}]),
        Node(package='tf2_ros', executable='static_transform_publisher', parameters=[sim],
             arguments=['--z', '0.075', '--frame-id', 'base_link', '--child-frame-id', 'base_scan']),
        Node(package='rf2o_laser_odometry', executable='rf2o_laser_odometry_node',
             parameters=[{'laser_scan_topic': '/scan', 'odom_topic': '/odom_rf2o',
                          'publish_tf': False, 'base_frame_id': 'base_link',
                          'odom_frame_id': 'odom', 'init_pose_from_topic': '',
                          'freq': 10.0, 'use_sim_time': True}],
             arguments=['--ros-args', '--log-level', 'warn']),
        include('mavros', 'apm.launch', fcu_url=LaunchConfiguration('fcu_url')),
        Node(package='drone_control', executable='ardu_odom', parameters=[sim], output='screen'),
        include('slam_toolbox', 'online_async_launch.py', use_sim_time='true',
                slam_params_file=os.path.join(CONFIG, 'mapper_params_online_async.yaml')),
        Node(package='drone_control', executable='ardu_control', parameters=[sim], output='screen'),
        Node(package='drone_control', executable='control', parameters=[sim], output='screen',
             remappings=[('/battery_state', '/battery')]),
    ])