# Copyright 2026 Thornbots
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    rs_launch = os.path.join(
        get_package_share_directory('realsense2_camera'),
        'launch', 'rs_launch.py'
    )

    extrinsics_topic = '/camera/extrinsics/depth_to_color'

    launch_args = [
        DeclareLaunchArgument(
            'detections_topic', default_value='/detections_output'),
        DeclareLaunchArgument('network_width', default_value='640'),
        DeclareLaunchArgument('network_height', default_value='640'),
        DeclareLaunchArgument('color_width', default_value='640'),
        DeclareLaunchArgument('color_height', default_value='480'),
        DeclareLaunchArgument(
            'input_mode', default_value='detections',
            description="'detections' (Detection2DArray) or 'armor_keypoints'"),
    ]
    armor_geometry = os.path.join(
        get_package_share_directory('roi_depth_query'), 'config', 'armor_geometry.yaml')

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(rs_launch),
        launch_arguments={
            'camera_namespace': '',
            'align_depth.enable': 'false',
            'publish_tf': 'true',
            'enable_depth': 'true',
            'enable_color': 'true',
            'depth_module.depth_profile': '640x480x60',
            'rgb_camera.color_profile':   '640x480x60',
        }.items(),
    )

    # Required: without extrinsics roi_depth_node publishes only empty arrays.
    extrinsics_relay = Node(
        package='roi_depth_query',
        executable='extrinsics_relay_node',
        name='extrinsics_relay',
        output='screen',
        parameters=[{
            'extrinsics_topic': extrinsics_topic,
            'target_node':      '/roi_depth_node',
        }],
    )

    roi_depth = Node(
        package='roi_depth_query',
        executable='roi_depth_node_exe',
        name='roi_depth_node',
        output='screen',
        parameters=[armor_geometry, {
            'input_mode':        LaunchConfiguration('input_mode'),
            'depth_ns':          '/camera/depth',
            'color_ns':          '/camera/color',
            'depth_scale':       0.001,   # Z16 to metres
            'min_depth_m':       0.1,
            'max_depth_m':       10.0,
            'detections_topic':  LaunchConfiguration('detections_topic'),
            'network_width':     LaunchConfiguration('network_width'),
            'network_height':    LaunchConfiguration('network_height'),
            'color_width':       LaunchConfiguration('color_width'),
            'color_height':      LaunchConfiguration('color_height'),
        }],
    )

    return LaunchDescription(launch_args + [realsense, extrinsics_relay, roi_depth])
