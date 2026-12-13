"""发布 flange_link -> camera_link 的静态外参。

注意：不要直接给 camera_depth_optical_frame 再挂一个父节点。
驱动已经发布 camera_link -> camera_depth_frame -> camera_depth_optical_frame，
这里只把 camera_link 挂到 flange_link 上，避免 TF 树出现两个父节点。
"""
from launch import LaunchDescription
from launch_ros.actions import Node

# T_flange_camera_link = T_flange_camera_depth @ T_camera_depth_camera_link
# 由 results/adopted_handeye.yaml 与驱动 TF 组合得到（2026-12-13）
X = dict(x=-0.064983, y=0.007255, z=0.058160,
         qx=0.007542, qy=-0.708749, qz=0.004952, qw=0.705403)


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="handeye_flange_camera_link",
            arguments=[
                "--x", str(X["x"]), "--y", str(X["y"]), "--z", str(X["z"]),
                "--qx", str(X["qx"]), "--qy", str(X["qy"]),
                "--qz", str(X["qz"]), "--qw", str(X["qw"]),
                "--frame-id", "flange_link", "--child-frame-id", "camera_link",
            ],
            output="screen",
        )
    ])
