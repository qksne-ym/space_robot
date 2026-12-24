from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node


def generate_launch_description():
    ld = LaunchDescription()

    urdf_launch_package = FindPackageShare("urdf_launch")
    urdf_default_path = PathJoinSubstitution(
        [
            FindPackageShare("mnplt_sim"),
            "model",
            "dual_arm_spacerobot",
            "urdf",
            "dual_arm_spacerobot.urdf",
        ]
    )

    default_rviz_config_path = PathJoinSubstitution(
        [FindPackageShare("mnplt_sim"), "config", "rviz", "urdf.rviz"]
    )

    ld.add_action(
        DeclareLaunchArgument(
            name="rviz_config",
            default_value=default_rviz_config_path,
            description="Absolute path to rviz config file",
        )
    )

    jsp_gui_arg = DeclareLaunchArgument(
        name="gui", default_value="false", choices=["true", "false"]
    )

    ld.add_action(jsp_gui_arg)

    ld.add_action(DeclareLaunchArgument("model", default_value=urdf_default_path))

    ld.add_action(
        IncludeLaunchDescription(
            PathJoinSubstitution(
                [urdf_launch_package, "launch", "description.launch.py"]
            ),
            launch_arguments={
                "urdf_package": "mnplt_sim",
                "urdf_package_path": LaunchConfiguration("model"),
            }.items(),
        )
    )

    ld.add_action(
        Node(
            package="rviz2",
            executable="rviz2",
            output="screen",
            arguments=["-d", LaunchConfiguration("rviz_config")],
        )
    )

    ld.add_action(
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package="mnplt_sim",
                    executable="mnplt_sim_node",
                    output="screen",
                    arguments=[
                        PathJoinSubstitution(
                            [
                                FindPackageShare("mnplt_sim"),
                                LaunchConfiguration("model"),
                            ]
                        )
                    ],
                )
            ],
        )
    )

    return ld
