#!/bin/bash
source /opt/ros/melodic/setup.bash
source /home/dlrobot/dlrobot_robot/devel/setup.bash
rosrun map_server map_saver -f dlrobot
