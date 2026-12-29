#!/bin/bash
# Plays a bag into lane_follow_node.py in look-only mode (nothing is sent anywhere).
# Usage: replay_look.sh <bag folder> <log folder> [extra "ros2 bag play" options]
BAG=$1
LOGS=$2
shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/jazzy/setup.bash
source ~/gem_test_ws/install/setup.bash
export ROS_DOMAIN_ID=84
export ROS_LOCALHOST_ONLY=1
mkdir -p "$LOGS"
cd "$HERE/.."
python3 -u lane_follow_node.py --no-window --log-dir "$LOGS" --ros-args -p use_sim_time:=true > "$LOGS/node.txt" 2>&1 &
NODE=$!
sleep 3
# A small read-ahead queue, or the player first loads 1000 images (about 1 GB) before it starts.
ros2 bag play "$BAG" --clock-topics-all --topics /zed/zed_node/rgb/image_rect_color /zed/zed_node/rgb/camera_info --read-ahead-queue-size 30 "$@" > "$LOGS/play.txt" 2>&1
sleep 1
kill -INT $NODE
wait $NODE
echo "node exit code $?"
tail -n 8 "$LOGS/node.txt"
