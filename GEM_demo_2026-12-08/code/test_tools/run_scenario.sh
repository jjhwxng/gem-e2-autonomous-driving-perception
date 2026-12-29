#!/bin/bash
# Desk test of lane_follow_node.py --drive: a bag supplies the camera images,
# fake_pacmod.py stands in for the car, scenario.py plays the operator.
# Usage: run_scenario.sh <bag folder> <output folder> <scenario name> [extra "ros2 bag play" options]
BAG=$1
OUT=$2
NAME=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
STARTER=$HERE/../../../reference/gem_ws/src/vehicle_drivers/gem_gnss_control/gem_gnss_control
source /opt/ros/jazzy/setup.bash
source ~/gem_test_ws/install/setup.bash
export ROS_DOMAIN_ID=${GEM_TEST_DOMAIN:-85}
unset ROS_STATIC_PEERS
export ROS_LOCALHOST_ONLY=1
rm -rf "$OUT"
mkdir -p "$OUT"
export FAKE_JOYSTICK_FILE=$OUT/joystick.txt
: > "$FAKE_JOYSTICK_FILE"
cd "$HERE/.."

pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill -TERM "${pids[@]}" 2>/dev/null
        wait "${pids[@]}" 2>/dev/null
        pids=()
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 -u test_tools/fake_pacmod.py --log "$OUT/pacmod.csv" \
    --ros-args -r /zed/zed_node/rgb/camera_info:=/desk/camera/camera_info > "$OUT/pacmod.txt" 2>&1 &
pids+=("$!")
python3 -u "$STARTER/joystick_command.py" > "$OUT/joystick_command.txt" 2>&1 &   # the starter code's own node
pids+=("$!")
python3 -u test_tools/desk_camera_replay.py --ros-args -p use_sim_time:=true > "$OUT/camera_replay.txt" 2>&1 &
pids+=("$!")
PYTHONPATH=$HERE/fake_pygame:$PYTHONPATH python3 -u lane_follow_node.py --drive --no-window --log-dir "$OUT" \
    --image-topic /desk/camera/image_rect_color > "$OUT/node.txt" 2>&1 &
NODE=$!
pids+=("$NODE")
sleep 3
# A small read-ahead queue, or the player first loads 1000 images (about 1 GB) before it starts.
ros2 bag play "$BAG" --clock-topics-all --topics /zed/zed_node/rgb/image_rect_color \
    --remap /zed/zed_node/rgb/image_rect_color:=/desk/recorded_camera \
    --read-ahead-queue-size 30 "$@" > "$OUT/play.txt" 2>&1 &
pids+=("$!")
python3 -u test_tools/scenario.py --name "$NAME" --node-pid $NODE --log "$OUT/events.csv" \
    --ros-args -r /zed/zed_node/rgb/image_rect_color:=/desk/camera/image_rect_color
wait $NODE
echo "node exit code $?" | tee "$OUT/exit.txt"
sleep 1
cleanup
python3 test_tools/check_scenario.py --dir "$OUT" --name "$NAME"
