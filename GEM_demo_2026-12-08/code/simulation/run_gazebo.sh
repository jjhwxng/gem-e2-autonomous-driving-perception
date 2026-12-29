#!/usr/bin/env bash
set -eo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
source "${GEM_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
track="$root/results/simulation"
if [[ ! -f "$track/track_geometry.npz" ]]; then
    track="$root/../results/simulation"
fi

# Keep the simulation off the vehicle network and use only /gem_sim topics.
unset ROS_LOCALHOST_ONLY ROS_STATIC_PEERS
export ROS_DOMAIN_ID="${GEM_GAZEBO_DOMAIN:-147}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION="gem_course_${UID}_$$" GZ_IP=127.0.0.1
export LIBGL_ALWAYS_SOFTWARE=${LIBGL_ALWAYS_SOFTWARE:-1} PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=${GEM_BLAS_THREADS:-1}

surface=${1:-photo}
start=${2:-0}
distance=${3:-25}
out=${4:-results/gazebo/$surface}
python3 code/simulation/build_gazebo.py --track "$track" --surface "$surface" --start-m "$start" --out "$out"
gz sdf -k "$out/course.sdf"

pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill -TERM "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

gz sim -s -r --headless-rendering -v 2 "$out/course.sdf" >"$out/server.log" 2>&1 &
pids+=("$!")
ros2 run ros_gz_bridge parameter_bridge \
    '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock' \
    '/gem_sim/image_rect_color@sensor_msgs/msg/Image[gz.msgs.Image' \
    '/gem_sim/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo' \
    '/gem_sim/pose@nav_msgs/msg/Odometry[gz.msgs.Odometry' \
    '/gem_sim/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' >"$out/bridge.log" 2>&1 &
pids+=("$!")
python3 -u code/simulation/gazebo_lane_test.py "${@:5}" --out "$out" --surface "$surface" \
    --start-m "$start" --distance "$distance" --track "$track"
