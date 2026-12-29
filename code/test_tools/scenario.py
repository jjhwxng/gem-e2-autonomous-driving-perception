#!/usr/bin/env python3
"""Plays the operator in a desk test: joystick buttons, joystick brake, grabbing the
wheel, a camera that stops, Ctrl+C. Used by run_scenario.sh; see check_scenario.py
for what is expected to happen after each step.
"""

import argparse
import csv
import os
import signal
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from rosbag2_interfaces.srv import Pause, Resume
from sensor_msgs.msg import Image, Joy
from std_msgs.msg import Bool

# (seconds after the start, action, value)
SCENARIOS = {
    "main": [
        (4.0, "buttons", "6,7"),  # enable
        (4.6, "buttons", ""),
        (6.0, "brake", 1.0),  # joystick brake -> shift to FORWARD
        (7.5, "brake", 0.0),  # released -> the car starts
        (20.0, "override", None),  # operator grabs the wheel
        (21.0, "buttons", "6,7"),  # enable pressed while still rolling -> must be refused
        (21.5, "buttons", ""),
        (27.0, "buttons", "6,7"),  # enable again at standstill
        (27.6, "buttons", ""),
        (28.5, "brake", 1.0),
        (30.0, "brake", 0.0),
        (38.0, "pause", None),  # camera stops
        (42.0, "resume", None),
        (46.0, "no_speed", True),  # speed report stops
        (48.0, "no_speed", False),
        (50.0, "buttons", "error"),  # joystick cannot be read
        (52.0, "buttons", ""),
        (56.0, "buttons", "6"),  # disable button
        (58.0, "buttons", ""),
        (62.0, "buttons", "6,7"),
        (62.6, "buttons", ""),
        (63.0, "brake", 1.0),
        (64.0, "brake", 0.0),
        (68.0, "kill_node", None),  # Ctrl+C while driving
        (70.0, "end", None),
    ],
    "lane_lost": [
        (2.0, "buttons", "6,7"),
        (2.6, "buttons", ""),
        (3.0, "brake", 1.0),
        (4.5, "brake", 0.0),
        (17.0, "kill_node", None),
        (19.0, "end", None),
    ],
    "input_faults": [
        (0.0, "bad_calibration", True),
        (2.0, "buttons", "6,7"),
        (2.6, "buttons", ""),
        (3.0, "bad_calibration", False),
        (3.0, "invalid_speed", True),
        (4.0, "buttons", "6,7"),
        (4.6, "buttons", ""),
        (5.0, "invalid_speed", False),
        (6.0, "buttons", "6,7"),
        (6.6, "buttons", ""),
        (7.0, "brake", 1.0),
        (8.5, "brake", 0.0),
        (12.0, "invalid_speed", True),
        (14.0, "invalid_speed", False),
        (18.0, "bad_calibration", True),
        (20.0, "bad_calibration", False),
        (24.0, "kill_node", None),
        (26.0, "end", None),
    ],
}


class Operator(Node):
    def __init__(self, args):
        super().__init__("test_operator")
        self.events = list(SCENARIOS[args.name])
        self.node_pid = args.node_pid
        self.joystick_file = os.environ["FAKE_JOYSTICK_FILE"]
        self.brake = 0.0
        self.done = False
        self.joy_pub = self.create_publisher(Joy, "/joy", 10)
        self.override_pub = self.create_publisher(Bool, "/fake/override", 10)
        self.no_speed_pub = self.create_publisher(Bool, "/fake/no_speed_report", 10)
        self.invalid_speed_pub = self.create_publisher(Bool, "/fake/invalid_speed_report", 10)
        self.bad_calibration_pub = self.create_publisher(Bool, "/fake/bad_camera_calibration", 10)
        self.pause = self.create_client(Pause, "/rosbag2_player/pause")
        self.resume = self.create_client(Resume, "/rosbag2_player/resume")
        self.log_file = open(args.log, "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["time", "action", "value"])
        self.start = None  # the clock starts with the first camera image
        self.image_sub = self.create_subscription(Image, "/zed/zed_node/rgb/image_rect_color", self.on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_timer(0.05, self.step)

    def on_image(self, msg):
        if self.start is None:
            self.start = time.monotonic()
            print("first camera image, scenario starts", flush=True)

    def step(self):
        now = time.monotonic()
        if self.start is None:
            return
        if self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
            self.image_sub = None
        while self.events and now >= self.start + self.events[0][0]:
            scheduled, action, value = self.events.pop(0)
            # Preserve the interval between simulated button presses and releases
            # if the host delays this timer. Replaying both in one tick loses the press.
            self.start = now - scheduled
            self.log.writerow([f"{now:.3f}", action, "" if value is None else value])
            self.log_file.flush()
            print(f"{scheduled:6.2f} s  {action} {'' if value is None else value}", flush=True)
            if action == "buttons":
                with open(self.joystick_file, "w") as f:
                    f.write(value)
            elif action == "brake":
                self.brake = value
            elif action == "override":
                self.override_pub.publish(Bool(data=True))
            elif action == "no_speed":
                self.no_speed_pub.publish(Bool(data=value))
            elif action == "invalid_speed":
                self.invalid_speed_pub.publish(Bool(data=value))
            elif action == "bad_calibration":
                self.bad_calibration_pub.publish(Bool(data=value))
            elif action == "pause":
                self.pause.call_async(Pause.Request())
            elif action == "resume":
                self.resume.call_async(Resume.Request())
            elif action == "kill_node":
                os.kill(self.node_pid, signal.SIGINT)
            elif action == "end":
                self.done = True
        # Gamepad trigger as joy_node reports it: +1 released, -1 fully pressed (axis 2).
        self.joy_pub.publish(Joy(axes=[0.0, 0.0, 1.0 - 2.0 * self.brake, 0.0, 0.0, 1.0], buttons=[0] * 11))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, choices=sorted(SCENARIOS))
    parser.add_argument("--node-pid", type=int, required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = Operator(args)
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.log_file.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
