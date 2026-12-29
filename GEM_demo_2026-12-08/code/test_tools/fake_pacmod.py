#!/usr/bin/env python3
"""Stand-in for the PACMod driver and the car, to test lane_follow_node.py --drive at a desk.

It answers on the same topics as the real driver and, like the real driver,
keeps using the last command it received. The vehicle is a crude model (it
needs a held throttle of 0.25 or more to start rolling, the throttle speeds it
up, brake and drag slow it down). It tests the logic of the node, not how the
real car accelerates or steers.

Every 1/30 s one row is written to the CSV given by --log.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import rclpy
from pacmod2_msgs.msg import GlobalCmd, GlobalRpt, PositionWithSpeed, SystemCmdFloat, SystemCmdInt, SystemRptFloat, SystemRptInt, VehicleSpeedRpt
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, Header

NEUTRAL, FORWARD = 2, 3
RATE = 30.0


class FakePacmod(Node):
    def __init__(self, log_path):
        super().__init__("fake_pacmod")
        # last command received on every topic, as the driver keeps them
        self.enable = False
        self.clear_override = False
        self.accel_cmd = 0.0
        self.brake_cmd = 0.0
        self.shift_cmd = 0
        self.turn_cmd = 0
        self.steer_cmd = 0.0
        self.steer_limit = 0.0
        self.received = {name: 0 for name in ("global", "accel", "brake", "shift", "steer", "turn")}
        # the car
        self.enabled = False
        self.override = False
        self.gear = NEUTRAL
        self.brake = 0.0
        self.speed = 0.0
        self.steer = 0.0
        self.pushing_for = 0.0
        self.no_speed_report = False
        self.invalid_speed_report = False
        self.bad_camera_calibration = False
        calibration = json.loads((Path(__file__).resolve().parents[1] / "calibration.json").read_text())["camera"]
        self.camera_info = CameraInfo(width=calibration["width"], height=calibration["height"],
                                      k=[calibration["fx"], 0., calibration["cx"],
                                         0., calibration["fy"], calibration["cy"], 0., 0., 1.])

        self.create_subscription(GlobalCmd, "/pacmod/global_cmd", self.on_global, 20)
        self.create_subscription(SystemCmdFloat, "/pacmod/accel_cmd", self.on_accel, 20)
        self.create_subscription(SystemCmdFloat, "/pacmod/brake_cmd", self.on_brake, 20)
        self.create_subscription(SystemCmdInt, "/pacmod/shift_cmd", self.on_shift, 20)
        self.create_subscription(SystemCmdInt, "/pacmod/turn_cmd", self.on_turn, 20)
        self.create_subscription(PositionWithSpeed, "/pacmod/steering_cmd", self.on_steer, 20)
        self.create_subscription(Bool, "/fake/override", self.on_override, 10)
        self.create_subscription(Bool, "/fake/no_speed_report", self.on_no_speed, 10)
        self.create_subscription(Bool, "/fake/invalid_speed_report", self.on_invalid_speed, 10)
        self.create_subscription(Bool, "/fake/bad_camera_calibration", self.on_bad_calibration, 10)

        self.enabled_pub = self.create_publisher(Bool, "/pacmod/enabled", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.global_pub = self.create_publisher(GlobalRpt, "/pacmod/global_rpt", 20)
        self.shift_pub = self.create_publisher(SystemRptInt, "/pacmod/shift_rpt", 20)
        self.brake_pub = self.create_publisher(SystemRptFloat, "/pacmod/brake_rpt", 20)
        self.steer_pub = self.create_publisher(SystemRptFloat, "/pacmod/steering_rpt", 20)
        self.speed_pub = self.create_publisher(VehicleSpeedRpt, "/pacmod/vehicle_speed_rpt", 20)
        self.camera_info_pub = self.create_publisher(CameraInfo, "/zed/zed_node/rgb/camera_info", 1)

        self.log_file = open(log_path, "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(
            ["time", "enabled", "override", "gear", "speed", "steer", "brake", "cmd_enable", "cmd_clear_override", "cmd_accel",
             "cmd_brake", "cmd_shift", "cmd_turn", "cmd_steer", "n_global", "n_accel", "n_brake", "n_shift", "n_steer", "n_turn"]
        )
        self.create_timer(1.0 / RATE, self.step)

    def on_global(self, msg):
        self.enable, self.clear_override = msg.enable, msg.clear_override
        self.received["global"] += 1

    def on_accel(self, msg):
        self.accel_cmd = msg.command
        self.received["accel"] += 1

    def on_brake(self, msg):
        self.brake_cmd = msg.command
        self.received["brake"] += 1

    def on_shift(self, msg):
        self.shift_cmd = msg.command
        self.received["shift"] += 1

    def on_turn(self, msg):
        self.turn_cmd = msg.command
        self.received["turn"] += 1

    def on_steer(self, msg):
        self.steer_cmd, self.steer_limit = msg.angular_position, msg.angular_velocity_limit
        self.received["steer"] += 1

    def on_override(self, msg):
        """The operator grabs the wheel: PACMod drops out and latches the override."""
        if msg.data and self.enabled:
            self.override = True
            self.enabled = False

    def on_no_speed(self, msg):
        self.no_speed_report = msg.data

    def on_invalid_speed(self, msg):
        self.invalid_speed_report = msg.data

    def on_bad_calibration(self, msg):
        self.bad_camera_calibration = msg.data

    def step(self):
        dt = 1.0 / RATE
        was_enabled = self.enabled
        if self.enable:
            if self.override and self.clear_override:
                self.override = False
            if not self.override:
                self.enabled = True
        else:
            self.enabled = False
        if was_enabled and not self.enabled and self.shift_cmd == NEUTRAL:
            self.gear = NEUTRAL

        accel = 0.0
        if self.enabled:
            self.brake = max(0.0, min(self.brake_cmd, 1.0))
            accel = max(0.0, min(self.accel_cmd, 1.0))
            if self.shift_cmd in (NEUTRAL, FORWARD) and self.brake > 0.25:
                self.gear = self.shift_cmd
            move = max(-self.steer_limit * dt, min(self.steer_cmd - self.steer, self.steer_limit * dt))
            self.steer += move
        else:
            self.brake = 0.0
        push = accel if self.gear == FORWARD else 0.0
        if self.speed <= 0.0:
            self.pushing_for = self.pushing_for + dt if push >= 0.25 and self.brake < 0.05 else 0.0
            if self.pushing_for >= 0.4:
                self.speed = 0.05
        else:
            a = 3.0 * push - 0.25 - 0.15 * self.speed - 5.0 * self.brake
            self.speed = max(0.0, self.speed + a * dt)
            self.pushing_for = 0.0

        header = Header(stamp=self.get_clock().now().to_msg(), frame_id="pacmod")
        self.enabled_pub.publish(Bool(data=self.enabled))
        self.global_pub.publish(GlobalRpt(header=header, enabled=self.enabled, override_active=self.override))
        self.shift_pub.publish(SystemRptInt(header=header, command=self.shift_cmd, output=self.gear))
        self.brake_pub.publish(SystemRptFloat(header=header, command=self.brake_cmd, output=self.brake))
        self.steer_pub.publish(SystemRptFloat(header=header, command=self.steer_cmd, output=self.steer))
        if not self.no_speed_report:
            self.speed_pub.publish(VehicleSpeedRpt(header=header, vehicle_speed=self.speed, vehicle_speed_valid=not self.invalid_speed_report))
        info = self.camera_info
        if self.bad_camera_calibration:
            info = CameraInfo(width=info.width + 16, height=info.height, k=info.k)
        self.camera_info_pub.publish(info)

        r = self.received
        self.log.writerow(
            [f"{time.monotonic():.3f}", int(self.enabled), int(self.override), self.gear, f"{self.speed:.3f}", f"{self.steer:.4f}",
             f"{self.brake:.3f}", int(self.enable), int(self.clear_override), f"{self.accel_cmd:.3f}", f"{self.brake_cmd:.3f}",
             self.shift_cmd, self.turn_cmd, f"{self.steer_cmd:.4f}", r["global"], r["accel"], r["brake"], r["shift"], r["steer"], r["turn"]]
        )
        self.log_file.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = FakePacmod(args.log)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.log_file.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
