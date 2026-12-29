"""Translate bag capture stamps for the isolated fake-PACMod test."""

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image


class DeskCameraReplay(Node):
    def __init__(self):
        super().__init__("desk_camera_replay")
        if not self.get_parameter("use_sim_time").value:
            raise RuntimeError("run this desk-only bridge with bag /clock and use_sim_time")
        self.wall_clock = Clock(clock_type=ClockType.SYSTEM_TIME)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.output = self.create_publisher(Image, "/desk/camera/image_rect_color", qos)
        self.create_subscription(Image, "/desk/recorded_camera", self.on_image, qos)

    def on_image(self, msg):
        source_now = self.get_clock().now().nanoseconds
        if source_now == 0:
            return  # wait for the bag clock
        source_stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if source_stamp == 0:
            return
        source_age = source_now - source_stamp
        capture = Time(nanoseconds=self.wall_clock.now().nanoseconds - source_age)
        msg.header.stamp = capture.to_msg()
        self.output.publish(msg)


def main():
    rclpy.init()
    node = DeskCameraReplay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
